"""Analyse automatique des données de production : santé du service, scores, data drift.

Utilisé par le notebook `notebooks/01_drift.ipynb` et le dashboard `monitoring/app.py`.

## Deux familles d'anomalies

1. **Opérationnelles** (le service) : taux d'erreur, refus pour surcharge (429), latence. Elles
   se lisent directement dans le journal des appels, par fenêtre de temps.
2. **Statistiques** (le modèle) : les dossiers reçus ne ressemblent plus à ceux de
   l'entraînement (data drift), ou les décisions changent de proportion. Elles demandent une
   **référence** : l'échantillon d'entraînement (`scripts/build_reference.py`).

## Deux vitesses de détection du drift

- **Par fenêtre, en continu** : écart de moyenne des variables les plus importantes, en
  nombre d'écarts-types de la référence. Peu coûteux, assez sensible pour voir un décalage
  franc en quelques minutes.
- **Sur une période, en profondeur** : Evidently compare la distribution complète de chaque
  variable (test ou distance adaptés à sa nature et à la taille des échantillons), et un
  classifieur adversarial mesure la dérive **jointe**, celle qu'aucune variable seule ne
  montre.

Sans la cible (le défaut de paiement n'est connu que des mois plus tard), on ne mesure ici que
le drift des **données** et des **décisions**, pas celui du concept.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SUCCES = 200


# --- Chargement ------------------------------------------------------------------------------


def _tableau_pg(valeur) -> list[str] | None:
    """`{AMT_CREDIT,DAYS_BIRTH}` (tableau PostgreSQL exporté en CSV) → liste."""
    if not isinstance(valeur, str) or not valeur.startswith("{"):
        return None
    contenu = valeur[1:-1]
    return [c.strip('"') for c in contenu.split(",")] if contenu else []


def normaliser(appels: pd.DataFrame) -> pd.DataFrame:
    """Types de travail communs, quelle que soit la source (CSV exporté ou requête directe)."""
    appels = appels.copy()
    appels["horodatage"] = pd.to_datetime(appels["horodatage"], utc=True, format="ISO8601")
    appels["request_id"] = appels["request_id"].astype(str).str.replace("-", "")
    appels["code_http"] = appels["code_http"].astype(int)
    if appels["entrees"].map(lambda v: isinstance(v, str)).any():
        appels["entrees"] = appels["entrees"].map(
            lambda v: json.loads(v) if isinstance(v, str) else None
        )
    if appels["champs_invalides"].map(lambda v: isinstance(v, str)).any():
        appels["champs_invalides"] = appels["champs_invalides"].map(_tableau_pg)
    return appels.sort_values("horodatage").reset_index(drop=True)


def charger_export(chemin: Path) -> pd.DataFrame:
    """Export CSV de la table `predictions` (`scripts/export_production.sh`)."""
    return normaliser(pd.read_csv(chemin))


def charger_postgres(url: str) -> pd.DataFrame:
    """Lecture directe de la table (rôle `scoring_lecture`), par exemple en local."""
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(url, row_factory=dict_row) as cx:
        lignes = cx.execute("SELECT * FROM predictions ORDER BY horodatage").fetchall()
    return normaliser(pd.DataFrame(lignes))


def charger_verite(chemin: Path) -> pd.DataFrame:
    """Journal du simulateur : phase et type de chaque appel injecté."""
    verite = pd.read_json(chemin, lines=True, dtype={"i": str})
    verite = verite.dropna(subset=["request_id"])
    return verite[["request_id", "phase", "type"]]


def entrees(appels: pd.DataFrame, variables: list[str] | None = None) -> pd.DataFrame:
    """Dossiers des appels réussis, une colonne par variable (manquante = NaN)."""
    ok = appels[appels["code_http"] == SUCCES]
    tableau = pd.DataFrame(list(ok["entrees"]), index=ok["request_id"])
    return tableau.reindex(columns=variables) if variables is not None else tableau


def aligner_types(reference: pd.DataFrame, courant: pd.DataFrame, variables: list[str]):
    """Mêmes types des deux côtés : texte → catégorie, le reste → nombre."""
    # Index remis à zéro : Evidently n'accepte pas un index textuel (request_id) d'un côté et
    # numérique de l'autre.
    ref = reference[variables].reset_index(drop=True)
    cour = courant[variables].reset_index(drop=True)
    for v in variables:
        texte = ref[v].dtype == object or str(ref[v].dtype) in ("string", "str", "category")
        if texte:
            ref[v], cour[v] = ref[v].astype("object"), cour[v].astype("object")
        else:
            ref[v] = pd.to_numeric(ref[v], errors="coerce").astype("float64")
            cour[v] = pd.to_numeric(cour[v], errors="coerce").astype("float64")
    return ref, cour


# --- Santé du service, par fenêtre -----------------------------------------------------------


def fenetres(appels: pd.DataFrame, pas: str = "5min") -> pd.DataFrame:
    """Une ligne par fenêtre : volume, erreurs par code, latences, scores et refus."""
    a = appels.set_index("horodatage")
    ok = a["code_http"] == SUCCES
    groupe = a.groupby(pd.Grouper(freq=pas))
    resultat = pd.DataFrame(
        {
            "appels": groupe.size(),
            "succes": ok.groupby(pd.Grouper(freq=pas)).sum(),
        }
    )
    for code in (401, 404, 422, 429):
        resultat[f"pct_{code}"] = (a["code_http"] == code).groupby(
            pd.Grouper(freq=pas)
        ).mean() * 100
    resultat["pct_erreurs"] = (~ok).groupby(pd.Grouper(freq=pas)).mean() * 100
    succes = a[ok].groupby(pd.Grouper(freq=pas))
    resultat["latence_p50_ms"] = succes["latence_totale_ms"].quantile(0.5)
    resultat["latence_p95_ms"] = succes["latence_totale_ms"].quantile(0.95)
    resultat["inference_p95_ms"] = succes["latence_inference_ms"].quantile(0.95)
    resultat["score_moyen"] = succes["score"].mean()
    resultat["pct_refus"] = succes["decision"].apply(lambda d: (d == "refuse").mean() * 100)
    return resultat[resultat["appels"] > 0]


def ecarts_de_moyenne(
    appels: pd.DataFrame,
    reference: pd.DataFrame,
    variables: list[str],
    pas: str = "5min",
    min_dossiers: int = 20,
) -> pd.DataFrame:
    """Par fenêtre et par variable numérique : |moyenne − moyenne de référence| / écart-type de
    référence. 0,25 = la moyenne s'est déplacée d'un quart d'écart-type.

    Les fenêtres de moins de `min_dossiers` appels réussis sont écartées : la moyenne d'un
    dossier isolé s'écarte forcément de la référence, sans rien dire de la population."""
    numeriques = [v for v in variables if pd.api.types.is_numeric_dtype(reference[v])]
    dossiers = entrees(appels, numeriques).astype("float64")
    horodatage = appels.set_index("request_id").loc[dossiers.index, "horodatage"]
    # Alignées sur request_id : les fenêtres gardent leur fuseau, comme celles de `fenetres`.
    groupes = dossiers.groupby(horodatage.dt.floor(pas))
    moyennes = groupes.mean()[groupes.size() >= min_dossiers]
    ref = reference[numeriques].astype("float64")
    return ((moyennes - ref.mean()) / ref.std()).abs()


# --- Alertes ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Seuils:
    """Seuils d'alerte. Choisis pour ce service, à recalibrer sur un historique réel."""

    min_appels: int = 20  # en dessous, une fenêtre est trop petite pour conclure
    pct_erreurs: float = 10.0  # erreurs hors 404 et 429, en % des appels
    pct_429: float = 5.0  # refus pour surcharge
    latence_p95_ms: float = 300.0  # objectif de service, mesuré côté API
    ecart_refus_pts: float = 10.0  # écart du taux de refus à la référence, en points
    ecart_moyenne: float = 0.25  # déplacement de moyenne, en écarts-types de référence


def alertes(
    f: pd.DataFrame,
    ecarts: pd.DataFrame | None = None,
    refus_reference_pct: float | None = None,
    seuils: Seuils = Seuils(),
    champs_par_fenetre: pd.Series | None = None,
) -> pd.DataFrame:
    """Règles simples, lisibles, appliquées à chaque fenêtre assez remplie."""
    lignes = []
    pleines = f[f["appels"] >= seuils.min_appels]

    def ajouter(debut, type_, mesure, valeur, seuil, detail=""):
        lignes.append(
            {
                "debut": debut,
                "type": type_,
                "mesure": mesure,
                "valeur": round(float(valeur), 3),
                "seuil": seuil,
                "detail": detail,
            }
        )

    for debut, w in pleines.iterrows():
        erreurs = w["pct_erreurs"] - w["pct_404"] - w["pct_429"]
        if erreurs > seuils.pct_erreurs:
            detail = ""
            if champs_par_fenetre is not None and debut in champs_par_fenetre.index:
                detail = champs_par_fenetre.loc[debut]
            ajouter(
                debut, "erreurs", "% erreurs (hors 404, 429)", erreurs, seuils.pct_erreurs, detail
            )
        if w["pct_429"] > seuils.pct_429:
            ajouter(debut, "surcharge", "% de 429", w["pct_429"], seuils.pct_429)
        if w["succes"] >= seuils.min_appels and w["latence_p95_ms"] > seuils.latence_p95_ms:
            ajouter(debut, "latence", "p95 (ms)", w["latence_p95_ms"], seuils.latence_p95_ms)
        if (
            refus_reference_pct is not None
            and w["succes"] >= seuils.min_appels
            and abs(w["pct_refus"] - refus_reference_pct) > seuils.ecart_refus_pts
        ):
            ajouter(
                debut,
                "décisions",
                "écart du % de refus (pts)",
                w["pct_refus"] - refus_reference_pct,
                seuils.ecart_refus_pts,
            )

    if ecarts is not None:
        succes = f["succes"]
        for debut, ligne in ecarts.iterrows():
            if succes.get(debut, 0) < seuils.min_appels:
                continue
            derives = ligne[ligne > seuils.ecart_moyenne].sort_values(ascending=False)
            if len(derives):
                ajouter(
                    debut,
                    "drift",
                    "écart de moyenne max (σ)",
                    derives.iloc[0],
                    seuils.ecart_moyenne,
                    ", ".join(f"{v} ({e:.2f})" for v, e in derives.head(3).items()),
                )

    colonnes = ["debut", "type", "mesure", "valeur", "seuil", "detail"]
    return (
        pd.DataFrame(lignes, columns=colonnes).sort_values(["debut", "type"]).reset_index(drop=True)
    )


def champs_refuses_par_fenetre(appels: pd.DataFrame, pas: str = "5min") -> pd.Series:
    """Pour chaque fenêtre, les champs le plus souvent refusés (422), avec leur nombre."""
    refus = appels[appels["code_http"] == 422].dropna(subset=["champs_invalides"])
    if refus.empty:
        return pd.Series(dtype=str)
    eclates = refus.explode("champs_invalides")
    comptes = eclates.groupby([eclates["horodatage"].dt.floor(pas), "champs_invalides"]).size()
    return comptes.groupby(level=0).apply(
        lambda s: ", ".join(
            f"{c} ({n})" for (_, c), n in s.sort_values(ascending=False).head(3).items()
        )
    )


# --- Drift en profondeur ---------------------------------------------------------------------


def rapport_drift(reference: pd.DataFrame, courant: pd.DataFrame, variables: list[str]):
    """Rapport Evidently (DataDriftPreset) et son tableau : une ligne par variable.

    Evidently choisit la méthode selon la nature de la variable et la taille des échantillons
    (au-delà de 1 000 lignes : distance de Wasserstein normalisée pour les nombres, distance de
    Jensen-Shannon pour les catégories, seuil 0,1). Une p-value dérive **sous** son seuil, une
    distance **au-dessus**.
    """
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    ref, cour = aligner_types(reference, courant, variables)
    # Une variable jamais renseignée d'un côté n'a pas de distribution à comparer : signalée à
    # part (c'est en soi une anomalie à regarder), hors du calcul.
    vides = [v for v in variables if ref[v].isna().all() or cour[v].isna().all()]
    variables = [v for v in variables if v not in vides]
    # Types déclarés, pas devinés : un code à deux lettres ou un drapeau 0/1 serait sinon mal lu.
    definition = DataDefinition(
        numerical_columns=[v for v in variables if ref[v].dtype != object],
        categorical_columns=[v for v in variables if ref[v].dtype == object],
    )
    instantane = Report([DataDriftPreset(columns=variables)]).run(
        Dataset.from_pandas(cour, data_definition=definition),
        Dataset.from_pandas(ref, data_definition=definition),
    )
    lignes = []
    for m in instantane.dict()["metrics"]:
        config = m["config"]
        if not config["type"].endswith("ValueDrift"):
            continue
        methode, seuil, valeur = config["method"], config["threshold"], float(m["value"])
        p_value = "p_value" in methode
        lignes.append(
            {
                "variable": config["column"],
                "methode": methode,
                "valeur": valeur,
                "seuil": seuil,
                "derive": valeur < seuil if p_value else valeur >= seuil,
            }
        )
    for v in vides:
        lignes.append(
            {
                "variable": v,
                "methode": "vide d'un côté",
                "valeur": np.nan,
                "seuil": np.nan,
                "derive": False,
            }
        )
    return instantane, pd.DataFrame(lignes)


def auc_adversariale(
    reference: pd.DataFrame,
    courant: pd.DataFrame,
    variables: list[str],
    taille: int = 5000,
    graine: int = 0,
) -> float:
    """AUC d'un classifieur entraîné à distinguer la référence du courant (validation croisée).

    0,5 : indiscernables. Proche de 1 : les deux populations diffèrent, même si aucune variable
    prise seule ne le montre (c'est la combinaison qui trahit l'origine).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score

    ref, cour = aligner_types(reference, courant, variables)
    n = min(taille, len(ref), len(cour))
    x = pd.concat([ref.sample(n, random_state=graine), cour.sample(n, random_state=graine)])
    y = np.r_[np.zeros(n), np.ones(n)]
    for v in x.columns:
        if x[v].dtype == object:
            x[v] = x[v].astype("category")
    modele = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=graine)
    return float(cross_val_score(modele, x, y, cv=5, scoring="roc_auc").mean())
