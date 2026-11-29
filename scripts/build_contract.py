"""Construit `artefacts/contrat.json`, le contrat d'entrée de l'API, à partir du modèle exporté
et des données d'entraînement.

## Pourquoi un contrat généré

Le modèle attend 446 variables brutes. Écrire 446 champs Pydantic à la main serait illisible et
divergerait du modèle au premier réentraînement. Le contrat est donc **une donnée**, produite à
côté du modèle, et l'API en tire son schéma de validation au démarrage. Il dit, pour chaque
variable :

- **son type** : nombre, ou catégorie avec la liste des modalités vues à l'entraînement. Elles
  sont lues dans l'encodeur du pipeline lui-même : c'est lui qui fait foi. Une modalité inconnue
  ne lève aucune erreur dans le modèle (`handle_unknown='infrequent_if_exist'`) : sans ce
  contrôle, une faute de frappe serait scorée en silence ;
- **si elle est obligatoire** : oui si elle n'était **jamais manquante** à l'entraînement. Le
  modèle n'a jamais vu ces variables imputées : les imputer en production, ce serait lui faire
  prédire hors de ce qu'il a appris. Les autres peuvent être absentes, le pipeline les impute ;
- **ses bornes plausibles** : des règles métier écrites ci-dessous (un âge entre 18 et 100 ans,
  un revenu strictement positif), **pas** le min et le max de l'entraînement. `CNT_CHILDREN`
  vaut au plus 19 à l'entraînement et 20 dans le jeu de test : des bornes apprises rejetteraient
  des clients réels. La validation rejette l'impossible ; l'inhabituel relève du monitoring de
  drift, qui disposera pour cela de la plage observée (`plage_entrainement`).

Le contrat porte aussi un **client exemple** (médiane de chaque variable numérique, modalité la
plus fréquente de chaque catégorie) et son score, calculé ici sans passer par le code de l'API.
C'est un agrégat, pas une ligne des données Home Credit : il peut être versionné. Il sert
d'exemple dans Swagger et de valeur de référence pour les tests.

Usage, avec les données de la mission 5 :

    uv run python scripts/build_contract.py "../../5-Initiez-vous au MLOps Partie 1/data/processed"
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio

RACINE = Path(__file__).resolve().parents[1]
ARTEFACTS = RACINE / "artefacts"

JOURS_PAR_AN = 365.25

# Règles métier : (motif du nom de variable, bornes, raison). Appliquées aux seules variables
# numériques ; la première règle qui correspond s'applique.
REGLES: list[tuple[str, dict[str, float], str]] = [
    (
        r"^DAYS_BIRTH$",
        {"ge": -100 * JOURS_PAR_AN, "le": -18 * JOURS_PAR_AN},
        "âge entre 18 et 100 ans, en jours avant la demande",
    ),
    (
        r"^DAYS_(EMPLOYED|REGISTRATION|ID_PUBLISH|LAST_PHONE_CHANGE)$",
        {"le": 0},
        "nombre de jours avant la demande",
    ),
    (r"^AMT_(INCOME_TOTAL|CREDIT|ANNUITY)$", {"gt": 0}, "montant strictement positif"),
    (r"^AMT_REQ_CREDIT_BUREAU_", {"ge": 0}, "nombre de demandes"),
    (r"^CNT_CHILDREN$", {"ge": 0, "le": 30}, "nombre d'enfants"),
    (r"^CNT_FAM_MEMBERS$", {"ge": 1, "le": 40}, "taille du foyer, demandeur compris"),
    (r"^EXT_SOURCE_\d$", {"ge": 0, "le": 1}, "score externe normalisé"),
    (r"^(FLAG_|REG_|LIVE_)", {"ge": 0, "le": 1}, "indicateur 0/1"),
    (r"^REGION_RATING_CLIENT", {"ge": 1, "le": 3}, "note de région de 1 à 3"),
    (r"^HOUR_APPR_PROCESS_START$", {"ge": 0, "le": 23}, "heure de la demande"),
    (r"^OWN_CAR_AGE$", {"ge": 0, "le": 100}, "âge du véhicule en années"),
    (r"^REGION_POPULATION_RELATIVE$", {"gt": 0, "le": 1}, "part de la population"),
]


def regle(nom: str) -> tuple[dict[str, float], str] | None:
    for motif, bornes, raison in REGLES:
        if re.match(motif, nom):
            return bornes, raison
    return None


def respecte(valeurs: pd.Series, bornes: dict[str, float]) -> pd.Series:
    ok = pd.Series(True, index=valeurs.index)
    if "ge" in bornes:
        ok &= valeurs >= bornes["ge"]
    if "gt" in bornes:
        ok &= valeurs > bornes["gt"]
    if "le" in bornes:
        ok &= valeurs <= bornes["le"]
    return ok | valeurs.isna()


def nettoyer_reference(df: pd.DataFrame) -> pd.DataFrame:
    """Copie volontaire de `ml.preprocessing.nettoyer` (mission 5), écrite en dur.

    Le score de référence ne doit pas dépendre du code de l'API qu'il sert à vérifier : si l'API
    lisait mal la règle du manifest, un score calculé avec le même code se tromperait de la même
    façon, et le test passerait quand même.
    """
    df = df.copy()
    drapeau = (df["DAYS_EMPLOYED"] == 365243).astype("int8")
    serie = df["DAYS_EMPLOYED"].astype("float64")
    df["DAYS_EMPLOYED"] = serie.mask(serie == 365243.0)
    df["DAYS_EMPLOYED_SENTINELLE"] = drapeau
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("donnees", type=Path, help="dossier contenant features.parquet")
    args = parser.parse_args()

    manifest = json.loads((ARTEFACTS / "manifest.json").read_text())
    chemin_modele = ARTEFACTS / manifest["fichier"]["nom"]
    sha = hashlib.sha256(chemin_modele.read_bytes()).hexdigest()
    if sha != manifest["fichier"]["sha256"]:
        sys.exit("Le modèle ne correspond pas au manifest : réexporter avant de bâtir le contrat.")
    pipeline = sio.load(chemin_modele, trusted=manifest["skops_trusted_types"])

    calculees = set(manifest["pretraitement"]["colonnes_calculees"])
    sentinelles = manifest["pretraitement"]["sentinelles"]
    entrees = [e for e in manifest["entrees"] if e["nom"] not in calculees]
    noms = [e["nom"] for e in entrees]

    entrainement = pd.read_parquet(args.donnees / "features.parquet", columns=noms)
    test = pd.read_parquet(args.donnees / "features_test.parquet", columns=noms)

    # Modalités : celles de l'encodeur du pipeline, qui fait foi.
    pretraitement = pipeline.named_steps["preprocessing"]
    transformeurs = {nom: (t, cols) for nom, t, cols in pretraitement.transformers_}
    encodeur_cat, colonnes_cat = transformeurs["cat"]
    encodeur = encodeur_cat.named_steps["encodage"]
    modalites = {
        c: [str(m) for m in cats]
        for c, cats in zip(colonnes_cat, encodeur.categories_, strict=True)
    }

    variables, exemple, erreurs, anomalies = [], {}, [], []
    for nom in noms:
        col = entrainement[nom]
        taux_manquants = float(col.isna().mean())
        v: dict = {
            "nom": nom,
            "obligatoire": taux_manquants == 0.0,
            "taux_manquants_entrainement": round(taux_manquants, 4),
        }
        if nom in modalites:
            v["type"] = "categorie"
            v["modalites"] = modalites[nom]
            exemple[nom] = str(col.mode().iloc[0])
        else:
            v["type"] = "nombre"
            reel = col.mask(col == sentinelles[nom]) if nom in sentinelles else col
            v["plage_entrainement"] = [float(reel.min()), float(reel.max())]
            exemple[nom] = float(col.median())
            trouvee = regle(nom)
            if trouvee:
                bornes, raison = trouvee
                v["bornes"], v["raison_bornes"] = bornes, raison
                if nom in sentinelles:
                    v["valeurs_speciales"] = [sentinelles[nom]]
                # Une règle qui rejette des clients d'entraînement est fausse : on s'arrête.
                # Sur le jeu de test, une violation est une anomalie que l'API refusera : on la
                # signale seulement.
                for jeu, df in (("entraînement", entrainement), ("test", test)):
                    valeurs = df[nom]
                    if nom in sentinelles:
                        valeurs = valeurs.mask(valeurs == sentinelles[nom])
                    hors = valeurs[~respecte(valeurs, bornes)]
                    if len(hors) and jeu == "entraînement":
                        erreurs.append(f"{nom} : {len(hors)} valeurs hors de {bornes}")
                    elif len(hors):
                        exemples = sorted(set(hors))[:5]
                        anomalies.append(f"{nom} : {len(hors)} client(s), valeurs {exemples}")
        variables.append(v)
    if erreurs:
        sys.exit("Règles incompatibles avec l'entraînement :\n  " + "\n  ".join(erreurs))

    # Score de référence du client exemple, calculé sans le code de l'API.
    x = nettoyer_reference(pd.DataFrame([exemple]))
    types = {"float": "float32", "double": "float64", "integer": "int8"}
    for e in manifest["entrees"]:
        if e["type"] in types:
            x[e["nom"]] = x[e["nom"]].astype(types[e["type"]])
    x = x[[e["nom"] for e in manifest["entrees"]]]
    score_exemple = float(pipeline.predict_proba(x)[0, 1])

    contrat = {
        "modele": {"nom": manifest["nom"], "version": manifest["version"], "sha256": sha},
        "genere_le": datetime.now(UTC).isoformat(timespec="seconds"),
        "lignes_entrainement": len(entrainement),
        "variables": variables,
        "exemple": exemple,
        "score_exemple": score_exemple,
    }
    texte = json.dumps(contrat, ensure_ascii=False, indent=1) + "\n"
    (ARTEFACTS / "contrat.json").write_text(texte)

    n_obl = sum(v["obligatoire"] for v in variables)
    n_bornes = sum("bornes" in v for v in variables)
    print(
        f"contrat : {len(variables)} variables · {n_obl} obligatoires"
        f" · {len(modalites)} catégories · {n_bornes} bornées · score exemple {score_exemple:.4f}"
        f" ({'refus' if score_exemple >= manifest['seuil_decision'] else 'accord'})"
    )
    print("test : valeurs que l'API refusera :", anomalies or "aucune")
    print(
        "test : clients avec un champ obligatoire manquant :",
        int(test[[v["nom"] for v in variables if v["obligatoire"]]].isna().any(axis=1).sum()),
    )
    hors_modalites = {c: sorted(set(test[c].dropna()) - set(m)) for c, m in modalites.items()}
    print("test : modalités inconnues du modèle :", {c: m for c, m in hors_modalites.items() if m})


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
