"""Dashboard de monitoring de l'API de scoring : santé du service, décisions, data drift.

    scripts/export_production.sh                              # données de production → data/
    uv run --project monitoring streamlit run monitoring/app.py

Source au choix : le dernier export de production (`data/production/predictions.csv`) ou une
base PostgreSQL joignable (par exemple la pile locale : `docker compose up`).
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import analyse  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
EXPORT = RACINE / "data" / "production" / "predictions.csv"
REFERENCE = RACINE / "data" / "reference"
URL_LOCALE = "postgresql://scoring_lecture:local@localhost:5433/scoring"

st.set_page_config(page_title="Monitoring · Scoring crédit", layout="wide")


@st.cache_data(show_spinner="Chargement des appels…")
def charger(source: str, valeur: str) -> pd.DataFrame:
    if source == "Export CSV":
        return analyse.charger_export(Path(valeur))
    return analyse.charger_postgres(valeur)


@st.cache_data(show_spinner="Chargement de la référence…")
def charger_reference() -> tuple[pd.DataFrame, pd.Series]:
    reference = pd.read_parquet(REFERENCE / "reference.parquet")
    importances = pd.read_csv(REFERENCE / "importances.csv", index_col=0)["part_du_gain"]
    return reference, importances


# --- Barre latérale --------------------------------------------------------------------------

st.sidebar.title("Réglages")
source = st.sidebar.radio("Source", ["Export CSV", "PostgreSQL"])
if source == "Export CSV":
    valeur = st.sidebar.text_input("Fichier", str(EXPORT))
else:
    valeur = st.sidebar.text_input("URL (rôle scoring_lecture)", URL_LOCALE, type="password")
pas = st.sidebar.selectbox("Fenêtre d'agrégation", ["1min", "5min", "15min", "1h"], index=1)
nb_variables = st.sidebar.slider("Variables suivies (par importance)", 5, 50, 20)
seuils = analyse.Seuils(
    pct_erreurs=st.sidebar.number_input("Alerte erreurs (%)", value=10.0),
    pct_429=st.sidebar.number_input("Alerte surcharge, 429 (%)", value=5.0),
    latence_p95_ms=st.sidebar.number_input("Alerte latence p95 (ms)", value=300.0),
    ecart_refus_pts=st.sidebar.number_input("Alerte écart de refus (points)", value=10.0),
    ecart_moyenne=st.sidebar.number_input("Alerte drift, écart de moyenne (σ)", value=0.25),
)

try:
    appels = charger(source, valeur)
    reference, importances = charger_reference()
except Exception as e:  # message lisible plutôt qu'une trace
    st.error(f"Données introuvables : {e}")
    st.stop()

debut, fin = appels["horodatage"].min(), appels["horodatage"].max()
periode = st.sidebar.slider(
    "Période",
    min_value=debut.to_pydatetime(),
    max_value=fin.to_pydatetime(),
    value=(debut.to_pydatetime(), fin.to_pydatetime()),
    format="DD/MM HH:mm",
)
appels = appels[appels["horodatage"].between(pd.Timestamp(periode[0]), pd.Timestamp(periode[1]))]
if appels.empty:
    st.warning("Aucun appel sur cette période.")
    st.stop()

variables = [v for v in importances.index if v in reference.columns][:nb_variables]
refus_reference = float((reference["decision"] == "refuse").mean() * 100)
f = analyse.fenetres(appels, pas)
ecarts = analyse.ecarts_de_moyenne(appels, reference, variables, pas)
champs = analyse.champs_refuses_par_fenetre(appels, pas)
liste_alertes = analyse.alertes(f, ecarts, refus_reference, seuils, champs)
ok = appels[appels["code_http"] == 200]

# --- En-tête et indicateurs ------------------------------------------------------------------

st.title("Monitoring · API de scoring crédit")
st.caption(
    f"{len(appels)} appels du {periode[0]:%d/%m %H:%M} au {periode[1]:%d/%m %H:%M} (UTC) · "
    f"modèle {', '.join(appels['model_version'].unique())} · "
    f"référence : {len(reference)} clients d'entraînement"
)

k = st.columns(5)
k[0].metric("Appels", f"{len(appels)}")
k[1].metric("Erreurs", f"{(appels['code_http'] != 200).mean():.1%}")
k[2].metric("Latence p95", f"{ok['latence_totale_ms'].quantile(0.95):.0f} ms")
pct_refus = (ok["decision"] == "refuse").mean() * 100
k[3].metric(
    "Taux de refus",
    f"{pct_refus:.1f} %",
    f"{pct_refus - refus_reference:+.1f} pts vs référence",
    delta_color="inverse",
)
k[4].metric("Alertes", f"{len(liste_alertes)}")

# --- Alertes ---------------------------------------------------------------------------------

st.header("Alertes")
if liste_alertes.empty:
    st.success("Aucune alerte sur la période.")
else:
    st.dataframe(liste_alertes, hide_index=True, width="stretch")
with st.expander("Comment lire les alertes"):
    st.markdown(
        """
- **erreurs** : part des appels refusés pour une autre raison qu'un client inconnu (404) ou
  qu'une surcharge (429), c'est-à-dire surtout des dossiers hors contrat (422). Le détail donne
  les champs en cause : un pic sur un seul champ signe en général un appelant qui a changé son
  format.
- **surcharge** : part de 429. Un appelant dépasse 60 appels par minute.
- **latence** : 95 % des appels réussis répondent sous ce temps (mesuré dans l'API).
- **décisions** : le taux de refus s'écarte de celui de la référence. Ce peut être un changement
  de clientèle, ou une variable qui dérive.
- **drift** : la moyenne d'une variable importante s'est déplacée de plus de *n* écarts-types
  par rapport à l'entraînement. À confirmer avec le rapport Evidently plus bas.
"""
    )

# --- Santé du service ------------------------------------------------------------------------

st.header("Santé du service")
g1, g2 = st.columns(2)
codes = (
    appels.assign(fenetre=appels["horodatage"].dt.floor(pas), code=appels["code_http"].astype(str))
    .groupby(["fenetre", "code"])
    .size()
    .reset_index(name="appels")
)
g1.plotly_chart(
    px.bar(
        codes,
        x="fenetre",
        y="appels",
        color="code",
        title="Appels par code de réponse",
        color_discrete_map={
            "200": "#2E7D32",
            "401": "#6A1B9A",
            "404": "#9E9E9E",
            "422": "#E65100",
            "429": "#C62828",
        },
    ),
    width="stretch",
)
latences = go.Figure()
for col, nom in [
    ("latence_p50_ms", "p50"),
    ("latence_p95_ms", "p95"),
    ("inference_p95_ms", "p95 modèle seul"),
]:
    latences.add_scatter(x=f.index, y=f[col], name=nom, mode="lines+markers")
latences.add_hline(y=seuils.latence_p95_ms, line_dash="dot", annotation_text="seuil p95")
latences.update_layout(title="Latence des appels réussis (ms)")
g2.plotly_chart(latences, width="stretch")

# --- Décisions -------------------------------------------------------------------------------

st.header("Scores et décisions")
d1, d2 = st.columns(2)
distributions = pd.concat(
    [
        pd.DataFrame({"score": reference["score"], "jeu": "référence (entraînement)"}),
        pd.DataFrame({"score": ok["score"], "jeu": "production"}),
    ]
)
histo = px.histogram(
    distributions,
    x="score",
    color="jeu",
    histnorm="percent",
    barmode="overlay",
    nbins=60,
    range_x=[0, 0.5],
    title="Distribution des scores",
)
seuil = float(ok["seuil"].iloc[0]) if len(ok) else 0.08
histo.add_vline(x=seuil, line_dash="dot", annotation_text=f"seuil {seuil:g}")
d1.plotly_chart(histo, width="stretch")
refus = go.Figure()
refus.add_scatter(x=f.index, y=f["pct_refus"], name="production", mode="lines+markers")
refus.add_hline(y=refus_reference, line_dash="dot", annotation_text="référence")
refus.update_layout(title="Taux de refus par fenêtre (%)")
d2.plotly_chart(refus, width="stretch")

# --- Data drift ------------------------------------------------------------------------------

st.header("Data drift")
st.caption(
    "Écart de moyenne par fenêtre, en écarts-types de la référence, pour les variables "
    "numériques les plus importantes du modèle (de haut en bas)."
)
if not ecarts.empty:
    carte = ecarts[[v for v in variables if v in ecarts.columns]].T
    st.plotly_chart(
        px.imshow(
            carte,
            aspect="auto",
            color_continuous_scale="Reds",
            zmin=0,
            zmax=max(1.0, float(carte.max().max())),
            labels={"x": "fenêtre", "y": "variable", "color": "σ"},
        ),
        width="stretch",
    )

st.subheader("Rapport Evidently sur la période")
st.caption(
    "Compare la distribution complète de chaque variable suivie à la référence (test ou distance "
    "choisis par Evidently selon le type et la taille). Calcul de quelques secondes."
)
if st.button("Calculer le rapport"):
    courant = analyse.entrees(appels, variables)
    with st.spinner("Evidently…"):
        instantane, tableau = analyse.rapport_drift(reference, courant, variables)
    tableau["importance"] = tableau["variable"].map(importances)
    tableau = tableau.sort_values("importance", ascending=False)
    st.metric("Variables en dérive", f"{int(tableau['derive'].sum())} / {len(tableau)}")
    st.dataframe(tableau, hide_index=True, width="stretch")
    st.download_button(
        "Télécharger le rapport HTML complet",
        instantane.get_html_str(as_iframe=False),
        file_name="rapport_drift.html",
        mime="text/html",
    )
