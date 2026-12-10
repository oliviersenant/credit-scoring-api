"""Analyse de production sur un journal synthétique où l'on sait ce qui doit être détecté :
- de 10:00 à 10:30, trafic normal ;
- de 10:30 à 10:35, EXT_SOURCE_3 décalée (drift) ;
- de 10:40 à 10:45, un partenaire envoie CODE_GENDER mal formé (422) ;
- de 10:50 à 10:55, une rafale (429)."""

import json

import analyse
import numpy as np
import pandas as pd
import pytest

DEBUT = pd.Timestamp("2026-12-10 10:00", tz="UTC")


@pytest.fixture(scope="module")
def reference():
    r = np.random.default_rng(0)
    n = 5000
    return pd.DataFrame(
        {
            "EXT_SOURCE_3": r.normal(0.5, 0.15, n),
            "AMT_CREDIT": r.lognormal(13, 0.5, n),
            "CODE_GENDER": r.choice(["F", "M"], n, p=[0.65, 0.35]),
            "score": r.beta(1.2, 14, n),
        }
    )


def journal_synthetique(reference) -> pd.DataFrame:
    r = np.random.default_rng(1)
    lignes = []
    for s in range(3600):  # une heure, un appel par seconde
        t = DEBUT + pd.Timedelta(seconds=s)
        minute = s // 60
        dossier = reference.sample(1, random_state=s).iloc[0]
        code, champs = 200, None
        if 40 <= minute < 45 and r.random() < 0.7:
            code, champs = 422, "{CODE_GENDER}"
        elif 50 <= minute < 55 and r.random() < 0.4:
            code = 429
        elif r.random() < 0.02:
            code = 404
        entrees = None
        score = decision = None
        if code == 200:
            ext3 = dossier["EXT_SOURCE_3"] * (0.6 if 30 <= minute < 35 else 1.0)
            entrees = json.dumps(
                {
                    "EXT_SOURCE_3": ext3,
                    "AMT_CREDIT": dossier["AMT_CREDIT"],
                    "CODE_GENDER": dossier["CODE_GENDER"],
                }
            )
            score = float(dossier["score"]) + (0.05 if 30 <= minute < 35 else 0.0)
            decision = "refuse" if score >= 0.08 else "accorde"
        lignes.append(
            {
                "request_id": f"{s:032x}",
                "horodatage": t.isoformat(),
                "route": "POST /predict",
                "code_http": code,
                "sk_id_curr": None,
                "entrees": entrees,
                "score": score,
                "decision": decision,
                "seuil": 0.08,
                "model_version": "credit-scoring-v3",
                "commit_sha": "abc",
                "latence_inference_ms": 10.0 if code == 200 else None,
                "latence_totale_ms": 12.0 + r.random(),
                "champs_invalides": champs,
            }
        )
    return analyse.normaliser(pd.DataFrame(lignes))


@pytest.fixture(scope="module")
def appels(reference):
    return journal_synthetique(reference)


@pytest.fixture(scope="module")
def refus_reference(reference):
    return float((reference["score"] >= 0.08).mean() * 100)


def test_normaliser_lit_l_export(appels):
    assert appels["horodatage"].dt.tz is not None
    assert isinstance(appels.loc[appels["code_http"] == 200, "entrees"].iloc[0], dict)
    assert appels.loc[appels["code_http"] == 422, "champs_invalides"].iloc[0] == ["CODE_GENDER"]


def test_entrees_une_colonne_par_variable(appels):
    tableau = analyse.entrees(appels, ["EXT_SOURCE_3", "CODE_GENDER", "ABSENTE"])
    assert len(tableau) == (appels["code_http"] == 200).sum()
    assert tableau["ABSENTE"].isna().all()


def test_fenetres(appels):
    f = analyse.fenetres(appels)
    assert len(f) == 12
    assert f["appels"].sum() == 3600
    assert f.loc[DEBUT + pd.Timedelta(minutes=40), "pct_422"] > 50
    assert f.loc[DEBUT, "pct_422"] == 0


def test_chaque_incident_donne_son_alerte(appels, reference, refus_reference):
    f = analyse.fenetres(appels)
    ecarts = analyse.ecarts_de_moyenne(appels, reference, ["EXT_SOURCE_3", "AMT_CREDIT"])
    champs = analyse.champs_refuses_par_fenetre(appels)
    a = analyse.alertes(f, ecarts, refus_reference, champs_par_fenetre=champs)
    par_type = a.groupby("type")["debut"].apply(set)

    assert par_type["drift"] == {DEBUT + pd.Timedelta(minutes=30)}
    assert "EXT_SOURCE_3" in a.loc[a["type"] == "drift", "detail"].iloc[0]
    assert par_type["erreurs"] == {DEBUT + pd.Timedelta(minutes=40)}
    assert "CODE_GENDER" in a.loc[a["type"] == "erreurs", "detail"].iloc[0]
    assert par_type["surcharge"] == {DEBUT + pd.Timedelta(minutes=50)}
    assert DEBUT + pd.Timedelta(minutes=30) in par_type["décisions"]
    assert "latence" not in par_type


def test_pas_d_alerte_sur_trafic_normal(appels, reference, refus_reference):
    normal = appels[appels["horodatage"] < DEBUT + pd.Timedelta(minutes=30)]
    f = analyse.fenetres(normal)
    ecarts = analyse.ecarts_de_moyenne(normal, reference, ["EXT_SOURCE_3", "AMT_CREDIT"])
    assert analyse.alertes(f, ecarts, refus_reference).empty


def test_rapport_drift_repere_la_variable_decalee(appels, reference):
    variables = ["EXT_SOURCE_3", "AMT_CREDIT", "CODE_GENDER"]
    derive = appels[
        appels["horodatage"].between(
            DEBUT + pd.Timedelta(minutes=30), DEBUT + pd.Timedelta(minutes=35), inclusive="left"
        )
    ]
    _, tableau = analyse.rapport_drift(reference, analyse.entrees(derive, variables), variables)
    derives = set(tableau.loc[tableau["derive"], "variable"])
    assert derives == {"EXT_SOURCE_3"}


def test_auc_adversariale(appels, reference):
    variables = ["EXT_SOURCE_3", "AMT_CREDIT", "CODE_GENDER"]
    normal = analyse.entrees(appels[appels["horodatage"] < DEBUT + pd.Timedelta(minutes=30)])
    assert analyse.auc_adversariale(reference, normal, variables) < 0.6
    decale = normal.assign(EXT_SOURCE_3=normal["EXT_SOURCE_3"] * 0.6)
    assert analyse.auc_adversariale(reference, decale, variables) > 0.7


def test_fenetre_trop_petite_ecartee(appels, reference):
    """Un dossier isolé ne fait pas une moyenne : sa fenêtre n'apparaît pas."""
    isole = appels[appels["code_http"] == 200].head(1)
    assert analyse.ecarts_de_moyenne(isole, reference, ["EXT_SOURCE_3"]).empty
