"""Équivalence sur données réelles : le chemin de l'API rend exactement les scores du chemin
d'entraînement (mission 5) sur des clients Home Credit.

Ces données ne sont pas versionnées (licence Kaggle) : le test est **ignoré en CI** et tourne en
local quand `FEATURES_TEST` désigne `features_test.parquet`. Il complète le score de référence
synthétique de `test_model.py`, qui, lui, tourne partout.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scoring.clients import RegistreClients

CHEMIN = Path(
    os.environ.get(
        "FEATURES_TEST",
        "../../5-Initiez-vous au MLOps Partie 1/data/processed/features_test.parquet",
    )
)
pytestmark = pytest.mark.skipif(not CHEMIN.exists(), reason="données Home Credit absentes")


def reference_mission5(df: pd.DataFrame, colonnes: list[str], pipeline) -> np.ndarray:
    """Chemin d'entraînement, réécrit sans le code de l'API (`ml.preprocessing.nettoyer`)."""
    df = df.copy()
    drapeau = (df["DAYS_EMPLOYED"] == 365243).astype("int8")
    serie = df["DAYS_EMPLOYED"].astype("float64")
    df["DAYS_EMPLOYED"] = serie.mask(serie == 365243.0)
    df["DAYS_EMPLOYED_SENTINELLE"] = drapeau
    return pipeline.predict_proba(df[colonnes])[:, 1]


def test_api_egale_mission5_sur_clients_reels(modele):
    brutes = [v["nom"] for v in modele.contrat["variables"]]
    registre = RegistreClients.charger(CHEMIN, brutes)
    ids = np.random.default_rng(0).choice(registre.identifiants(), 500, replace=False)

    servis = []
    for i in ids:
        dossier = modele.schema.model_validate(registre.dossier(int(i))).model_dump()
        servis.append(modele.predire([dossier])[0].score)

    df = pd.read_parquet(CHEMIN).set_index("SK_ID_CURR").loc[ids]
    colonnes = [e["nom"] for e in modele.manifest["entrees"]]
    attendus = reference_mission5(df, colonnes, modele.pipeline)

    assert np.array_equal(np.array(servis), attendus)
