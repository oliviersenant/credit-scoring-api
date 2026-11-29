"""Le cœur métier, sans HTTP : chargement, prétraitement, prédiction."""

import json
import math
import shutil

import numpy as np
import pytest

from scoring.model import ModeleInvalide, ModeleScoring
from tests.conftest import ARTEFACTS


@pytest.fixture
def copie_artefacts(tmp_path):
    dossier = tmp_path / "artefacts"
    shutil.copytree(ARTEFACTS, dossier)
    return dossier


# --- Chargement : tout ou rien -------------------------------------------------------------


def test_modele_altere_refuse(copie_artefacts):
    fichier = copie_artefacts / "model.skops"
    fichier.write_bytes(fichier.read_bytes() + b"\0")
    with pytest.raises(ModeleInvalide, match="empreinte"):
        ModeleScoring.charger(copie_artefacts)


def test_contrat_d_un_autre_modele_refuse(copie_artefacts):
    chemin = copie_artefacts / "contrat.json"
    contrat = json.loads(chemin.read_text())
    contrat["modele"]["sha256"] = "0" * 64
    chemin.write_text(json.dumps(contrat))
    with pytest.raises(ModeleInvalide, match="autre modèle"):
        ModeleScoring.charger(copie_artefacts)


def test_artefacts_absents_refuses(tmp_path):
    with pytest.raises(ModeleInvalide, match="illisibles"):
        ModeleScoring.charger(tmp_path)


def test_regle_de_pretraitement_incoherente_refusee(copie_artefacts):
    chemin = copie_artefacts / "manifest.json"
    manifest = json.loads(chemin.read_text())
    manifest["pretraitement"]["colonnes_calculees"] = []
    chemin.write_text(json.dumps(manifest))
    with pytest.raises(ModeleInvalide, match="prétraitement"):
        ModeleScoring.charger(copie_artefacts)


# --- Prétraitement ---------------------------------------------------------------------------


def test_preparer_rend_les_447_colonnes_dans_l_ordre(modele, exemple):
    x = modele.preparer([exemple])
    assert list(x.columns) == [e["nom"] for e in modele.manifest["entrees"]]


def test_sentinelle_devient_manquante_avec_drapeau(modele, exemple):
    x = modele.preparer([{**exemple, "DAYS_EMPLOYED": 365243.0}, exemple])
    assert math.isnan(x["DAYS_EMPLOYED"].iloc[0])
    assert x["DAYS_EMPLOYED_SENTINELLE"].tolist() == [1, 0]
    assert x["DAYS_EMPLOYED"].iloc[1] == exemple["DAYS_EMPLOYED"]


def test_categorie_manquante_devient_nan(modele, exemple):
    # L'imputeur du pipeline ne reconnaît que NaN : un None passerait pour une modalité inconnue.
    x = modele.preparer([{**exemple, "OCCUPATION_TYPE": None}])
    assert x["OCCUPATION_TYPE"].isna().iloc[0]


def test_types_de_l_entrainement(modele, exemple):
    x = modele.preparer([exemple])
    assert x["AMT_CREDIT"].dtype == np.float32
    assert x["DAYS_EMPLOYED"].dtype == np.float64
    assert x["DAYS_EMPLOYED_SENTINELLE"].dtype == np.int8


# --- Prédiction ------------------------------------------------------------------------------


def test_score_de_reference_du_client_exemple(modele, contrat, exemple):
    """Le score servi égale celui calculé à la construction du contrat, sans le code de l'API."""
    assert modele.predire([exemple])[0].score == pytest.approx(contrat["score_exemple"], abs=1e-9)


def test_scores_sont_des_probabilites(modele, exemple):
    """Piège de la mission 5 : `predict` rend des classes seuillées à 0,5, pas des scores."""
    dossiers = [{**exemple, "EXT_SOURCE_3": v} for v in np.linspace(0.01, 0.95, 20)]
    scores = [p.score for p in modele.predire(dossiers)]
    assert all(0.0 < s < 1.0 for s in scores)
    assert not set(scores) <= {0.0, 1.0}
    assert len(set(scores)) > 1


def test_decision_suit_le_seuil(modele, exemple):
    dossiers = [{**exemple, "EXT_SOURCE_3": v} for v in np.linspace(0.01, 0.95, 20)]
    predictions = modele.predire(dossiers)
    assert any(p.refuse for p in predictions) and not all(p.refuse for p in predictions)
    assert all(p.refuse == (p.score >= modele.seuil) for p in predictions)
