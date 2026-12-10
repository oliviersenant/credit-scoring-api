"""L'API de bout en bout, cas critiques compris : tout dossier hors contrat est refusé (422)
avant d'atteindre le modèle."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import (
    CLIENT_ANORMAL,
    CLIENT_INCONNU,
    CLIENT_NORMAL,
    CLIENT_SANS_EMPLOI,
)


def champs_en_erreur(reponse) -> set[str]:
    return {e["loc"][-1] for e in reponse.json()["detail"]}


# --- Supervision -----------------------------------------------------------------------------


def test_health_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_version": "credit-scoring-v3",
        "commit": "inconnu",
        "clients_connus": 3,
        "stockage": "sortie standard",
    }


def test_fiche_du_modele(client, modele):
    r = client.get("/model").json()
    assert r["seuil_decision"] == modele.seuil
    assert r["variables"] == 446
    assert r["sha256"] == modele.manifest["fichier"]["sha256"]
    assert "DAYS_BIRTH" in r["obligatoires"]


def test_chaque_reponse_porte_un_identifiant(client):
    assert len(client.get("/health").headers["X-Request-ID"]) == 32


def test_swagger_documente_les_446_champs(client):
    schema = client.get("/openapi.json").json()["components"]["schemas"]["DossierClient"]
    assert len(schema["properties"]) == 446
    assert "DAYS_BIRTH" in schema["required"]


# --- Prédiction nominale ---------------------------------------------------------------------


def test_predict_rend_score_et_decision(client, entetes, contrat, exemple):
    r = client.post("/predict", json=exemple, headers=entetes)
    assert r.status_code == 200
    corps = r.json()
    assert corps["score"] == pytest.approx(contrat["score_exemple"], abs=1e-9)
    assert corps["decision"] == "accorde"
    assert corps["seuil"] == 0.08
    assert corps["model_version"] == "credit-scoring-v3"
    assert corps["request_id"] == r.headers["X-Request-ID"]
    assert corps["latency_ms"] > 0


def test_score_servi_egal_score_local(client, entetes, modele, exemple):
    """Le score qui sort de HTTP est celui du modèle chargé localement, à l'identique."""
    for ext in (0.05, 0.3, 0.7):
        dossier = {**exemple, "EXT_SOURCE_3": ext}
        servi = client.post("/predict", json=dossier, headers=entetes).json()["score"]
        assert servi == modele.predire([dossier])[0].score


def test_decision_refus_au_dessus_du_seuil(client, entetes, exemple):
    risque = {**exemple, "EXT_SOURCE_1": 0.05, "EXT_SOURCE_2": 0.05, "EXT_SOURCE_3": 0.05}
    corps = client.post("/predict", json=risque, headers=entetes).json()
    assert corps["score"] >= corps["seuil"]
    assert corps["decision"] == "refuse"


def test_champ_facultatif_omis_ou_null_accepte(client, entetes, exemple):
    sans = {k: v for k, v in exemple.items() if k != "EXT_SOURCE_1"}
    assert client.post("/predict", json=sans, headers=entetes).status_code == 200
    nul = {**exemple, "EXT_SOURCE_1": None}
    assert client.post("/predict", json=nul, headers=entetes).status_code == 200


def test_sentinelle_sans_emploi_acceptee(client, entetes, exemple):
    dossier = {**exemple, "DAYS_EMPLOYED": 365243}
    assert client.post("/predict", json=dossier, headers=entetes).status_code == 200


# --- Clé d'API -------------------------------------------------------------------------------


@pytest.mark.parametrize("entetes_envoyes", [{}, {"X-API-Key": "mauvaise-cle"}])
def test_cle_absente_ou_fausse_401(client, exemple, entetes_envoyes):
    r = client.post("/predict", json=exemple, headers=entetes_envoyes)
    assert r.status_code == 401
    assert client.get(f"/predict/{CLIENT_NORMAL}", headers=entetes_envoyes).status_code == 401


# --- Cas critiques : dossier hors contrat → 422 ----------------------------------------------


def test_champ_obligatoire_manquant(client, entetes, exemple):
    del exemple["DAYS_BIRTH"]
    r = client.post("/predict", json=exemple, headers=entetes)
    assert r.status_code == 422
    assert champs_en_erreur(r) == {"DAYS_BIRTH"}


def test_champ_obligatoire_a_null(client, entetes, exemple):
    r = client.post("/predict", json={**exemple, "AMT_CREDIT": None}, headers=entetes)
    assert r.status_code == 422
    assert champs_en_erreur(r) == {"AMT_CREDIT"}


@pytest.mark.parametrize(
    ("champ", "valeur"),
    [
        ("DAYS_BIRTH", 9000),  # âge négatif : né après la demande
        ("DAYS_BIRTH", -3000),  # 8 ans
        ("DAYS_BIRTH", -40000),  # 109 ans
        ("AMT_INCOME_TOTAL", 0),  # revenu nul
        ("AMT_CREDIT", -5000),
        ("EXT_SOURCE_2", 1.5),
        ("CNT_CHILDREN", -1),
        ("REGION_RATING_CLIENT_W_CITY", -1),
        ("FLAG_DOCUMENT_3", 2),
        ("DAYS_EMPLOYED", 12),  # positif, et pas la sentinelle
    ],
)
def test_valeur_hors_bornes(client, entetes, exemple, champ, valeur):
    r = client.post("/predict", json={**exemple, champ: valeur}, headers=entetes)
    assert r.status_code == 422
    assert champs_en_erreur(r) == {champ}


@pytest.mark.parametrize(
    ("champ", "valeur"),
    [
        ("AMT_CREDIT", "abc"),
        ("AMT_CREDIT", "250000"),  # nombre envoyé en texte : refusé, pas converti
        ("AMT_CREDIT", True),
        ("AMT_CREDIT", [250000]),
        ("CODE_GENDER", 1),
    ],
)
def test_type_incorrect(client, entetes, exemple, champ, valeur):
    r = client.post("/predict", json={**exemple, champ: valeur}, headers=entetes)
    assert r.status_code == 422
    assert champs_en_erreur(r) == {champ}


@pytest.mark.parametrize("valeur", ["Z", "f", ""])
def test_modalite_inconnue(client, entetes, exemple, valeur):
    """Le modèle accepterait la modalité en silence (`infrequent_if_exist`) : l'API la refuse."""
    r = client.post("/predict", json={**exemple, "CODE_GENDER": valeur}, headers=entetes)
    assert r.status_code == 422


@pytest.mark.parametrize("champ", ["AMT_CREDT", "DAYS_EMPLOYED_SENTINELLE", "TARGET"])
def test_champ_inconnu(client, entetes, exemple, champ):
    """Une faute de frappe serait sinon ignorée, puis imputée : un score faux sans erreur."""
    r = client.post("/predict", json={**exemple, champ: 1}, headers=entetes)
    assert r.status_code == 422
    assert champs_en_erreur(r) == {champ}


@pytest.mark.parametrize("litteral", ["NaN", "Infinity", "-Infinity"])
def test_nan_et_infini_refuses(client, entetes, exemple, litteral):
    import json

    corps = json.dumps({**exemple, "AMT_ANNUITY": 0.0}).replace(
        '"AMT_ANNUITY": 0.0', f'"AMT_ANNUITY": {litteral}'
    )
    r = client.post(
        "/predict", content=corps, headers={**entetes, "Content-Type": "application/json"}
    )
    assert r.status_code == 422


def test_erreur_ne_renvoie_pas_les_donnees_recues(client, entetes, exemple):
    r = client.post("/predict", json={**exemple, "AMT_CREDIT": -123456.0}, headers=entetes)
    assert r.status_code == 422
    assert "-123456" not in r.text
    assert all("input" not in e for e in r.json()["detail"])


@pytest.mark.parametrize("corps", ["pas du json", "[]", "{}"])
def test_corps_invalide(client, entetes, corps):
    r = client.post(
        "/predict", content=corps, headers={**entetes, "Content-Type": "application/json"}
    )
    assert r.status_code == 422


# --- Client connu : GET /predict/{sk_id_curr} ------------------------------------------------


def test_client_connu(client, entetes, modele, registre):
    r = client.get(f"/predict/{CLIENT_NORMAL}", headers=entetes)
    assert r.status_code == 200
    assert r.json()["sk_id_curr"] == CLIENT_NORMAL
    assert r.json()["score"] == modele.predire([registre.dossier(CLIENT_NORMAL)])[0].score


def test_client_sans_emploi(client, entetes):
    assert client.get(f"/predict/{CLIENT_SANS_EMPLOI}", headers=entetes).status_code == 200


def test_client_inconnu_404(client, entetes):
    assert client.get(f"/predict/{CLIENT_INCONNU}", headers=entetes).status_code == 404


def test_client_hors_contrat_422(client, entetes):
    """Les clients du fichier passent par la même validation que les appels extérieurs."""
    r = client.get(f"/predict/{CLIENT_ANORMAL}", headers=entetes)
    assert r.status_code == 422
    assert champs_en_erreur(r) == {"REGION_RATING_CLIENT_W_CITY"}


@pytest.mark.parametrize("identifiant", ["abc", "0", "-5"])
def test_identifiant_invalide(client, entetes, identifiant):
    assert client.get(f"/predict/{identifiant}", headers=entetes).status_code == 422


def test_identifiants_en_double_refuses():
    import pandas as pd

    from scoring.clients import RegistreClients

    with pytest.raises(ValueError, match="double"):
        RegistreClients(pd.DataFrame({"SK_ID_CURR": [1, 1], "AMT_CREDIT": [1.0, 2.0]}))


def test_fichier_clients_introuvable_l_api_demarre(modele, entetes, tmp_path):
    from scoring.config import Reglages
    from tests.conftest import CLE

    reglages = Reglages(api_key=CLE, clients_path=tmp_path / "absent.parquet", _env_file=None)
    with TestClient(create_app(reglages, modele)) as c:
        assert c.get("/health").json()["clients_connus"] is None
        assert c.get(f"/predict/{CLIENT_NORMAL}", headers=entetes).status_code == 503


def test_sans_fichier_clients_503(reglages, modele, entetes):
    with TestClient(create_app(reglages, modele)) as c:
        assert c.get(f"/predict/{CLIENT_NORMAL}", headers=entetes).status_code == 503
        assert c.get("/health").json()["clients_connus"] is None


# --- Démarrage -------------------------------------------------------------------------------


def test_sans_cle_l_api_ne_demarre_pas(monkeypatch):
    from pydantic import ValidationError

    from scoring.config import Reglages

    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Reglages(_env_file=None)
