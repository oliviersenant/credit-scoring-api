"""Journal des appels : chaque appel à /predict* est tracé, réussi ou non, et un appel refusé ne
laisse pas les données du client."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from scoring.config import Reglages
from scoring.journal import Appel
from tests.conftest import CLE, CLIENT_ANORMAL, CLIENT_INCONNU, CLIENT_NORMAL


class JournalMemoire:
    def __init__(self, en_panne: bool = False):
        self.appels: list[Appel] = []
        self.en_panne = en_panne
        self.ouvert = False

    def ouvrir(self) -> None:
        self.ouvert = True

    def enregistrer(self, appel: Appel) -> None:
        if self.en_panne:
            raise ConnectionError("base injoignable")
        self.appels.append(appel)

    def fermer(self) -> None:
        self.ouvert = False


@pytest.fixture
def journal():
    return JournalMemoire()


@pytest.fixture
def client(reglages, modele, registre, journal):
    with TestClient(create_app(reglages, modele, registre, journal)) as c:
        yield c


def seul_appel(journal: JournalMemoire) -> Appel:
    assert len(journal.appels) == 1
    return journal.appels[0]


# --- Appels réussis --------------------------------------------------------------------------


def test_post_reussi_trace_entrees_et_sortie(client, journal, entetes, exemple):
    r = client.post("/predict", json={**exemple, "EXT_SOURCE_1": None}, headers=entetes)
    appel = seul_appel(journal)
    corps = r.json()
    assert appel.request_id == r.headers["X-Request-ID"] == corps["request_id"]
    assert appel.route == "POST /predict"
    assert appel.code_http == 200
    assert (appel.score, appel.decision, appel.seuil) == (
        corps["score"],
        corps["decision"],
        corps["seuil"],
    )
    assert appel.model_version == "credit-scoring-v3"
    assert appel.commit_sha == "inconnu"
    assert appel.sk_id_curr is None
    assert appel.champs_invalides is None


def test_entrees_sans_valeurs_manquantes(client, journal, entetes, exemple):
    client.post("/predict", json={**exemple, "EXT_SOURCE_1": None}, headers=entetes)
    entrees = seul_appel(journal).entrees
    assert "EXT_SOURCE_1" not in entrees
    assert entrees["DAYS_BIRTH"] == exemple["DAYS_BIRTH"]
    assert None not in entrees.values()


def test_latences(client, journal, entetes, exemple):
    r = client.post("/predict", json=exemple, headers=entetes)
    appel = seul_appel(journal)
    assert appel.latence_inference_ms == r.json()["latency_ms"]
    # La latence totale contient l'inférence, plus la validation et la sérialisation.
    assert appel.latence_totale_ms >= appel.latence_inference_ms > 0


def test_get_client_connu(client, journal, entetes):
    client.get(f"/predict/{CLIENT_NORMAL}", headers=entetes)
    appel = seul_appel(journal)
    assert appel.route == "GET /predict/{sk_id_curr}"
    assert appel.sk_id_curr == CLIENT_NORMAL
    assert appel.entrees and appel.score is not None


# --- Appels refusés : tracés, sans les données du client -------------------------------------


def test_cle_absente(client, journal, exemple):
    client.post("/predict", json=exemple)
    appel = seul_appel(journal)
    assert appel.code_http == 401
    assert appel.entrees is None and appel.score is None


def test_dossier_hors_contrat(client, journal, entetes, exemple):
    del exemple["DAYS_BIRTH"]
    client.post("/predict", json={**exemple, "AMT_CREDIT": -5}, headers=entetes)
    appel = seul_appel(journal)
    assert appel.code_http == 422
    assert appel.champs_invalides == ["AMT_CREDIT", "DAYS_BIRTH"]
    assert appel.entrees is None


def test_client_du_fichier_hors_contrat(client, journal, entetes):
    client.get(f"/predict/{CLIENT_ANORMAL}", headers=entetes)
    appel = seul_appel(journal)
    assert appel.code_http == 422
    assert appel.sk_id_curr == CLIENT_ANORMAL
    assert appel.champs_invalides == ["REGION_RATING_CLIENT_W_CITY"]
    assert appel.entrees is None


def test_client_inconnu(client, journal, entetes):
    client.get(f"/predict/{CLIENT_INCONNU}", headers=entetes)
    appel = seul_appel(journal)
    assert (appel.code_http, appel.sk_id_curr) == (404, CLIENT_INCONNU)


@pytest.mark.parametrize(
    ("identifiant", "code"),
    [
        ("abc", 422),
        # Entier valide pour l'API (client inconnu), mais trop grand pour la colonne bigint.
        ("9" * 30, 404),
    ],
)
def test_identifiant_invalide_non_retenu(client, journal, entetes, identifiant, code):
    client.get(f"/predict/{identifiant}", headers=entetes)
    appel = seul_appel(journal)
    assert appel.code_http == code
    assert appel.sk_id_curr is None


def test_limite_de_debit(modele, registre, journal, entetes):
    reglages = Reglages(api_key=CLE, limite_par_minute=1, _env_file=None)
    with TestClient(create_app(reglages, modele, registre, journal)) as c:
        c.get(f"/predict/{CLIENT_NORMAL}", headers=entetes)
        c.get(f"/predict/{CLIENT_NORMAL}", headers=entetes)
    assert [a.code_http for a in journal.appels] == [200, 429]
    assert journal.appels[1].entrees is None


def test_supervision_non_tracee(client, journal):
    client.get("/health")
    client.get("/model")
    assert journal.appels == []


# --- Robustesse ------------------------------------------------------------------------------


def test_base_en_panne_la_prediction_repond(reglages, modele, registre, entetes, exemple, caplog):
    journal = JournalMemoire(en_panne=True)
    with TestClient(create_app(reglages, modele, registre, journal)) as c:
        r = c.post("/predict", json=exemple, headers=entetes)
    assert r.status_code == 200
    assert "non enregistré en base" in caplog.text


def test_journal_ouvert_au_demarrage_ferme_a_l_arret(reglages, modele, journal):
    with TestClient(create_app(reglages, modele, None, journal)) as c:
        assert journal.ouvert
        assert c.get("/health").json()["stockage"] == "postgres"
    assert not journal.ouvert


def test_ligne_json_sans_les_entrees(client, entetes, exemple, caplog):
    with caplog.at_level(logging.INFO, logger="scoring.appels"):
        r = client.post("/predict", json=exemple, headers=entetes)
    lignes = [json.loads(e.getMessage()) for e in caplog.records if e.name == "scoring.appels"]
    assert len(lignes) == 1
    assert lignes[0]["request_id"] == r.json()["request_id"]
    assert lignes[0]["score"] == r.json()["score"]
    assert "entrees" not in lignes[0]


def test_ligne_json_porte_la_duree_d_ecriture(client, entetes, exemple, caplog):
    """L'écriture en base est attendue par l'appelant mais absente de `latence_totale_ms` :
    sa durée est tracée à part."""
    with caplog.at_level(logging.INFO, logger="scoring.appels"):
        client.post("/predict", json=exemple, headers=entetes)
    ligne = next(json.loads(e.getMessage()) for e in caplog.records if e.name == "scoring.appels")
    assert ligne["ecriture_ms"] >= 0


def test_base_en_panne_pas_de_duree_d_ecriture(
    reglages, modele, registre, entetes, exemple, caplog
):
    journal = JournalMemoire(en_panne=True)
    with caplog.at_level(logging.INFO, logger="scoring.appels"):
        with TestClient(create_app(reglages, modele, registre, journal)) as c:
            c.post("/predict", json=exemple, headers=entetes)
    ligne = next(json.loads(e.getMessage()) for e in caplog.records if e.name == "scoring.appels")
    assert "ecriture_ms" not in ligne
