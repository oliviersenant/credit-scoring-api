"""Stockage dans PostgreSQL : schéma, droits des rôles, contraintes, et l'API de bout en bout.

Demande un serveur PostgreSQL jetable, désigné par `TEST_DATABASE_URL` (superutilisateur) ;
ignoré sinon. En CI, c'est un conteneur de service du job. En local :

    docker run -d --rm --name pg-test -e POSTGRES_PASSWORD=test -p 127.0.0.1:5439:5432 \\
        postgres:17-alpine
    TEST_DATABASE_URL=postgresql://postgres:test@localhost:5439/postgres uv run pytest

Chaque session de tests crée sa propre base, y joue `deploy/postgres/02_schema.sql` (le fichier
de production), puis la supprime.
"""

import os
import uuid
from datetime import UTC, datetime

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

from app.main import create_app
from scoring.config import RACINE, Reglages
from scoring.journal import Appel, JournalIndisponible, JournalPostgres
from tests.conftest import CLE

URL_ADMIN = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(URL_ADMIN is None, reason="TEST_DATABASE_URL absent")

SCHEMA = RACINE / "deploy" / "postgres" / "02_schema.sql"
MDP = "mdp-de-test"


@pytest.fixture(scope="module")
def base():
    """Base jetable avec le schéma de production ; rend les URL des deux rôles."""
    nom = f"test_scoring_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(URL_ADMIN, autocommit=True) as cx:
        for role in ("scoring_api", "scoring_lecture"):
            existe = cx.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", [role]).fetchone()
            verbe = "ALTER" if existe else "CREATE"
            cx.execute(f"{verbe} ROLE {role} LOGIN PASSWORD '{MDP}'")
        cx.execute(f"CREATE DATABASE {nom}")
    admin = make_conninfo(URL_ADMIN, dbname=nom)
    with psycopg.connect(admin, autocommit=True) as cx:
        cx.execute(SCHEMA.read_text())
    yield {
        "admin": admin,
        "api": make_conninfo(admin, user="scoring_api", password=MDP),
        "lecture": make_conninfo(admin, user="scoring_lecture", password=MDP),
    }
    with psycopg.connect(URL_ADMIN, autocommit=True) as cx:
        cx.execute(f"DROP DATABASE {nom} WITH (FORCE)")


def appel(**champs) -> Appel:
    valeurs = dict(
        request_id=uuid.uuid4().hex,
        horodatage=datetime.now(UTC),
        route="POST /predict",
        code_http=200,
        model_version="credit-scoring-v3",
        commit_sha="abc",
        latence_totale_ms=12.5,
        entrees={"DAYS_BIRTH": -12000, "CODE_GENDER": "F"},
        score=0.04,
        decision="accorde",
        seuil=0.08,
        latence_inference_ms=9.1,
    )
    return Appel(**{**valeurs, **champs})


@pytest.fixture
def journal(base):
    j = JournalPostgres(base["api"])
    j.ouvrir()
    yield j
    j.fermer()


def lire(base, request_id: str) -> dict:
    with psycopg.connect(base["lecture"]) as cx:
        cx.row_factory = psycopg.rows.dict_row
        requete = "SELECT * FROM predictions WHERE request_id = %s"
        return cx.execute(requete, [request_id]).fetchone()


# --- Écriture et relecture -------------------------------------------------------------------


def test_appel_reussi_ecrit_puis_relu(base, journal):
    a = appel()
    journal.enregistrer(a)
    ligne = lire(base, a.request_id)
    assert ligne["entrees"] == {"DAYS_BIRTH": -12000, "CODE_GENDER": "F"}
    assert (ligne["score"], ligne["decision"], ligne["code_http"]) == (0.04, "accorde", 200)
    assert ligne["horodatage"] == a.horodatage


def test_appel_refuse_avec_champs_invalides(base, journal):
    a = appel(
        code_http=422,
        entrees=None,
        score=None,
        decision=None,
        seuil=None,
        latence_inference_ms=None,
        champs_invalides=["AMT_CREDIT", "DAYS_BIRTH"],
    )
    journal.enregistrer(a)
    assert lire(base, a.request_id)["champs_invalides"] == ["AMT_CREDIT", "DAYS_BIRTH"]


# --- Contraintes : la base refuse ce que l'API ne doit jamais écrire -------------------------


def test_pas_de_donnees_client_pour_un_appel_refuse(journal):
    with pytest.raises(psycopg.errors.CheckViolation, match="entrees_si_succes"):
        journal.enregistrer(appel(code_http=401, score=None, decision=None))


def test_un_succes_porte_son_score(journal):
    with pytest.raises(psycopg.errors.CheckViolation, match="succes_complet"):
        journal.enregistrer(appel(score=None))


def test_score_hors_de_0_1_refuse(journal):
    with pytest.raises(psycopg.errors.CheckViolation):
        journal.enregistrer(appel(score=1.5))


# --- Droits : moindre privilège --------------------------------------------------------------


def test_l_api_ne_peut_ni_relire_ni_effacer(base):
    with psycopg.connect(base["api"]) as cx:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            cx.execute("SELECT * FROM predictions")
    with psycopg.connect(base["api"]) as cx:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            cx.execute("DELETE FROM predictions")


def test_la_lecture_ne_peut_pas_ecrire(base):
    with psycopg.connect(base["lecture"]) as cx:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            cx.execute("DELETE FROM predictions")


# --- Démarrage -------------------------------------------------------------------------------


def test_base_injoignable_au_demarrage():
    j = JournalPostgres("postgresql://scoring_api:x@127.0.0.1:1/scoring", attente_s=1)
    with pytest.raises(JournalIndisponible, match="injoignable"):
        j.ouvrir()


def test_role_sans_droit_d_ecriture(base):
    j = JournalPostgres(base["lecture"], attente_s=2)
    with pytest.raises(JournalIndisponible, match="ne peut pas écrire"):
        j.ouvrir()


# --- De bout en bout : l'API écrit, la lecture retrouve --------------------------------------


def test_api_vers_postgres(base, modele, registre, exemple):
    reglages = Reglages(api_key=CLE, database_url=base["api"], _env_file=None)
    with TestClient(create_app(reglages, modele, registre)) as c:
        assert c.get("/health").json()["stockage"] == "postgres"
        ok = c.post("/predict", json=exemple, headers={"X-API-Key": CLE})
        refuse = c.post("/predict", json=exemple)
    ligne = lire(base, ok.json()["request_id"])
    assert ligne["score"] == ok.json()["score"]
    assert len(ligne["entrees"]) == sum(v is not None for v in exemple.values())
    ligne = lire(base, refuse.headers["X-Request-ID"])
    assert ligne["code_http"] == 401 and ligne["entrees"] is None
