"""Limitation de débit : par adresse, fenêtre glissante de 60 s, 429 avec Retry-After."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.limite import LimiteDebit
from app.main import create_app
from scoring.config import Reglages
from tests.conftest import CLE, CLIENT_NORMAL


class Horloge:
    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class Requete:
    """Le strict nécessaire d'une requête Starlette : l'adresse du client."""

    def __init__(self, adresse: str):
        self.client = type("Client", (), {"host": adresse})()


@pytest.fixture
def horloge():
    return Horloge()


def test_au_dela_de_la_limite_429_avec_retry_after(horloge):
    limite = LimiteDebit(3, horloge)
    for _ in range(3):
        limite(Requete("1.2.3.4"))
    horloge.t += 20
    with pytest.raises(HTTPException) as e:
        limite(Requete("1.2.3.4"))
    assert e.value.status_code == 429
    assert e.value.headers["Retry-After"] == "40"  # le plus ancien appel sort dans 40 s


def test_fenetre_glissante(horloge):
    limite = LimiteDebit(2, horloge)
    limite(Requete("1.2.3.4"))
    horloge.t += 30
    limite(Requete("1.2.3.4"))
    horloge.t += 31  # le premier appel a plus de 60 s : une place se libère, une seule
    limite(Requete("1.2.3.4"))
    with pytest.raises(HTTPException):
        limite(Requete("1.2.3.4"))


def test_chaque_adresse_a_son_compteur(horloge):
    limite = LimiteDebit(1, horloge)
    limite(Requete("1.1.1.1"))
    limite(Requete("2.2.2.2"))
    with pytest.raises(HTTPException):
        limite(Requete("1.1.1.1"))


def test_memoire_bornee(horloge):
    limite = LimiteDebit(5, horloge)
    for i in range(1000):
        limite(Requete(f"10.0.{i // 256}.{i % 256}"))
    horloge.t += 61
    limite(Requete("9.9.9.9"))
    assert list(limite._appels) == ["9.9.9.9"]


def test_zero_desactive(horloge):
    limite = LimiteDebit(0, horloge)
    for _ in range(1000):
        limite(Requete("1.2.3.4"))


# --- Dans l'API ------------------------------------------------------------------------------


@pytest.fixture
def client_limite(modele, registre):
    reglages = Reglages(api_key=CLE, limite_par_minute=3, _env_file=None)
    with TestClient(create_app(reglages, modele, registre)) as c:
        yield c


def test_api_429_apres_la_limite(client_limite):
    entetes = {"X-API-Key": CLE}
    codes = [
        client_limite.get(f"/predict/{CLIENT_NORMAL}", headers=entetes).status_code
        for _ in range(4)
    ]
    assert codes == [200, 200, 200, 429]
    r = client_limite.get(f"/predict/{CLIENT_NORMAL}", headers=entetes)
    assert int(r.headers["Retry-After"]) > 0


def test_les_essais_de_cle_comptent(client_limite, exemple):
    """Sinon, deviner la clé par essais successifs ne serait pas freiné."""
    for _ in range(3):
        assert (
            client_limite.post("/predict", json=exemple, headers={"X-API-Key": "x"}).status_code
            == 401
        )
    r = client_limite.post("/predict", json=exemple, headers={"X-API-Key": CLE})
    assert r.status_code == 429


def test_supervision_non_limitee(client_limite):
    assert all(client_limite.get("/health").status_code == 200 for _ in range(10))
