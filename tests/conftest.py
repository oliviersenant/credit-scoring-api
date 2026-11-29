"""Fixtures partagées.

Les tests tournent **sans aucune donnée Home Credit** : le modèle est le vrai (versionné dans
`artefacts/`), les dossiers sont synthétiques et dérivés du client exemple du contrat, qui est un
agrégat (médianes et modalités les plus fréquentes), pas une ligne des données.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from scoring.clients import RegistreClients
from scoring.config import RACINE, Reglages
from scoring.model import ModeleScoring

ARTEFACTS = RACINE / "artefacts"
CLE = "cle-de-test"

# Identifiants du fichier clients synthétique
CLIENT_NORMAL = 100001
CLIENT_SANS_EMPLOI = 100002
CLIENT_ANORMAL = 100003  # note de région à -1 : refusé par le contrat
CLIENT_INCONNU = 999999


@pytest.fixture(scope="session")
def contrat() -> dict:
    return json.loads((ARTEFACTS / "contrat.json").read_text())


@pytest.fixture(scope="session")
def modele() -> ModeleScoring:
    return ModeleScoring.charger(ARTEFACTS)


@pytest.fixture
def exemple(contrat) -> dict:
    return dict(contrat["exemple"])


@pytest.fixture(scope="session")
def registre(contrat) -> RegistreClients:
    ex = contrat["exemple"]
    lignes = [
        {"SK_ID_CURR": CLIENT_NORMAL, **ex, "EXT_SOURCE_1": None},
        {"SK_ID_CURR": CLIENT_SANS_EMPLOI, **ex, "DAYS_EMPLOYED": 365243.0},
        {"SK_ID_CURR": CLIENT_ANORMAL, **ex, "REGION_RATING_CLIENT_W_CITY": -1.0},
    ]
    return RegistreClients(pd.DataFrame(lignes))


@pytest.fixture
def reglages(tmp_path: Path) -> Reglages:
    return Reglages(api_key=CLE, artefacts_dir=ARTEFACTS, _env_file=None)


@pytest.fixture
def client(reglages, modele, registre):
    with TestClient(create_app(reglages, modele, registre)) as c:
        yield c


@pytest.fixture
def entetes() -> dict:
    return {"X-API-Key": CLE}
