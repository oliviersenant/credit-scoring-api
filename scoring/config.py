"""Réglages, lus dans l'environnement ou dans `.env` (voir `.env.example`)."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

RACINE = Path(__file__).resolve().parents[1]


class Reglages(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Obligatoire : sans clé, l'API refuse de démarrer plutôt que de s'ouvrir à tous.
    api_key: SecretStr
    artefacts_dir: Path = RACINE / "artefacts"
    # Fichier des clients connus, pour GET /predict/{sk_id_curr}. Facultatif : sans lui, l'API
    # démarre et cette route répond 503. Jamais copié dans l'image (licence Home Credit).
    clients_path: Path | None = None
    # Commit du code servi, posé dans l'image au build (ARG GIT_SHA). Exposé par /health : le
    # smoke test vérifie que c'est bien la nouvelle version qui répond, pas l'ancienne.
    git_sha: str = "inconnu"
    # Appels de prédiction admis par adresse IP et par minute (0 = sans limite).
    limite_par_minute: int = Field(60, ge=0)
    # Base des appels de prédiction (rôle `scoring_api`, droit d'insertion seul). Facultative :
    # sans elle, chaque appel n'est tracé que sur la sortie standard. Fournie, elle doit être
    # joignable au démarrage, sinon l'API refuse de démarrer.
    database_url: SecretStr | None = None
