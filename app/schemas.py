"""Réponses de l'API. Le schéma d'entrée (`DossierClient`) est généré depuis le contrat."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    request_id: str = Field(description="Identifiant de la requête, repris dans les logs")
    sk_id_curr: int | None = Field(None, description="Identifiant du client, s'il est connu")
    score: float = Field(description="Probabilité de défaut de paiement, entre 0 et 1")
    decision: Literal["accorde", "refuse"] = Field(description="refuse si score >= seuil")
    seuil: float = Field(description="Seuil métier du modèle servi")
    model_version: str
    latency_ms: float = Field(description="Temps de préparation et de prédiction, en ms")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str
    commit: str = Field(description="Commit du code servi")
    clients_connus: int | None = Field(description="Taille du fichier clients, absent si non monté")
    stockage: Literal["postgres", "sortie standard"] = Field(
        description="Où sont journalisés les appels de prédiction"
    )


class ModelInfo(BaseModel):
    nom: str
    version: int
    run_id: str
    seuil_decision: float
    metriques: dict[str, float]
    entrainement: dict[str, Any]
    exporte_le: str
    sha256: str
    pretraitement: dict[str, Any]
    variables: int
    obligatoires: list[str]
