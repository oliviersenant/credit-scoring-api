"""Authentification par clé d'API (en-tête `X-API-Key`).

La clé restreint l'accès aux détenteurs de la clé, sans identifier l'appelant. La comparaison
se fait en temps constant (`secrets.compare_digest`) : sa durée ne révèle rien de la clé.
"""

import secrets

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

# Déclaré comme schéma de sécurité OpenAPI : bouton « Authorize » dans Swagger.
# auto_error=False : notre propre 401, avec un message explicite.
cle_api_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verifier_cle_api(request: Request, cle: str | None = Security(cle_api_header)) -> None:
    attendue = request.app.state.reglages.api_key.get_secret_value()
    if cle is None or not secrets.compare_digest(cle.encode(), attendue.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Clé d'API absente ou invalide (en-tête X-API-Key).",
        )
