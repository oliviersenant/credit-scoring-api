"""Limitation de débit des routes de prédiction, par adresse IP.

Au plus `limite` appels par fenêtre glissante de 60 s et par adresse ; au-delà, 429 avec
l'en-tête `Retry-After` (secondes à attendre). La limite protège le modèle et le serveur
(2 vCPU partagés) d'un appelant trop pressé, et freine qui essaierait des clés d'API au hasard :
les appels refusés en 401 comptent aussi.

## Pourquoi ici et pas dans Caddy

Caddy, installé depuis le dépôt apt, n'a pas de module de limitation. L'ajouter imposerait de
sortir Caddy des mises à jour automatiques, sur la pièce la plus exposée du serveur. Ici, la
limite est testée en CI et versionnée avec l'API. Les appels en trop atteignent Python, mais
sont refusés en quelques microsecondes, avant la validation et le modèle.

## Hypothèses

- **Un seul processus** uvicorn : les compteurs vivent en mémoire. Avec plusieurs workers ou
  plusieurs conteneurs, chacun aurait les siens ; il faudrait un compteur partagé (Redis).
- **L'adresse est celle du client, pas celle de Caddy** : Caddy transmet l'adresse d'origine
  dans `X-Forwarded-For` (et écrase celle qu'enverrait le client), et uvicorn la reprend dans
  `request.client` parce que le compose de production l'y autorise (`FORWARDED_ALLOW_IPS`).
"""

import math
import time
from collections import deque

from fastapi import HTTPException, Request, status

FENETRE_S = 60.0


class LimiteDebit:
    def __init__(self, limite: int, horloge=time.monotonic):
        self.limite = limite
        self._horloge = horloge
        self._appels: dict[str, deque[float]] = {}
        self._dernier_menage = horloge()

    def __call__(self, request: Request) -> None:
        if self.limite <= 0:  # 0 = désactivée
            return
        maintenant = self._horloge()
        self._menage(maintenant)
        adresse = request.client.host if request.client else "inconnue"
        appels = self._appels.setdefault(adresse, deque(maxlen=self.limite))
        if len(appels) == self.limite and maintenant - appels[0] < FENETRE_S:
            attente = math.ceil(FENETRE_S - (maintenant - appels[0]))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Trop d'appels ({self.limite} par minute). Réessayer dans {attente} s.",
                headers={"Retry-After": str(attente)},
            )
        appels.append(maintenant)

    def _menage(self, maintenant: float) -> None:
        """Oublie les adresses sans appel récent, pour que la mémoire reste bornée."""
        if maintenant - self._dernier_menage < FENETRE_S:
            return
        self._appels = {a: d for a, d in self._appels.items() if maintenant - d[-1] < FENETRE_S}
        self._dernier_menage = maintenant
