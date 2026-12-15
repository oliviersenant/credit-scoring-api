"""Journal des appels de prédiction : chaque appel à `/predict*` laisse une trace.

## Pourquoi

Le modèle a appris sur une population ; il note en production une autre population, qui peut
s'éloigner de la première sans qu'aucune erreur ne le signale. Pour le voir, il faut garder ce
que l'API a reçu et ce qu'elle a répondu, puis le comparer à l'entraînement (data drift), et
suivre le fonctionnement du service (taux d'erreur, latence).

## Ce qui est enregistré

| Champ | Pour |
|---|---|
| `request_id`, `horodatage`, `route`, `code_http` | relier appel et réponse, compter les erreurs |
| `entrees` (succès seulement) | le drift des variables |
| `score`, `decision`, `seuil` | la distribution des scores, le taux de refus |
| `model_version`, `commit_sha` | savoir quel modèle et quel code ont répondu |
| `latence_inference_ms` | le temps du modèle seul (préparation + `predict_proba`) |
| `latence_totale_ms` | requête → réponse prête, **hors écriture en base** (voir plus bas) |
| `champs_invalides` (422) | quels champs les appelants envoient mal, **sans leurs valeurs** |

Les entrées ne sont gardées que pour les appels réussis : un appel refusé (clé fausse, dossier
hors contrat) n'a pas à laisser les données d'un client en base. La table l'impose elle-même
(contrainte `entrees_si_succes`).

## Deux sorties

1. **Une ligne JSON sur la sortie standard**, toujours, sans les entrées : lisible par
   `docker logs`, et trace de secours si la base est indisponible.
2. **Une ligne dans PostgreSQL** (table `predictions`, `deploy/postgres/02_schema.sql`), si
   `DATABASE_URL` est fourni. La base est faite pour l'analyse : requêtes SQL, chargement dans
   pandas pour Evidently et le dashboard.

L'écriture en base se fait **pendant** la requête, avant l'envoi de la réponse : l'appelant
l'attend donc, mais un appel auquel on a répondu est toujours tracé. La sortir du chemin de la
réponse (tâche de fond) ferait gagner ~6 ms sur le VPS, au prix d'appels perdus si l'API
s'arrête entre la réponse et l'écriture : pour des décisions de crédit, la trace passe avant.
Sa durée est mesurée et figure dans la ligne JSON (`ecriture_ms`). Une base en panne ne fait
pas échouer la prédiction : l'erreur est journalisée et la réponse part quand même.
"""

import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

TRACE = logging.getLogger("scoring.appels")


class JournalIndisponible(RuntimeError):
    """La base est injoignable, ou la table n'est pas prête pour l'API."""


@dataclass(frozen=True)
class Appel:
    request_id: str
    horodatage: datetime
    route: str
    code_http: int
    model_version: str
    commit_sha: str
    latence_totale_ms: float
    sk_id_curr: int | None = None
    entrees: dict[str, Any] | None = None
    score: float | None = None
    decision: str | None = None
    seuil: float | None = None
    latence_inference_ms: float | None = None
    champs_invalides: list[str] | None = None


class Journal(Protocol):
    def ouvrir(self) -> None: ...

    def enregistrer(self, appel: Appel) -> None: ...

    def fermer(self) -> None: ...


def configurer_trace() -> None:
    """Une ligne JSON brute par appel sur la sortie standard (uvicorn ne configure que ses
    propres loggers). Idempotent : plusieurs `create_app` n'ajoutent pas plusieurs sorties."""
    if not TRACE.handlers:
        sortie = logging.StreamHandler(sys.stdout)
        sortie.setFormatter(logging.Formatter("%(message)s"))
        TRACE.addHandler(sortie)
        TRACE.setLevel(logging.INFO)


def tracer(appel: Appel, ecriture_ms: float | None = None) -> None:
    """Ligne JSON sur la sortie standard, sans les entrées (trop lourdes pour des logs).

    `ecriture_ms` est la durée de l'insertion en base. Elle ne peut pas figurer dans la ligne
    insérée elle-même (elle n'est connue qu'une fois l'insertion faite) : on la trace ici,
    juste après.
    """
    ligne = {k: v for k, v in asdict(appel).items() if k != "entrees" and v is not None}
    ligne["horodatage"] = appel.horodatage.isoformat()
    if ecriture_ms is not None:
        ligne["ecriture_ms"] = ecriture_ms
    TRACE.info(json.dumps(ligne, ensure_ascii=False))


COLONNES = [
    "request_id",
    "horodatage",
    "route",
    "code_http",
    "sk_id_curr",
    "entrees",
    "score",
    "decision",
    "seuil",
    "model_version",
    "commit_sha",
    "latence_inference_ms",
    "latence_totale_ms",
    "champs_invalides",
]
INSERTION = (
    f"INSERT INTO predictions ({', '.join(COLONNES)}) "
    f"VALUES ({', '.join(f'%({c})s' for c in COLONNES)})"
)


class JournalPostgres:
    """Écrit chaque appel dans la table `predictions`.

    Le rôle de l'API (`scoring_api`) n'a que le droit d'insérer : il ne peut ni relire ni
    effacer les appels passés. Une API compromise ne donne pas accès à l'historique des clients.
    """

    def __init__(self, url: str, attente_s: float = 10.0):
        self._attente_s = attente_s
        # Un seul processus uvicorn, des écritures de ~1 ms : quelques connexions suffisent.
        self._pool = ConnectionPool(
            url,
            min_size=1,
            max_size=4,
            open=False,
            timeout=2.0,  # attente maximale d'une connexion libre, pendant une requête
            kwargs={"connect_timeout": 3, "application_name": "credit-scoring-api"},
        )

    def ouvrir(self) -> None:
        """Échec immédiat au démarrage si la base ou la table manque, comme pour le modèle."""
        try:
            self._pool.open(wait=True, timeout=self._attente_s)
            with self._pool.connection() as cx:
                autorise = cx.execute(
                    "SELECT has_table_privilege('predictions', 'INSERT')"
                ).fetchone()[0]
        except Exception as e:
            self._pool.close()
            raise JournalIndisponible(f"base des prédictions injoignable : {e}") from e
        if not autorise:
            self._pool.close()
            raise JournalIndisponible("le rôle de l'API ne peut pas écrire dans `predictions`")

    def enregistrer(self, appel: Appel) -> None:
        valeurs = asdict(appel)
        if appel.entrees is not None:
            valeurs["entrees"] = Jsonb(appel.entrees)
        with self._pool.connection() as cx:
            cx.execute(INSERTION, valeurs)

    def fermer(self) -> None:
        self._pool.close()
