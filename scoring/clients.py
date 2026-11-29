"""Clients connus, retrouvés par leur identifiant `SK_ID_CURR`.

Sert à la démonstration et au simulateur de trafic : `GET /predict/{sk_id_curr}` va chercher le
dossier ici, puis le fait passer par **la même validation** que `POST /predict`. Une seule voie
d'entrée vers le modèle : un client du fichier qui violerait le contrat est refusé de la même
façon qu'un appel extérieur.

Le fichier (`features_test.parquet`, clients de `application_test`) n'est jamais dans le dépôt
ni dans l'image : il est monté en volume au déploiement.
"""

from pathlib import Path
from typing import Any

import pandas as pd

IDENTIFIANT = "SK_ID_CURR"


class RegistreClients:
    def __init__(self, donnees: pd.DataFrame):
        self._donnees = donnees.set_index(IDENTIFIANT)
        if not self._donnees.index.is_unique:
            raise ValueError(f"identifiants {IDENTIFIANT} en double dans le fichier clients")

    @classmethod
    def charger(cls, chemin: Path, colonnes: list[str]) -> "RegistreClients":
        return cls(pd.read_parquet(chemin, columns=[IDENTIFIANT, *colonnes]))

    def __len__(self) -> int:
        return len(self._donnees)

    def identifiants(self) -> list[int]:
        return self._donnees.index.tolist()

    def dossier(self, sk_id_curr: int) -> dict[str, Any] | None:
        """Le dossier brut du client, valeurs manquantes en `None` ; `None` s'il est inconnu."""
        if sk_id_curr not in self._donnees.index:
            return None
        ligne = self._donnees.loc[sk_id_curr]
        return {
            c: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            for c, v in ligne.items()
        }
