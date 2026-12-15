"""Le modèle servi : chargé une fois, vérifié, puis appelé pour chaque dossier.

## Chargement : tout ou rien

`ModeleScoring.charger` vérifie l'empreinte SHA-256 du fichier, le charge en n'autorisant que les
types déclarés au manifest (skops n'exécute pas de code arbitraire, contrairement à pickle), puis
vérifie que le contrat d'entrée a été bâti pour **ce** modèle. Au moindre écart, il lève une
exception : l'API ne démarre pas, le smoke test du déploiement échoue, et la version cassée
n'atteint aucun client. Un modèle rechargé à chaque requête repousserait ces erreurs jusqu'aux
clients, et coûterait ~30 ms de plus par appel pour ~10 ms de prédiction.

## Prétraitement : la règle vient du manifest

La mission 5 nettoie les données **hors** du pipeline : `DAYS_EMPLOYED = 365243` (« sans emploi »)
devient `NaN`, et un drapeau `DAYS_EMPLOYED_SENTINELLE` est ajouté. Oublier cette étape ne lève
aucune erreur, mais déplace le score jusqu'à 0,03 et inverse des décisions. La règle est lue
dans `manifest.json` : elle voyage avec le modèle, comme le seuil.

## Décision

Le pipeline rend une probabilité de défaut (`predict_proba`, jamais `predict`, qui seuillerait à
0,5). Le crédit est refusé si elle atteint le seuil métier du manifest : `score >= seuil`,
comme à l'entraînement.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import skops.io as sio
from pydantic import BaseModel

from scoring.contrat import construire_schema

# Types de la signature MLflow → types pandas de l'entraînement. Reproduire les types exacts
# garantit que le modèle reçoit en production les mêmes nombres qu'à l'entraînement.
TYPES_PANDAS = {"float": "float32", "double": "float64", "integer": "int8", "string": "str"}


class ModeleInvalide(RuntimeError):
    """Les artefacts sont absents, altérés ou incohérents entre eux."""


@dataclass(frozen=True)
class Prediction:
    score: float
    refuse: bool


@dataclass(frozen=True)
class ModeleScoring:
    pipeline: Any
    manifest: dict[str, Any]
    contrat: dict[str, Any]
    schema: type[BaseModel]

    @classmethod
    def charger(cls, dossier: Path) -> "ModeleScoring":
        try:
            manifest = json.loads((dossier / "manifest.json").read_text())
            contrat = json.loads((dossier / "contrat.json").read_text())
            octets = (dossier / manifest["fichier"]["nom"]).read_bytes()
        except (OSError, KeyError, json.JSONDecodeError) as e:
            raise ModeleInvalide(f"artefacts illisibles dans {dossier} : {e}") from e

        sha = hashlib.sha256(octets).hexdigest()
        if sha != manifest["fichier"]["sha256"]:
            raise ModeleInvalide(f"empreinte du modèle {sha[:12]}… ≠ manifest")
        if contrat["modele"]["sha256"] != sha:
            raise ModeleInvalide("le contrat d'entrée a été bâti pour un autre modèle")

        pretraitement = manifest["pretraitement"]
        attendues = {f"{c}_SENTINELLE" for c in pretraitement["sentinelles"]}
        if attendues != set(pretraitement["colonnes_calculees"]):
            raise ModeleInvalide("règle de prétraitement incohérente avec les colonnes calculées")

        pipeline = sio.loads(octets, trusted=manifest["skops_trusted_types"])
        return cls(pipeline, manifest, contrat, construire_schema(contrat))

    @property
    def version(self) -> str:
        return f"{self.manifest['nom']}-v{self.manifest['version']}"

    @property
    def seuil(self) -> float:
        return float(self.manifest["seuil_decision"])

    def preparer(self, dossiers: list[dict[str, Any]]) -> pd.DataFrame:
        """Dossiers validés (variables brutes) → tableau de 447 colonnes attendu par le modèle.

        Chaque colonne est convertie au type de l'entraînement en numpy, puis le DataFrame est
        construit **en une fois**. Le modifier colonne par colonne (`df[c] = df[c].astype(…)`)
        coûtait ~80 ms par appel sur le VPS : 447 opérations pandas, chacune avec un coût fixe
        (copie, vérifications, réorganisation des blocs), pour un seul dossier.
        """
        sentinelles = self.manifest["pretraitement"]["sentinelles"]
        calculees = set(self.manifest["pretraitement"]["colonnes_calculees"])
        colonnes: dict[str, Any] = {}
        for e in self.manifest["entrees"]:
            nom, type_ = e["nom"], TYPES_PANDAS[e["type"]]
            if nom in calculees:  # posée avec sa colonne source
                continue
            valeurs = [d.get(nom) for d in dossiers]
            if type_ == "str":
                # None → NaN : l'imputeur du pipeline ne reconnaît que NaN comme manquant.
                colonnes[nom] = pd.array(np.array(valeurs, dtype=object), dtype="str")
                continue
            serie = np.array([np.nan if v is None else v for v in valeurs], dtype="float64")
            if nom in sentinelles:
                code = float(sentinelles[nom])
                colonnes[f"{nom}_SENTINELLE"] = (serie == code).astype("int8")
                serie[serie == code] = np.nan
            colonnes[nom] = serie.astype(type_)
        return pd.DataFrame({e["nom"]: colonnes[e["nom"]] for e in self.manifest["entrees"]})

    def predire(self, dossiers: list[dict[str, Any]]) -> list[Prediction]:
        scores = self.pipeline.predict_proba(self.preparer(dossiers))[:, 1]
        return [Prediction(float(s), bool(s >= self.seuil)) for s in np.asarray(scores)]
