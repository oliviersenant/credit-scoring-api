"""Schéma de validation des 446 variables, construit à partir de `artefacts/contrat.json`.

Les champs ne sont pas écrits à la main : `pydantic.create_model` les génère depuis le contrat,
produit à côté du modèle par `scripts/build_contract.py`. Un réentraînement apporte son contrat ;
ce code ne change pas.

Règles appliquées à chaque dossier :
- **aucun champ inconnu** (`extra="forbid"`). Un nom mal orthographié serait sinon ignoré, puis
  imputé par le pipeline : un score faux, sans erreur. Cela refuse aussi les colonnes que l'API
  calcule elle-même (`DAYS_EMPLOYED_SENTINELLE`) ;
- **types stricts** : un nombre envoyé en texte (`"12"`) ou un booléen est refusé, pas converti ;
- **ni `NaN` ni infini** : une valeur manquante s'écrit `null`, ou le champ est omis ;
- **champs obligatoires** : ceux qui n'étaient jamais manquants à l'entraînement ;
- **catégories** : seulement les modalités connues de l'encodeur ;
- **bornes métier**, sauf pour les valeurs spéciales déclarées (la sentinelle `365243`).
"""

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, create_model


def _verifier_bornes(bornes: dict[str, float], speciales: list[float]):
    def verifier(valeur: float | None) -> float | None:
        if valeur is None or valeur in speciales:
            return valeur
        if "ge" in bornes and not valeur >= bornes["ge"]:
            raise ValueError(f"doit être supérieur ou égal à {bornes['ge']}")
        if "gt" in bornes and not valeur > bornes["gt"]:
            raise ValueError(f"doit être strictement supérieur à {bornes['gt']}")
        if "le" in bornes and not valeur <= bornes["le"]:
            raise ValueError(f"doit être inférieur ou égal à {bornes['le']}")
        return valeur

    return verifier


def _champ(variable: dict[str, Any]) -> tuple[Any, Any]:
    description = variable.get("raison_bornes", "")
    if variable["type"] == "categorie":
        type_ = Literal[tuple(variable["modalites"])]
        n = len(variable["modalites"])
        info = Field(description=description or f"une des {n} modalités connues")
    else:
        bornes = variable.get("bornes", {})
        speciales = variable.get("valeurs_speciales", [])
        if speciales:
            # Bornes et exceptions ne s'expriment pas en contraintes Pydantic : validateur dédié.
            type_ = Annotated[float, AfterValidator(_verifier_bornes(bornes, speciales))]
            description += f" (valeurs spéciales admises : {speciales})"
            info = Field(strict=True, description=description)
        else:
            type_ = float
            info = Field(strict=True, description=description, **bornes)
    if variable["obligatoire"]:
        return Annotated[type_, info], ...
    return Annotated[type_ | None, info], None


def construire_schema(contrat: dict[str, Any]) -> type[BaseModel]:
    """Rend la classe Pydantic `DossierClient` décrite par le contrat."""
    champs = {v["nom"]: _champ(v) for v in contrat["variables"]}
    config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={"examples": [contrat["exemple"]]},
    )
    return create_model("DossierClient", __config__=config, **champs)
