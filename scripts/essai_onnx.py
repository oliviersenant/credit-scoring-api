"""Essai de conversion du pipeline servi en ONNX, pour ONNX Runtime.

    uv run --with skl2onnx --with onnxmltools --with onnxruntime python -m scripts.essai_onnx

Ces trois librairies ne sont pas des dépendances du projet : l'essai a conclu à ne pas adopter
ONNX (voir `notebooks/02_optimisation.ipynb`). Le script rejoue la conversion et rapporte où elle
échoue, avec la version des convertisseurs.

## Ce qui bloque

1. **Imputation des variables texte.** Le pipeline remplace les catégories manquantes (`NaN`)
   par la plus fréquente. Le convertisseur de `SimpleImputer` n'accepte une valeur manquante
   texte que si c'est une chaîne. Contournable : coder le manquant `""` côté ONNX, en gardant
   les modalités apprises (`statistics_`).
2. **Modalités rares de l'encodeur.** `OneHotEncoder(handle_unknown="infrequent_if_exist",
   min_frequency=0.001)` regroupe les modalités rares dans une colonne commune. Le convertisseur
   ne sait pas le faire. Le contourner, c'est réécrire cet encodage à la main dans le graphe
   ONNX : un second prétraitement à maintenir, qui peut s'écarter de l'entraînement sans erreur.
"""

import copy
import warnings

from scoring.config import RACINE
from scoring.model import ModeleScoring


def convertir(pipeline, entrees: list[dict]):
    from lightgbm import LGBMClassifier
    from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
    from skl2onnx import convert_sklearn, update_registered_converter
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType
    from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes

    update_registered_converter(
        LGBMClassifier,
        "LightGbmLGBMClassifier",
        calculate_linear_classifier_output_shapes,
        convert_lightgbm,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )
    # Une entrée par variable : le ColumnTransformer sélectionne les colonnes par leur nom.
    types = [
        (
            e["nom"],
            StringTensorType([None, 1]) if e["type"] == "string" else FloatTensorType([None, 1]),
        )
        for e in entrees
    ]
    return convert_sklearn(
        pipeline,
        initial_types=types,
        options={id(pipeline.steps[-1][1]): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},
    )


def main() -> None:
    import onnxmltools
    import skl2onnx

    warnings.filterwarnings("ignore")
    print(f"skl2onnx {skl2onnx.__version__}, onnxmltools {onnxmltools.__version__}\n")
    modele = ModeleScoring.charger(RACINE / "artefacts")
    entrees = modele.manifest["entrees"]

    essais = [("pipeline servi, tel quel", copy.deepcopy(modele.pipeline))]
    contourne = copy.deepcopy(modele.pipeline)
    cat = contourne.steps[0][1].named_transformers_["cat"]
    cat.steps[0][1].missing_values = ""  # manquant codé "" ; modalités apprises inchangées
    essais.append(('manquant texte codé ""', contourne))

    for nom, pipeline in essais:
        try:
            convertir(pipeline, entrees)
            print(f"{nom} : conversion réussie")
        except NotImplementedError as e:
            print(f"{nom} : échec\n    {type(e).__name__}: {e}\n")


if __name__ == "__main__":
    main()
