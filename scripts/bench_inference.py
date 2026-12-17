"""Banc d'essai de l'inférence : temps de chaque étape, un dossier par appel, avant et après
l'optimisation de `preparer()`.

    uv run python -m scripts.bench_inference          # PC, features_test de la mission 5
    uv run python -m scripts.bench_inference --json data/bench/pc.json
    # Sur le VPS, dans le conteneur de l'API (mêmes librairies, même CPU que la production).
    # scripts/ n'est pas dans l'image (.dockerignore) : le script passe par l'entrée standard.
    docker exec -i -w /app scoring-api-1 python - --clients /data/features_test.parquet \\
        --json - < scripts/bench_inference.py > data/bench/vps.json

## Ce qui est mesuré

Le chemin d'un `POST /predict`, étape par étape, sur les mêmes dossiers réels :

| Étape | Code |
|---|---|
| validation du contrat | `modele.schema.model_validate` (Pydantic) |
| préparation, **avant** | `preparer_colonne_par_colonne` (servie avant le commit `01e97a2`) |
| préparation, **après** | `ModeleScoring.preparer` (DataFrame construit en une fois) |
| préprocesseur | imputation, standardisation, encodage (`ColumnTransformer` du pipeline) |
| modèle | `predict_proba` de LightGBM seul, threads par défaut (`n_jobs=-1`) puis 1 thread |
| total | `ModeleScoring.predire`, avant et après |

Puis le coût **par dossier** selon la taille du lot (1, 10, 100, 1 000 dossiers par appel), qui
sépare le coût fixe d'un appel de son coût par dossier.

## Précautions de mesure

- Un dossier par appel, comme en production : un lot amortirait les coûts fixes et cacherait
  le vrai goulot.
- Chauffe avant chaque série (caches, allocations) ; médiane et 95ᵉ centile, pas la moyenne,
  sensible aux interruptions du système.
- Avant de chronométrer, l'ancienne et la nouvelle préparation sont comparées sur tous les
  dossiers : une optimisation qui changerait les nombres reçus par le modèle ne compte pas.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import sklearn

from scoring.clients import RegistreClients
from scoring.config import RACINE
from scoring.model import TYPES_PANDAS, ModeleScoring

FEATURES_TEST = (
    RACINE.parent.parent / "5-Initiez-vous au MLOps Partie 1/data/processed/features_test.parquet"
)
LOTS = (1, 10, 100, 1000)


def preparer_colonne_par_colonne(modele: ModeleScoring, dossiers: list[dict]) -> pd.DataFrame:
    """Version de `preparer()` servie avant le commit `01e97a2`, gardée comme point de départ.

    Elle modifie le DataFrame colonne par colonne : 447 opérations pandas par appel, chacune
    avec un coût fixe (copie, vérifications, réorganisation des blocs internes).
    """
    entrees = modele.manifest["entrees"]
    calculees = set(modele.manifest["pretraitement"]["colonnes_calculees"])
    brutes = [e["nom"] for e in entrees if e["nom"] not in calculees]
    df = pd.DataFrame(dossiers, columns=brutes)
    for colonne, valeur in modele.manifest["pretraitement"]["sentinelles"].items():
        serie = df[colonne].astype("float64")
        df[f"{colonne}_SENTINELLE"] = (serie == valeur).astype("int8")
        df[colonne] = serie.mask(serie == float(valeur))
    for e in entrees:
        type_ = TYPES_PANDAS[e["type"]]
        if type_ == "str":
            df[e["nom"]] = pd.Series(df[e["nom"]].to_numpy(dtype=object), dtype="str")
        else:
            df[e["nom"]] = df[e["nom"]].astype(type_)
    return df[[e["nom"] for e in entrees]]


def chronometrer(f: Callable[[Any], Any], xs: list, chauffe: int = 20) -> dict[str, float]:
    """Médiane et 95ᵉ centile, en millisecondes, d'un appel de `f` sur chaque élément."""
    for x in xs[:chauffe]:
        f(x)
    durees = []
    for x in xs:
        debut = time.perf_counter()
        f(x)
        durees.append((time.perf_counter() - debut) * 1000)
    durees.sort()
    return {
        "p50_ms": round(statistics.median(durees), 3),
        "p95_ms": round(durees[int(0.95 * (len(durees) - 1))], 3),
    }


def machine() -> dict[str, Any]:
    cpu = platform.processor()
    try:
        for ligne in Path("/proc/cpuinfo").read_text().splitlines():
            if ligne.startswith("model name"):
                cpu = ligne.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "coeurs": os.cpu_count(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }


def charger(clients: Path, n: int, graine: int = 0) -> tuple[ModeleScoring, list[dict], list[dict]]:
    """Le modèle servi, `n` dossiers bruts tirés au hasard et leur version validée."""
    modele = ModeleScoring.charger(RACINE / "artefacts")
    registre = RegistreClients.charger(clients, [v["nom"] for v in modele.contrat["variables"]])
    ids = np.random.default_rng(graine).choice(registre.identifiants(), n, replace=False)
    bruts = [registre.dossier(int(i)) for i in ids]
    valides = [modele.schema.model_validate(d).model_dump() for d in bruts]
    return modele, bruts, valides


def verifier_equivalence(modele: ModeleScoring, valides: list[dict]) -> dict[str, Any]:
    """Ancienne et nouvelle préparation : mêmes tableaux, donc mêmes scores, à l'identique."""
    for d in valides:
        pd.testing.assert_frame_equal(
            modele.preparer([d]), preparer_colonne_par_colonne(modele, [d]), check_exact=True
        )
    avant = modele.pipeline.predict_proba(preparer_colonne_par_colonne(modele, valides))[:, 1]
    apres = modele.pipeline.predict_proba(modele.preparer(valides))[:, 1]
    return {
        "dossiers": len(valides),
        "tableaux_identiques": True,
        "ecart_max_score": float(np.abs(avant - apres).max()),
        "decisions_changees": int(((avant >= modele.seuil) != (apres >= modele.seuil)).sum()),
    }


def mesurer(clients: Path = FEATURES_TEST, n: int = 200) -> dict[str, Any]:
    modele, bruts, valides = charger(clients, max(n, max(LOTS)))
    bruts, un_par_un = bruts[:n], valides[:n]
    pre, lgbm = modele.pipeline.steps[0][1], modele.pipeline.steps[-1][1]
    tableaux = [modele.preparer([d]) for d in un_par_un]
    transformes = [pre.transform(t) for t in tableaux]

    etapes: dict[str, dict[str, float]] = {
        "validation": chronometrer(modele.schema.model_validate, bruts),
        "preparation_avant": chronometrer(
            lambda d: preparer_colonne_par_colonne(modele, [d]), un_par_un
        ),
        "preparation_apres": chronometrer(lambda d: modele.preparer([d]), un_par_un),
        "preprocesseur": chronometrer(pre.transform, tableaux),
    }
    n_jobs = lgbm.get_params()["n_jobs"]
    for threads in (n_jobs, 1):
        lgbm.set_params(n_jobs=threads)
        etapes[f"lightgbm_n_jobs_{threads}"] = chronometrer(lgbm.predict_proba, transformes)
    lgbm.set_params(n_jobs=n_jobs)
    etapes["total_avant"] = chronometrer(
        lambda d: modele.pipeline.predict_proba(preparer_colonne_par_colonne(modele, [d])),
        un_par_un,
    )
    etapes["total_apres"] = chronometrer(lambda d: modele.predire([d]), un_par_un)

    lots = {}
    for taille in LOTS:
        paquets = [valides[i : i + taille] for i in range(0, max(LOTS), taille)]
        paquets *= max(1, 10 // len(paquets))  # au moins 10 mesures, même pour le plus gros lot
        mesure = chronometrer(modele.predire, paquets, chauffe=1)
        lots[str(taille)] = {
            "appel_p50_ms": mesure["p50_ms"],
            "par_dossier_ms": round(mesure["p50_ms"] / taille, 4),
        }

    return {
        "machine": machine(),
        "dossiers": n,
        "equivalence": verifier_equivalence(modele, valides),
        "etapes": etapes,
        "lots": lots,
    }


def afficher(resultat: dict[str, Any]) -> None:
    m = resultat["machine"]
    print(f"{m['cpu']} ({m['coeurs']} cœurs), {resultat['dossiers']} dossiers, un par appel")
    e = resultat["equivalence"]
    print(
        f"équivalence avant / après sur {e['dossiers']} dossiers : tableaux identiques, "
        f"écart de score {e['ecart_max_score']}, {e['decisions_changees']} décision changée\n"
    )
    for nom, v in resultat["etapes"].items():
        print(f"  {nom:<22} p50 {v['p50_ms']:8.2f} ms   p95 {v['p95_ms']:8.2f} ms")
    print("\n  lot     appel p50   par dossier")
    for taille, v in resultat["lots"].items():
        print(f"  {taille:>5} {v['appel_p50_ms']:9.2f} ms {v['par_dossier_ms']:9.3f} ms")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clients", type=Path, default=FEATURES_TEST)
    p.add_argument("--appels", type=int, default=200, help="dossiers chronométrés un par un")
    p.add_argument("--json", help="fichier de sortie JSON, ou - pour la sortie standard")
    args = p.parse_args()

    resultat = mesurer(args.clients, args.appels)
    if args.json == "-":
        json.dump(resultat, sys.stdout, ensure_ascii=False, indent=2)
        return
    afficher(resultat)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(resultat, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
