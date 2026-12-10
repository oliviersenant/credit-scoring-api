"""Échantillon de référence pour l'analyse du data drift : des clients d'entraînement, tels que
l'API les aurait reçus et notés.

    uv run python -m scripts.build_reference
    uv run python -m scripts.build_reference --features <features.parquet> --taille 20000

## Pourquoi un échantillon, et pourquoi passer par le chemin de l'API

Le drift se mesure **par rapport à quelque chose** : ce que le modèle a vu à l'entraînement.
20 000 clients tirés au hasard (sur 307 511) suffisent à décrire chaque distribution, et gardent
les tests et le rapport Evidently rapides.

Chaque client passe par **le même chemin que les appels de production** : le contrat d'entrée
(Pydantic), puis `ModeleScoring.predire`. Ainsi :
- la référence et la production sont dans le même espace (446 variables brutes, sentinelle
  `DAYS_EMPLOYED = 365243` non convertie, comme les appelants l'envoient) ;
- les clients que l'API refuserait (valeur hors bornes) sont écartés et comptés, au lieu de
  fausser la comparaison ;
- le score de référence est calculé par le code servi, pas par celui de l'entraînement.

## Limite à garder en tête

Ces clients ont servi à entraîner le modèle : leurs scores sont un peu plus tranchés que ceux de
clients jamais vus. La distribution des scores de référence est donc légèrement optimiste ; pour
les variables d'entrée, la question ne se pose pas.

## Sortie (hors git : données Home Credit)

- `data/reference/reference.parquet` : `SK_ID_CURR`, `TARGET`, les 446 variables, `score`,
  `decision` ;
- `data/reference/reference.json` : provenance (fichier source et son empreinte, graine, taille,
  clients écartés, version du modèle) ;
- `data/reference/importances.csv` : part de chaque variable brute dans le gain total du modèle
  (les modalités encodées sont regroupées sous leur variable). Sert à ordonner l'analyse du
  drift : une dérive sur une variable que le modèle n'utilise presque pas compte moins.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from scoring.clients import IDENTIFIANT, RegistreClients
from scoring.config import RACINE
from scoring.model import ModeleScoring

FEATURES = RACINE.parent.parent / "5-Initiez-vous au MLOps Partie 1/data/processed/features.parquet"
SORTIE = RACINE / "data" / "reference"
LOT = 2000


def empreinte(chemin: Path) -> str:
    h = hashlib.sha256()
    with chemin.open("rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def importances(modele: ModeleScoring) -> pd.Series:
    """Part du gain LightGBM par variable brute, modalités encodées regroupées."""
    preparation = modele.pipeline.named_steps["preprocessing"]
    origine = {}
    for nom, transformeur, colonnes in preparation.transformers_:
        if nom == "remainder":
            continue
        for sortie in transformeur.get_feature_names_out(colonnes):
            # Une colonne encodée s'appelle <variable>_<modalité> : on garde la variable la plus
            # longue qui en est le préfixe (FLAG_DOC_1 ne doit pas capter FLAG_DOC_10_x).
            candidates = [c for c in colonnes if sortie == c or sortie.startswith(f"{c}_")]
            origine[sortie] = max(candidates, key=len)
    gain = modele.pipeline.named_steps["modele"].booster_.feature_importance("gain")
    noms = [origine[n] for n in preparation.get_feature_names_out()]
    parts = pd.Series(gain, index=noms).groupby(level=0).sum()
    return (parts / parts.sum()).sort_values(ascending=False).rename("part_du_gain")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--features", type=Path, default=FEATURES, help="features.parquet (mission 5)")
    p.add_argument("--taille", type=int, default=20_000)
    p.add_argument("--graine", type=int, default=42)
    p.add_argument("--sortie", type=Path, default=SORTIE)
    args = p.parse_args()

    modele = ModeleScoring.charger(RACINE / "artefacts")
    variables = [v["nom"] for v in modele.contrat["variables"]]

    donnees = pd.read_parquet(args.features, columns=[IDENTIFIANT, "TARGET", *variables])
    echantillon = donnees.sample(n=args.taille, random_state=args.graine)
    cibles = echantillon.set_index(IDENTIFIANT)["TARGET"]
    registre = RegistreClients(echantillon.drop(columns="TARGET"))

    # Même porte d'entrée que la production : le contrat, puis le modèle.
    acceptes, dossiers, ecartes = [], [], {}
    for sk_id in registre.identifiants():
        try:
            dossier = modele.schema.model_validate(registre.dossier(sk_id)).model_dump()
        except ValidationError as e:
            for err in e.errors():
                champ = str(err["loc"][-1])
                ecartes[champ] = ecartes.get(champ, 0) + 1
            continue
        acceptes.append(sk_id)
        dossiers.append(dossier)

    scores = np.concatenate(
        [
            [p.score for p in modele.predire(dossiers[i : i + LOT])]
            for i in range(0, len(dossiers), LOT)
        ]
    )

    reference = pd.DataFrame(dossiers, columns=variables)
    reference.insert(0, IDENTIFIANT, acceptes)
    reference.insert(1, "TARGET", cibles.loc[acceptes].to_numpy())
    reference["score"] = scores
    reference["decision"] = np.where(scores >= modele.seuil, "refuse", "accorde")

    args.sortie.mkdir(parents=True, exist_ok=True)
    reference.to_parquet(args.sortie / "reference.parquet", index=False)
    provenance = {
        "cree_le": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": args.features.name,
        "source_sha256": empreinte(args.features),
        "graine": args.graine,
        "tires": args.taille,
        "retenus": len(reference),
        "ecartes_par_le_contrat": len(echantillon) - len(reference),
        "champs_en_cause": dict(sorted(ecartes.items(), key=lambda kv: -kv[1])),
        "model_version": modele.version,
        "seuil": modele.seuil,
        "taux_de_defaut": round(float(reference["TARGET"].mean()), 4),
        "taux_de_refus": round(float((reference["decision"] == "refuse").mean()), 4),
    }
    (args.sortie / "reference.json").write_text(json.dumps(provenance, indent=2) + "\n")
    importances(modele).rename_axis("variable").to_csv(args.sortie / "importances.csv")
    print(json.dumps(provenance, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
