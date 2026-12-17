# Optimisation de l'inférence

Ce rapport est le résumé de `notebooks/02_optimisation.ipynb`, qui contient les mesures, le
profilage et les graphiques. Toutes les mesures portent sur des clients réels de
`features_test`, **un dossier par appel**, comme en production. On donne la médiane (p50) et le
95ᵉ centile (p95).

## Résultat

| | Avant | Après |
|---|---|---|
| Inférence dans le conteneur du VPS (p50) | 91,4 ms | **14,6 ms** (÷6,3) |
| Inférence en production (p50 / p95) | 103,1 / 134,4 ms | **18,4 / 22,3 ms** |
| Temps vu par un appelant placé sur le VPS (p50 / p95) | non mesuré | **29,0 / 35,5 ms** |
| Scores et décisions | | identiques à l'entraînement (écart 0,0 sur 1 000 clients) |

## Où partait le temps

Dans le conteneur du VPS (2 vCPU AMD EPYC), avant optimisation :

| Étape | p50 | Part |
|---|---|---|
| validation du contrat (Pydantic, 446 champs) | 0,06 ms | 0 % |
| **préparation** du tableau d'entrée (JSON → 447 colonnes typées) | **75,7 ms** | **88 %** |
| préprocesseur scikit-learn (imputation, standardisation, encodage) | 9,2 ms | 11 % |
| modèle LightGBM (`predict_proba`) | 0,58 ms | 1 % |

L'hypothèse de départ (les threads de LightGBM, `n_jobs=-1`, coûteux pour un seul client) est
réfutée : avec un seul thread, le gain n'est que de 0,1 ms.

**Cause**, établie par cProfile : la préparation modifiait le DataFrame **colonne par colonne**.
Ça faisait environ 433 `astype` et 449 `__setitem__` / `__getitem__` par dossier. Chaque
opération pandas a un coût fixe (copie, vérification des types, réorganisation des blocs
internes). Ce coût est négligeable sur une colonne longue, mais il est payé en entier pour une
colonne d'une seule ligne, et 447 fois.

## Ce qui a été changé

| Commit | Changement | Effet |
|---|---|---|
| `01e97a2` (PR #10) | `ModeleScoring.preparer` convertit chaque colonne en numpy, puis construit le DataFrame en une fois | préparation 75,7 → 3,3 ms sur le VPS |
| `d88c739` (PR #11) | durée de l'insertion en base tracée (`ecriture_ms`) | angle mort du monitoring comblé |

**Équivalence.** Sur 1 000 clients réels, sur le PC comme sur le VPS, l'ancienne et la nouvelle
préparation donnent des tableaux identiques (`check_exact`) : l'écart de score est de 0,0 et
aucune décision ne change. `tests/test_equivalence_donnees.py` (500 clients comparés au chemin
d'entraînement de la mission 5) passe toujours.

**Écriture en base.** Elle prend 3,0 ms en p50 et 3,9 ms en p95. Elle reste dans le chemin de la
réponse : la passer en tâche de fond ferait gagner ces 3 ms, mais un appel auquel l'API a répondu
pourrait alors ne jamais être tracé (arrêt de l'API entre la réponse et l'écriture). Pour des
décisions de crédit, la trace passe avant.

## Pistes écartées

| Piste | Mesure | Décision |
|---|---|---|
| `n_jobs=1` pour LightGBM | −0,1 ms | sans intérêt |
| désactiver les vérifications de scikit-learn (`assume_finite`, `skip_parameter_validation`) | aucun gain | écartée |
| ONNX Runtime | conversion impossible telle quelle (`scripts/essai_onnx.py`) | écartée, voir ci-dessous |

**ONNX Runtime.** Le convertisseur (skl2onnx 1.21) bloque sur deux choix du pipeline
d'entraînement : l'imputation des catégories manquantes (`NaN`) et le regroupement des modalités
rares de l'encodeur (`min_frequency`). Le premier se contourne facilement. Le second demanderait
de réécrire l'encodage à la main dans le graphe ONNX, ce qui fait un second prétraitement à
maintenir, qui peut s'écarter de l'entraînement sans erreur visible. ONNX Runtime calcule en
float32 : les scores ne seraient plus identiques à ceux de l'entraînement. Le gain possible
(~9 ms sur 29) ne justifie ni l'un ni l'autre.

## Configuration retenue

VPS de 2 vCPU, sans GPU :
- pipeline scikit-learn et LightGBM tels qu'entraînés ;
- un processus uvicorn ;
- écriture en base synchrone et mesurée.

Un GPU n'apporterait rien : le calcul par dossier est trop petit, et le transfert vers la carte
coûterait plus que lui.

## Passage à l'échelle

Le coût d'un appel est presque entièrement **fixe**. Sur le VPS, un dossier seul coûte 14 ms. Un
lot de 1 000 dossiers coûte 0,10 ms par dossier. Un processus tient donc environ 70 appels par
seconde et par cœur, au-dessus de la limite actuelle de 60 appels par minute et par IP.

Si le trafic augmente, dans l'ordre :
1. **deux workers uvicorn**, un par vCPU : le débit double, et un client lent ne retarde plus
   les autres. Le 17/12, avec un réseau dégradé, `latence_totale_ms` est montée à 68 ms en p95
   contre 27 ms avec un appelant local. Il faudra alors partager la limite de débit, qui est
   aujourd'hui en mémoire ;
2. **une route par lots** pour les traitements de masse (environ 10 000 dossiers par seconde) ;
3. **plusieurs instances** derrière Caddy : l'API ne garde aucun état entre deux appels.

## Reproduire

```bash
uv run python -m scripts.bench_inference                     # PC
# VPS, dans le conteneur (scripts/ n'est pas dans l'image : le script passe par l'entrée standard)
docker exec -i -w /app scoring-api-1 python - --clients /data/features_test.parquet \
    --json - < scripts/bench_inference.py > data/bench/vps.json
uv run --with skl2onnx --with onnxmltools --with onnxruntime python -m scripts.essai_onnx
uv run --with jupyterlab --with matplotlib jupyter lab notebooks/02_optimisation.ipynb
```
