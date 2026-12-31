# credit-scoring-api

Mise en production du modèle de scoring crédit de « Prêt à Dépenser » : une API qui reçoit le
dossier d'un client et rend une probabilité de défaut et une décision. Le projet couvre aussi la
conteneurisation, le pipeline CI/CD, le stockage des données de production, le suivi du data
drift et l'optimisation du temps d'inférence.

**En service** : https://scoring.senant.dev (documentation interactive sur
[`/docs`](https://scoring.senant.dev/docs)).

## Le modèle servi

| | |
|---|---|
| Modèle | `credit-scoring` v3 (LightGBM), exporté du model registry MLflow |
| Entraînement | 307 511 clients, 447 variables (données Home Credit) |
| Coût métier | 0,4985 par client (un faux négatif coûte 10 faux positifs) |
| AUC | 0,7806 |
| Seuil de décision | **0,08** : au-dessus, le crédit est refusé |

Le modèle rend une **probabilité**, la décision naît du **seuil**. Les deux voyagent ensemble :
`artefacts/manifest.json` porte le seuil, la provenance du modèle (version, run d'origine),
son contrat d'entrée et l'empreinte SHA-256 du fichier.

### Points de vigilance sur le modèle

Les importances ci-dessous sont mesurées **par permutation sur le coût métier** : on brouille
une colonne sur 61 503 clients jamais vus à l'entraînement et on mesure la hausse du coût. Le
gain natif de LightGBM, qui récompense les variables souvent utilisées pour couper, donne un
classement différent (`EXT_SOURCE_*` à 36 %, `CODE_GENDER` 17ᵉ).

- **Variables protégées.** `CODE_GENDER` est la 4ᵉ variable la plus importante du modèle, l'âge
  la 7ᵉ et la situation familiale la 9ᵉ. Un usage réel demanderait un audit d'équité et,
  probablement, leur retrait.
- **Dépendance à des scores externes.** 41,8 % de l'importance du modèle repose sur les
  variables `EXT_SOURCE_*`, des scores fournis par des tiers. Une dérive de leur côté se
  répercute directement sur nos décisions : ce sont les premières variables surveillées.
- **Prétraitement hors du modèle.** `DAYS_EMPLOYED = 365243` signifie « sans emploi ». L'API
  le convertit en valeur manquante et calcule elle-même le drapeau associé, selon la règle
  écrite dans le manifest. Les appelants envoient les données brutes.

## Lancer et appeler l'API

En local, avec Docker (API et base PostgreSQL) :

```bash
cp .env.example .env                 # choisir API_KEY
docker compose up --build            # API sur http://localhost:8000, Swagger sur /docs
```

Sans Docker : `uv sync`, puis `uv run uvicorn --factory app.main:create_app` (sans base, chaque
appel n'est tracé que sur la sortie standard).

| Route | Rôle |
|---|---|
| `GET /health` | état du service, commit en service, mode de stockage |
| `GET /model` | version, seuil et provenance du modèle servi (manifest) |
| `POST /predict` | score et décision pour un dossier complet (446 variables brutes) |
| `GET /predict/{sk_id_curr}` | même chose pour un client connu (fichier monté en volume) |

Les routes `/predict` demandent une clé dans l'en-tête `X-API-Key`. Le dossier exemple du
contrat (médianes et modalités les plus fréquentes, aucune donnée réelle) sert de requête type :

```bash
python -c "import json; print(json.dumps(json.load(open('artefacts/contrat.json'))['exemple']))" > dossier.json
curl -s -X POST http://localhost:8000/predict \
     -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d @dossier.json
# {"request_id": "0cf39072…", "sk_id_curr": null, "score": 0.0704, "decision": "accorde",
#  "seuil": 0.08, "model_version": "credit-scoring-v3", "latency_ms": 43.3}
```

Erreurs : 401 (clé absente ou fausse), 404 (client inconnu), 413 (corps de plus de 64 Ko),
422 (champ manquant, hors bornes ou mal typé : la réponse nomme les champs en cause), 429 (plus
de 60 appels par minute et par adresse IP), 503 (fichier clients absent).

## Déploiement continu

`.github/workflows/ci.yml`, sur GitHub Actions :

| Événement | Étapes |
|---|---|
| Pull Request vers `main` | ruff, tests avec couverture (base PostgreSQL de test), construction de l'image |
| push sur `main` | les mêmes, puis image publiée sur GHCR (étiquette = SHA du commit), déploiement sur le VPS par SSH (`deploy/deploy.sh`, seule commande permise à la clé de la CI), smoke test externe sur `/health` |

Si la nouvelle version ne répond pas avec le bon commit, `deploy.sh` relance la précédente et le
pipeline passe au rouge : le service est rétabli en une dizaine de secondes. Configuration du
serveur (utilisateur dédié, Docker sans root, Caddy en HTTPS) : `deploy/`.

Pour vérifier quelle version répond, comparer le commit rendu par `/health` au dernier commit de
`main` :

```bash
curl -s https://scoring.senant.dev/health | jq -r .commit
git rev-parse origin/main
```

## Données de production

Chaque appel à `/predict*`, réussi ou non, est enregistré dans PostgreSQL (table `predictions`) :
entrées (succès seulement), score, décision, latences, code HTTP, versions du modèle et du code.
Une ligne JSON par appel part aussi sur la sortie standard. Les droits sont minimaux : l'API
peut seulement insérer, l'analyse peut seulement lire.

Architecture, schéma, volume, RGPD et requêtes utiles : [docs/stockage.md](docs/stockage.md).

```bash
cp .env.example .env            # choisir API_KEY
docker compose up --build       # API sur :8000, base sur 127.0.0.1:5433
psql postgresql://scoring_lecture:local@localhost:5433/scoring
```

## Monitoring

Un dashboard Streamlit suit la santé du service (codes de réponse, latence), les scores et les
décisions, et le data drift par rapport à l'entraînement, avec des alertes par fenêtre de 5
minutes. Le notebook `notebooks/01_drift.ipynb` porte l'étude complète du drift.

```bash
scripts/export_production.sh                                  # données de production → data/
uv run --project monitoring streamlit run monitoring/app.py   # http://localhost:8501
```

Comment lire chaque graphique, que veut dire chaque alerte et quoi faire :
[docs/monitoring.md](docs/monitoring.md).

## Simuler du trafic de production

```bash
uv run python -m scripts.build_reference         # référence : 20 000 clients d'entraînement
export SCORING_API_KEY=...                       # clé de l'environnement visé
uv run python -m scripts.simulate_traffic        # 3 000 appels vers la production, ~56 min
```

Le simulateur rejoue des clients jamais vus à l'entraînement et injecte trois incidents à des
moments connus : une dérive de `EXT_SOURCE_2/3`, un partenaire qui envoie un champ dans un
mauvais format, une rafale d'appels. Le détail est dans la docstring de
`scripts/simulate_traffic.py`. Les deux scripts écrivent dans `data/`, hors git, parce qu'ils
contiennent des données Home Credit.

## Performances

Une prédiction prend environ **15 ms** sur le VPS (2 vCPU), contre 91 ms avant optimisation, à
scores identiques. Un appelant placé sur le serveur attend 29 ms en médiane, écriture en base
comprise. Le goulot n'était pas le modèle (1 % du temps) : c'était la construction du tableau
d'entrée, colonne par colonne. Mesures, profilage, pistes écartées (dont ONNX Runtime) et passage
à l'échelle : [docs/optimisation.md](docs/optimisation.md) et `notebooks/02_optimisation.ipynb`.

```bash
uv run python -m scripts.bench_inference      # temps de chaque étape, un dossier par appel
```

## Structure

```
scoring/      logique métier (chargement du modèle, validation, prédiction), sans FastAPI
app/          API FastAPI
monitoring/   tableau de bord de suivi
scripts/      export du modèle, simulation de trafic, bancs d'essai
notebooks/    analyse du data drift, optimisation
artefacts/    modèle exporté + manifest
tests/        tests automatisés
deploy/       configuration de déploiement
docs/         documentation
```

## Tests

```bash
uv run pytest --cov        # tests et couverture de app/ et scoring/ (seuil : 90 %)
```

Les tests couvrent le contrat d'entrée (champs manquants, hors bornes, mal typés), les codes
d'erreur (401, 404, 413, 422, 429, 503), l'équivalence des scores avec l'entraînement, le journal
des appels et les droits de la base. Les tests PostgreSQL tournent en CI, qui fournit une base
de test (en local : `TEST_DATABASE_URL`). Ceux sur les données Home Credit ne tournent qu'en
local, les données n'étant pas redistribuables. Couverture en CI : 98,7 % (382 instructions, 5 non couvertes).

## Contribuer

`main` est la production : chaque push dessus déploie l'API. Tout changement passe par une
branche et une Pull Request. Conventions de branches, de commits et de versions :
[CONTRIBUTING.md](CONTRIBUTING.md).

## Données

Les données Home Credit ne sont pas versionnées : la licence de la compétition Kaggle n'en
autorise pas la redistribution. Les tests tournent sur des données synthétiques.

## Réexporter le modèle

Depuis l'environnement du projet d'entraînement, qui contient le registry MLflow :

```bash
uv run --project "../../5-Initiez-vous au MLOps Partie 1" python scripts/export_model.py
```
