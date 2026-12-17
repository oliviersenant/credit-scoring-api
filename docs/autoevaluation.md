# Fiche d'auto-évaluation : Confirmez vos compétences en MLOps (partie 2)

Chaque indicateur de la fiche, avec l'endroit du dépôt qui y répond.

## Concevoir un système de suivi du cycle de vie du modèle d'apprentissage

### 1. Historique des versions

| | Indicateur | Où |
|---|---|---|
| ✅ | Commits réguliers | 27 commits et 13 Pull Requests, sur les cinq journées de travail du projet, un sujet par commit (Conventional Commits). Tags `v0.1.0` à `v1.0.0`, un par étape |
| ✅ | Lien public | https://github.com/oliviersenant/credit-scoring-api |
| ✅ | `.gitignore` utilisé | `.gitignore` : données Home Credit (licence), secrets, environnements, caches |
| ✅ | Système de branches | `CONTRIBUTING.md` : `main` = production, protégée (PR obligatoire, CI en check requis, pas de push forcé) ; branches `feat/`, `fix/`, `perf/`, `test/`, `docs/`, `ci/` ; merge commit ; retour arrière par `git revert` en PR |

### 2. Scripts de l'API

| | Indicateur | Où |
|---|---|---|
| ✅ | Erreurs gérées correctement | `app/main.py` : 401 (clé absente ou fausse), 404 (client inconnu), 413 (corps > 64 Ko, Caddy), 422 (champ manquant, hors bornes ou mal typé, avec les champs en cause), 429 (plus de 60 appels par minute et par IP), 503 (fichier clients absent). Une base en panne ne fait pas échouer la prédiction : la trace part sur la sortie standard |
| ✅ | Routes documentées | Swagger sur `/docs` (https://scoring.senant.dev/docs) : description, exemple de dossier, codes de réponse de chaque route ; README « Lancer et appeler l'API » |
| ✅ | Modèle et données gérés sans erreur | `scoring/model.py` : modèle chargé une fois au démarrage, empreinte SHA-256 vérifiée, contrat d'entrée lié au modèle, refus de démarrer en cas d'écart ; prétraitement (sentinelle `DAYS_EMPLOYED`) lu dans le manifest ; `predict_proba` et non `predict` ; scores identiques au chemin d'entraînement (`tests/test_equivalence_donnees.py`, 500 clients réels) |

### 3. Dockerfile

| | Indicateur | Où |
|---|---|---|
| ✅ | Fonctionnel | `Dockerfile` construit et testé à chaque PR (job « Image Docker »), déployé en production à chaque merge, healthcheck intégré ; lancement local : README « Lancer et appeler l'API » |
| ✅ | Seulement le code nécessaire | `.dockerignore` : n'entrent que `app/`, `scoring/`, `artefacts/` et le lock. Tests, notebooks, scripts, docs, données et secrets exclus. Deux étapes : uv et son cache restent dans la première |

### 4. Tests automatisés

| | Indicateur | Où |
|---|---|---|
| ✅ | Taux de couverture vérifié | `pytest --cov` en CI : **98,7 %** de `app/` et `scoring/`, échec sous 90 % (`pyproject.toml`) |
| ✅ | Pertinence des tests justifiable | 101 tests : contrat d'entrée (`test_api.py`), modèle et prétraitement (`test_model.py`), équivalence avec l'entraînement (`test_equivalence_donnees.py`), limite de débit (`test_limite.py`), journal (`test_journal.py`), droits et contraintes de la base (`test_stockage_postgres.py`). Chaque test protège d'une erreur silencieuse rencontrée ou plausible (score faux sans erreur, `predict` au lieu de `predict_proba`, données d'un client refusé en base) |
| ✅ | Tests inclus dans le pipeline | `.github/workflows/ci.yml`, job « Lint & tests » (ruff, pytest avec PostgreSQL de test), check obligatoire de `main` |

### 5. Pipeline CI/CD

| | Indicateur | Où |
|---|---|---|
| ✅ | Tests automatisés inclus | job « Lint & tests », dont dépendent l'image et le déploiement |
| ✅ | Déclenchement au push sur `main` | `on: push: branches: [main]` (et sur chaque PR, sans déploiement). Sur `main` : tests → image publiée sur GHCR → déploiement sur le VPS (`deploy/deploy.sh`) → smoke test externe. Retour automatique à la version précédente si la nouvelle ne répond pas avec le bon commit |

### 6. Analyse du data drift

| | Indicateur | Où |
|---|---|---|
| ✅ | Visualisation des différences présente | `notebooks/01_drift.ipynb` : distributions comparées, drift par variable et par table d'origine, carte des écarts par fenêtre de 5 min, AUC adversariale ; dashboard Streamlit (`monitoring/app.py`) |
| ✅ | Différences interprétables | notebook, blocs « Observations » ; `docs/monitoring.md` : lecture de chaque graphique, alertes et actions, limites (le drift du concept n'est pas visible sans la cible) |

### 7. Captures de la solution de stockage

| | Indicateur | Où |
|---|---|---|
| ✅ | Adéquation aux exigences du monitoring justifiée | `docs/stockage.md` : chaque colonne de `predictions` et l'analyse qu'elle permet (drift, distribution des scores, taux de refus, latence, erreurs) ; `docs/captures/` : six captures rejouées sur la base de production |
| ✅ | Stratégie définie et documentée | `docs/stockage.md` : architecture, schéma et contraintes, moindre privilège (l'API insère, l'analyse lit), volume et rétention, RGPD ; écriture synchrone, mesurée (3 ms), choisie pour ne perdre la trace d'aucune décision |

## Au-delà de la fiche : l'optimisation (étape 4)

| | Attendu de l'énoncé | Où |
|---|---|---|
| ✅ | Goulots identifiés à partir des données de monitoring et d'outils de profilage | `notebooks/02_optimisation.ipynb` §1-2 : découpage par étape, cProfile ; la préparation des données faisait 88 % du temps, LightGBM 1 % |
| ✅ | Stratégies testées | code (préparation construite en une fois), threads LightGBM, vérifications scikit-learn, ONNX Runtime (`scripts/essai_onnx.py`) |
| ✅ | Version optimisée déployée par la CI/CD | PR #10, commit `01e97a2` |
| ✅ | Gain démontré, sans régression | inférence en production 103 → 18 ms (p50) ; scores identiques sur 2 000 clients réels (`scripts/bench_inference.py`) |
| ✅ | Configuration finale justifiée | `docs/optimisation.md` : 2 vCPU sans GPU, scikit-learn + LightGBM tels qu'entraînés, ONNX écarté ; passage à l'échelle par workers, lots puis instances |
