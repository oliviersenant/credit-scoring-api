# Monitoring : lancer, lire, réagir

Le monitoring s'appuie sur la table `predictions` ([stockage](stockage.md)) et sur un
échantillon de référence tiré de l'entraînement. Il a deux supports :

| Support | Pour | Lancer |
|---|---|---|
| dashboard Streamlit (`monitoring/app.py`) | suivre le service au quotidien, déclencher un rapport de drift sur une période | `uv run --project monitoring streamlit run monitoring/app.py` |
| notebook (`notebooks/01_drift.ipynb`) | l'étude complète : drift par variable, par table d'origine, dérive jointe, détection des incidents | `uv run --project monitoring --with jupyterlab jupyter lab` |

L'analyse a son propre environnement (`monitoring/pyproject.toml`) : Evidently 0.7 ne
fonctionne pas avec pandas 3, que l'API utilise.

## Préparer les données

```bash
uv run python -m scripts.build_reference   # une fois par version du modèle : data/reference/
scripts/export_production.sh               # à chaque analyse : data/production/predictions.csv
```

En local, le dashboard peut aussi lire directement la base de `docker compose up`
(source « PostgreSQL »).

## Lire le dashboard

**Indicateurs du haut** : volume, part d'erreurs, latence p95, taux de refus et son écart à la
référence, nombre d'alertes sur la période choisie.

**Santé du service**

- *Appels par code* : le vert (200) doit dominer. Les 404 sont des clients inconnus (une erreur
  de l'appelant, pas du service). Une bande orange (422) signale des dossiers hors contrat, une
  bande rouge (429) un appelant trop pressé.
- *Latence* : p50 = l'appel typique, p95 = les 5 % les plus lents. L'écart entre la latence
  totale et celle du modèle seul mesure le coût de la validation et de la sérialisation.

**Scores et décisions**

- *Distribution des scores* : production contre référence. Un déplacement vers la droite veut
  dire des clients jugés plus risqués.
- *Taux de refus* : à comparer à la ligne de référence (31,5 % au seuil 0,08). La référence est
  faite de clients d'entraînement, que le modèle a vus : ses scores y sont un peu plus tranchés.

**Data drift**

- *Carte des écarts* : pour les variables numériques les plus importantes (de haut en bas),
  l'écart de la moyenne de chaque fenêtre à celle de la référence, en écarts-types. Une case
  rouge isolée est un incident ; une ligne rouge permanente, une population différente.
- *Rapport Evidently* : distribution complète de chaque variable suivie, sur la période. Une
  variable « en dérive » a une distance de Wasserstein normalisée (numérique) ou de
  Jensen-Shannon (catégorie) au-dessus de 0,1. Le tableau est trié par importance dans le
  modèle : une dérive en haut du tableau compte plus qu'en bas.

## Les alertes, et quoi faire

Règles appliquées à chaque fenêtre d'au moins 20 appels (seuils réglables dans la barre
latérale ; valeurs par défaut dans `analyse.Seuils`).

| Alerte | Seuil | Cause probable | Réaction |
|---|---|---|---|
| erreurs | > 10 % hors 404 et 429 | un appelant a changé son format (champ en cause dans le détail) | prévenir l'appelant ; l'API a raison de refuser, ne pas assouplir le contrat |
| surcharge | > 5 % de 429 | un appelant dépasse 60 appels/min | vérifier s'il s'agit d'un usage légitime (traitement par lot) ou d'un abus |
| latence | p95 > 300 ms | serveur chargé, régression du code | comparer avec la latence du modèle seul ; regarder la charge du serveur |
| décisions | taux de refus à plus de 10 points de la référence | population différente, ou variable en dérive | ouvrir le rapport de drift sur la même période |
| drift | moyenne d'une variable importante déplacée de plus de 0,25 σ | fournisseur de données recalibré, nouvelle clientèle | rapport Evidently ; si la variable est importante et que les décisions bougent, envisager un réentraînement |

Ces seuils sont un point de départ. Sur un historique réel, on les recalibre pour que le
trafic normal n'en déclenche presque pas.

## Ce que le monitoring ne voit pas

Sans la cible, on ne mesure que la dérive des données et des décisions, pas celle du concept (un
même profil qui ferait plus souvent défaut qu'avant). Le défaut d'un client n'est connu que des
mois après l'octroi. Il faudra alors rapprocher les prédictions journalisées des défauts
constatés pour suivre la qualité réelle du modèle (AUC, coût métier).
