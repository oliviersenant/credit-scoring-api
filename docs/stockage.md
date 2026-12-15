# Stockage des données de production

Chaque appel aux routes de prédiction laisse une trace, qu'il réussisse ou non. Ces traces
servent à deux choses :

- **surveiller le service** : taux d'erreur, latence, volume d'appels ;
- **surveiller le modèle** : distribution des scores, taux de refus, et dérive des variables
  d'entrée par rapport à l'entraînement (data drift).

## Architecture

```
client ──HTTPS──▶ Caddy ──▶ API (conteneur)
                              │
                              ├─▶ sortie standard : une ligne JSON par appel, sans les entrées
                              │                     (docker logs, rotation 3 × 10 Mo)
                              │
                              └─▶ PostgreSQL (conteneur, réseau interne)
                                    table predictions ◀── notebook de drift, dashboard
                                                          (rôle en lecture seule)
```

| Choix | Raison |
|---|---|
| PostgreSQL plutôt que des fichiers de logs | requêtes SQL directes (taux d'erreur par heure, percentiles de latence), chargement dans pandas pour Evidently, contraintes d'intégrité |
| PostgreSQL plutôt qu'Elasticsearch | une table, quelques milliers d'appels par jour : une base relationnelle suffit, et tient en quelques dizaines de Mo de mémoire là où Elasticsearch réserve au moins 1 Go à sa JVM |
| Entrées en `jsonb` | les 446 variables suivent le contrat du modèle ; une colonne par variable obligerait à migrer la table à chaque nouveau modèle |
| Conteneur sur le même serveur que l'API | pas de service payant ; volume Docker persistant, indépendant des redéploiements de l'API |
| Écriture pendant la requête | simple et mesurable ; son coût est profilé à l'étape d'optimisation. Une base en panne ne fait pas échouer la prédiction |

## La table `predictions`

Définie dans [`deploy/postgres/02_schema.sql`](../deploy/postgres/02_schema.sql).

| Colonne | Contenu |
|---|---|
| `request_id` | identifiant de la requête (aussi dans l'en-tête `X-Request-ID` et la réponse) |
| `horodatage` | arrivée de la requête (UTC) |
| `route`, `code_http` | `POST /predict` ou `GET /predict/{sk_id_curr}` ; 200, 401, 404, 422, 429… |
| `sk_id_curr` | identifiant du client, pour la route qui le porte |
| `entrees` | dossier reçu, variables brutes, valeurs manquantes omises (succès seulement) |
| `score`, `decision`, `seuil` | probabilité de défaut, `accorde` / `refuse`, seuil appliqué |
| `model_version`, `commit_sha` | modèle et code qui ont répondu |
| `latence_inference_ms` | préparation des données + `predict_proba` |
| `latence_totale_ms` | de l'arrivée de la requête à la réponse (validation, modèle, sérialisation), hors écriture en base |
| `champs_invalides` | pour un 422 : les champs refusés, **sans leurs valeurs** |

L'appelant attend aussi l'écriture de cette ligne, que `latence_totale_ms` ne compte pas : une
ligne ne peut pas contenir la durée de sa propre insertion. Cette durée figure dans la trace
JSON de la sortie standard (`ecriture_ms`, `docker logs scoring-api-1`). Sur le VPS, après
optimisation : ~20 ms enregistrées, ~26 ms vues par le client (mesure du 15/12/2026).

La base refuse elle-même ce que l'API ne doit jamais écrire :

- `entrees_si_succes` : un appel refusé (clé fausse, dossier hors contrat) n'enregistre pas les
  données du client ;
- `succes_complet` : un succès porte toujours ses entrées, son score et sa décision ;
- le score est compris entre 0 et 1.

## Sécurité

| Mesure | Effet |
|---|---|
| rôle `scoring_api` : `INSERT` seul | une API compromise ne peut ni relire ni effacer l'historique des clients |
| rôle `scoring_lecture` : `SELECT` seul | l'analyse ne peut rien modifier |
| propriétaire `scoring` : administration seule | son mot de passe n'est pas transmis au conteneur de l'API |
| réseau Docker interne | aucun port publié, aucune sortie vers Internet |
| conteneur non root, en lecture seule, sans privilège noyau | comme l'API |

## Volume

Mesuré : **~6,3 Ko par appel réussi** pour les entrées (PostgreSQL compresse le `jsonb`),
quelques centaines d'octets pour un appel refusé.

| Trafic | Par jour | Par an |
|---|---|---|
| démonstration (quelques milliers d'appels) | — | ~20 Mo au total |
| 10 000 demandes par jour | ~65 Mo | ~24 Go |

À grande échelle, les entrées complètes deviennent le poste principal. D'où la rétention
ci-dessous.

## RGPD : ce que demanderait un usage réel

Les données servies ici sont publiques et anonymisées (compétition Home Credit). Pour de vrais
demandeurs de crédit, la table contiendrait des données personnelles et financières :

- **Minimisation** : stocker les entrées est nécessaire pour mesurer le drift, mais pas
  indéfiniment. Proposition : entrées complètes conservées **6 mois**, puis supprimées (seules
  restent des distributions agrégées) ; métadonnées (score, latence, code) conservées 2 ans.
  Purge par une tâche planifiée :
  `DELETE FROM predictions WHERE horodatage < now() - interval '6 months'`, avec un rôle dédié.
- **Pseudonymisation** : l'identifiant client stocké ne doit pas permettre, seul, de remonter à
  la personne. Le lien avec l'identité reste dans le système de gestion des crédits.
- **Décision automatisée (article 22)** : un refus de crédit fondé uniquement sur un traitement
  automatisé ouvre au demandeur un droit à une intervention humaine et à une explication. Le
  journal (entrées, score, seuil, version du modèle) est ce qui permet d'expliquer une décision
  après coup.
- **Variables protégées** : le sexe, l'âge et la situation familiale figurent dans les entrées
  stockées. Elles permettent aussi d'auditer l'équité des décisions dans le temps.

## Consulter la base

Les captures de la base de production sont dans [`captures/`](captures/). Chacune rejoue de
vraies requêtes `psql` sur le VPS, et `scripts/captures_stockage.py` les régénère :

| Capture | Ce qu'elle montre |
|---|---|
| `stockage_01_structure` | colonnes, contraintes et index de `predictions` |
| `stockage_02_droits` | rôles et droits : l'API insère, l'analyse lit |
| `stockage_03_volume` | appels par code de réponse, volume stocké par dossier |
| `stockage_04_service` | erreurs, latence p95 et refus par fenêtre de 5 minutes, champs refusés |
| `stockage_05_drift` | moyenne des `EXT_SOURCE_*` et du score par fenêtre (incident de drift à 15:05) |
| `stockage_06_securite` | ce que chaque rôle ne peut pas faire, contrainte `entrees_si_succes` |

Sur le VPS, en console :

```bash
docker compose -p scoring exec db psql -U scoring_lecture scoring
```

En local, `docker compose up` publie la base sur `127.0.0.1:5433` :

```bash
psql postgresql://scoring_lecture:local@localhost:5433/scoring
```

Requêtes utiles :

```sql
-- Volume et taux d'erreur par heure
SELECT date_trunc('hour', horodatage) AS heure, count(*) AS appels,
       round(100.0 * avg((code_http <> 200)::int), 1) AS pct_erreurs
FROM predictions GROUP BY 1 ORDER BY 1;

-- Latence p50 / p95 et taux de refus des succès
SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY latence_totale_ms) AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY latence_totale_ms) AS p95_ms,
       round(100.0 * avg((decision = 'refuse')::int), 1) AS pct_refus
FROM predictions WHERE code_http = 200;

-- Champs le plus souvent refusés
SELECT unnest(champs_invalides) AS champ, count(*) FROM predictions
WHERE code_http = 422 GROUP BY 1 ORDER BY 2 DESC;

-- Une variable d'entrée, pour l'analyse
SELECT (entrees ->> 'EXT_SOURCE_3')::float AS ext_source_3 FROM predictions
WHERE code_http = 200;
```
