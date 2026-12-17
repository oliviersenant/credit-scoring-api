#!/usr/bin/env bash
# Exporte la table `predictions` de production en CSV, pour l'analyse hors ligne (notebook de
# drift, dashboard). La base n'est joignable que depuis le réseau interne du serveur : l'export
# passe par SSH et lit la table avec le rôle `scoring_lecture` (lecture seule).
#
#   scripts/export_production.sh [hôte SSH]        # défaut : nova-vps (accès root)
#
# Sortie (hors git : données de clients) :
#   data/production/predictions-<date>.csv   l'export daté
#   data/production/predictions.csv          lien vers le dernier export
#   data/production/traces.jsonl             traces de l'API en service (dont `ecriture_ms`)
set -euo pipefail

HOTE="${1:-nova-vps}"
DOSSIER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/production"
FICHIER="predictions-$(date -u +%Y%m%dT%H%M%SZ).csv"
mkdir -p "$DOSSIER"

# Docker sans root de l'utilisateur deploy ; psql dans le conteneur, par le socket local.
ssh -o BatchMode=yes "$HOTE" 'U=$(id -u deploy)
sudo -u deploy XDG_RUNTIME_DIR=/run/user/$U DOCKER_HOST=unix:///run/user/$U/docker.sock \
  docker exec scoring-db-1 psql -U scoring_lecture -d scoring -v ON_ERROR_STOP=1 \
  -c "\copy (SELECT * FROM predictions ORDER BY horodatage) TO STDOUT WITH (FORMAT csv, HEADER)"' \
  > "$DOSSIER/$FICHIER.partiel"

mv "$DOSSIER/$FICHIER.partiel" "$DOSSIER/$FICHIER"
ln -sfn "$FICHIER" "$DOSSIER/predictions.csv"
echo "$(($(wc -l < "$DOSSIER/$FICHIER") - 1)) appels → data/production/$FICHIER"

# Traces de l'API (une ligne JSON par appel, sans les entrées) : elles seules portent la durée
# de l'écriture en base (`ecriture_ms`). `docker logs` ne garde que le conteneur en service,
# donc les appels depuis le dernier déploiement.
TRACES="traces-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
ssh -o BatchMode=yes "$HOTE" 'U=$(id -u deploy)
sudo -u deploy XDG_RUNTIME_DIR=/run/user/$U DOCKER_HOST=unix:///run/user/$U/docker.sock \
  docker logs scoring-api-1 2>/dev/null' | grep '^{"request_id"' > "$DOSSIER/$TRACES.partiel" || true
mv "$DOSSIER/$TRACES.partiel" "$DOSSIER/$TRACES"
ln -sfn "$TRACES" "$DOSSIER/traces.jsonl"
echo "$(wc -l < "$DOSSIER/$TRACES") traces → data/production/$TRACES"
