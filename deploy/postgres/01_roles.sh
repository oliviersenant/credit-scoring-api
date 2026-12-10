#!/bin/sh
# Rôles de la base des prédictions, créés une seule fois à l'initialisation du conteneur
# PostgreSQL (avant 02_schema.sql). Les mots de passe viennent de l'environnement du conteneur
# (db.env sur le VPS), jamais de ce fichier.
#
#   scoring_api      l'API : insérer des appels, rien d'autre
#   scoring_lecture  l'analyse (notebook, dashboard) : lire, rien d'autre
#
# Le propriétaire de la base (POSTGRES_USER) ne sert qu'à l'administration.
set -eu

: "${API_DB_PASSWORD:?API_DB_PASSWORD manquant}"
: "${LECTURE_DB_PASSWORD:?LECTURE_DB_PASSWORD manquant}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v api_mdp="$API_DB_PASSWORD" -v lecture_mdp="$LECTURE_DB_PASSWORD" <<'SQL'
CREATE ROLE scoring_api LOGIN PASSWORD :'api_mdp';
CREATE ROLE scoring_lecture LOGIN PASSWORD :'lecture_mdp';
SQL
