#!/usr/bin/env bash
# Déploie une image de credit-scoring-api sur le VPS, avec retour automatique.
#
# Seule commande que la clé SSH de la CI peut lancer. Dans ~deploy/.ssh/authorized_keys :
#
#   command="/home/deploy/scoring/deploy.sh",restrict ssh-ed25519 AAAA... ci-credit-scoring
#
# `command=` remplace toute commande demandée par celle-ci ; la commande envoyée par la CI
# n'arrive que comme texte (SSH_ORIGINAL_COMMAND), et le script n'y accepte qu'un SHA de commit.
# `restrict` coupe le reste (pas de terminal, pas de redirection de ports). Une clé volée ne
# permet donc que de redéployer une image déjà publiée sur GHCR par la CI.
#
# Déroulé :
#   1. lire l'étiquette en service (fichier `etiquette`) ;
#   2. tirer la nouvelle image et la lancer, attendre que son healthcheck passe ;
#   3. vérifier que /health répond avec le bon commit ;
#   4. succès : noter la nouvelle étiquette. Échec : relancer l'ancienne et sortir en erreur,
#      pour que le pipeline passe au rouge alors que le service, lui, est rétabli.
#
# À la main, sur le VPS (sous deploy) : ~/scoring/deploy.sh <sha>

set -euo pipefail

DOSSIER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export IMAGE="${IMAGE:-ghcr.io/oliviersenant/credit-scoring-api}"
SANTE="http://127.0.0.1:8010/health"
# Docker sans root de `deploy` (surchargeable pour un essai local).
export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock}"

journal() { echo "[deploy $(date -u +%FT%TZ)] $*"; }

ETIQUETTE="${SSH_ORIGINAL_COMMAND:-${1:-}}"
if [[ ! "$ETIQUETTE" =~ ^[0-9a-f]{40}$ ]]; then
    journal "refusé : attendu un SHA de commit complet (40 caractères hexadécimaux)"
    exit 2
fi

cd "$DOSSIER"

# Deux déploiements à la fois se marcheraient dessus : le second attend la fin du premier.
exec 9>"$DOSSIER/.deploy.lock"
flock -w 300 9

PRECEDENTE="$(cat etiquette 2>/dev/null || true)"

lancer() {
    IMAGE_TAG="$1" docker compose -p scoring -f docker-compose.yml up -d --wait --wait-timeout 90
}

repond_avec() {
    # Le conteneur sain doit aussi être le bon : même commit que l'image demandée.
    local corps
    corps="$(curl -fsS --max-time 5 "$SANTE")" || return 1
    [[ "$corps" == *"\"commit\":\"$1\""* ]]
}

journal "déploiement de ${ETIQUETTE:0:12} (en service : ${PRECEDENTE:0:12})"
docker pull --quiet "$IMAGE:$ETIQUETTE"

if lancer "$ETIQUETTE" && repond_avec "$ETIQUETTE"; then
    echo "$ETIQUETTE" > etiquette
    journal "en service : ${ETIQUETTE:0:12}"
    # Garder les images récentes pour un retour arrière rapide, effacer les plus vieilles.
    docker image prune --all --force --filter "until=168h" > /dev/null
    exit 0
fi

journal "ÉCHEC de ${ETIQUETTE:0:12} ; journaux du conteneur :"
IMAGE_TAG="$ETIQUETTE" docker compose -p scoring -f docker-compose.yml logs --tail 40 api || true

if [[ -n "$PRECEDENTE" ]]; then
    journal "retour à ${PRECEDENTE:0:12}"
    if lancer "$PRECEDENTE" && repond_avec "$PRECEDENTE"; then
        journal "retour arrière réussi : ${PRECEDENTE:0:12} en service"
    else
        journal "retour arrière ÉCHOUÉ : service coupé, intervention nécessaire"
    fi
else
    journal "aucune version précédente : service arrêté"
    IMAGE_TAG="$ETIQUETTE" docker compose -p scoring -f docker-compose.yml down || true
fi
exit 1
