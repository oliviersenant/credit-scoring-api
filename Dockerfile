# Image de l'API de scoring : FastAPI + modèle LightGBM exporté (artefacts/).
#
#   docker compose up --build        # http://localhost:8000/docs
#
# L'image contient le code et le modèle, rien d'autre :
# - ni clé d'API : elle arrive au lancement (`env_file`), une valeur passée au build resterait
#   lisible dans les couches (`docker history`) ;
# - ni données Home Credit : le fichier clients de GET /predict/{id} est monté en volume, en
#   lecture seule. Sans lui, l'API démarre et cette route répond 503.

# Deux étapes : la première installe les dépendances avec uv, la seconde ne garde que
# l'environnement installé. uv et son cache de téléchargement (~500 Mo) restent dans la
# première et n'arrivent pas sur le serveur.

# Python 3.13 : la version du lock et de l'entraînement (un modèle sérialisé n'est garanti que
# dans l'environnement qui l'a écrit).
FROM python:3.13-slim AS dependances

COPY --from=ghcr.io/astral-sh/uv:0.11.20 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1
WORKDIR /app

# Dépendances d'exécution seules (sans pytest ni ruff), versions exactes du lock. Couche gardée
# en cache tant que le lock ne change pas : un commit de code ne la refait pas.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project


FROM python:3.13-slim

# LightGBM s'appuie sur OpenMP (libgomp), absent de l'image slim.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN useradd --create-home --uid 1000 app

# Environnement, puis code et artefacts (voir .dockerignore). Tout appartient à root et reste en
# lecture seule pour l'utilisateur `app`, sans privilèges : une faille dans l'API ne pourrait ni
# prendre root dans le conteneur ni réécrire le modèle.
COPY --from=dependances /app/.venv /app/.venv
COPY . .
USER app

# Traçabilité : le commit de l'image, en plus de la version du modèle (manifest).
ARG GIT_SHA=inconnu
ENV GIT_SHA=$GIT_SHA
LABEL org.opencontainers.image.source="https://github.com/oliviersenant/credit-scoring-api" \
      org.opencontainers.image.revision=$GIT_SHA

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "--factory", "app.main:create_app", "--host", "0.0.0.0", "--port", "8000"]
