"""API de scoring crédit de « Prêt à Dépenser ».

Lancement : `uvicorn --factory app.main:create_app` (variable `API_KEY` obligatoire).

`create_app` charge le modèle **avant** de déclarer les routes, pour deux raisons :
- le schéma d'entrée est généré depuis le contrat du modèle, et FastAPI en a besoin pour
  déclarer `POST /predict` et documenter les 446 champs dans Swagger ;
- un modèle absent ou altéré fait échouer le démarrage, donc le déploiement, au lieu de
  répondre 500 aux clients.

Les tests injectent leurs propres réglages ; le modèle reste le vrai (3 Mo, chargé en ~30 ms).

Chaque appel à `/predict*`, réussi ou non, est journalisé par le middleware `journaliser`
(voir `scoring/journal.py`) : sur la sortie standard, et dans PostgreSQL si `DATABASE_URL` est
fourni.
"""

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, HTTPException, Path, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.limite import LimiteDebit
from app.schemas import HealthResponse, ModelInfo, PredictionResponse
from app.security import verifier_cle_api
from scoring.clients import RegistreClients
from scoring.config import Reglages
from scoring.journal import Appel, Journal, JournalPostgres, configurer_trace, tracer
from scoring.model import ModeleScoring

journal_uvicorn = logging.getLogger("uvicorn.error")

DESCRIPTION = """
Rend la **probabilité de défaut** d'un demandeur de crédit et la **décision** qui en découle.

- Modèle : LightGBM entraîné sur 307 511 dossiers Home Credit, 446 variables brutes.
- Décision : **refus si la probabilité atteint le seuil métier** (0,08), choisi pour minimiser
  le coût d'erreur (un défaut non détecté coûte autant que dix refus injustifiés).
- `POST /predict` reçoit un dossier complet. Les champs facultatifs peuvent être omis ou `null` :
  le modèle les impute. Les champs obligatoires, les modalités et les bornes sont décrits dans
  le schéma `DossierClient`.
- `GET /predict/{sk_id_curr}` score un client connu, à partir de son identifiant.

Les routes de prédiction demandent une clé d'API (bouton **Authorize**) et sont limitées à
60 appels par minute et par adresse IP (429 au-delà).
"""


def create_app(
    reglages: Reglages | None = None,
    modele: ModeleScoring | None = None,
    clients: RegistreClients | None = None,
    journal: Journal | None = None,
) -> FastAPI:
    reglages = reglages or Reglages()
    modele = modele or ModeleScoring.charger(reglages.artefacts_dir)
    variables = [v["nom"] for v in modele.contrat["variables"]]
    configurer_trace()
    if journal is None and reglages.database_url is not None:
        journal = JournalPostgres(reglages.database_url.get_secret_value())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.clients = clients
        chemin = reglages.clients_path
        if clients is None and chemin is not None:
            if chemin.is_file():
                app.state.clients = RegistreClients.charger(chemin, variables)
            else:
                # Le fichier clients sert à la démo : son absence ne doit pas couper le scoring.
                # Elle se voit dans /health (clients_connus = null) et GET /predict/{id} → 503.
                journal_uvicorn.warning("fichier clients introuvable : %s", chemin)
        if journal is not None:
            journal.ouvrir()
        try:
            yield
        finally:
            if journal is not None:
                journal.fermer()

    app = FastAPI(
        title="Scoring crédit · Prêt à Dépenser",
        version="0.3.0",
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    app.state.reglages = reglages
    limite = LimiteDebit(reglages.limite_par_minute)
    app.state.modele = modele

    @app.exception_handler(RequestValidationError)
    async def erreur_de_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        """422 sans les valeurs reçues : on ne renvoie pas les données du client dans l'erreur,
        et une valeur NaN ou infinie ne casse plus la réponse (le JSON ne sait pas l'écrire)."""
        erreurs = [
            {k: v for k, v in e.items() if k not in ("input", "ctx", "url")} for e in exc.errors()
        ]
        request.state.trace["champs_invalides"] = champs_en_cause(erreurs)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": jsonable_encoder(erreurs)},
        )

    def enregistrer(appel: Appel) -> None:
        ecriture_ms = None
        if journal is not None:
            debut = time.perf_counter()
            try:
                journal.enregistrer(appel)
                ecriture_ms = round((time.perf_counter() - debut) * 1000, 3)
            except Exception:
                # La prédiction est juste : une base en panne ne doit pas la faire échouer. La
                # ligne JSON ci-dessous reste la trace de l'appel.
                journal_uvicorn.exception("appel %s non enregistré en base", appel.request_id)
        tracer(appel, ecriture_ms)

    @app.middleware("http")
    async def journaliser(request: Request, call_next):
        """Identifiant de requête pour tous ; journal pour chaque appel de prédiction.

        Les routes et les gestionnaires d'erreurs remplissent `request.state.trace` (entrées,
        score, champs invalides) ; ce middleware y ajoute ce que lui seul connaît (code HTTP,
        latence totale) et écrit le tout. Les refus en amont de la route (401, 429, 422 sur le
        corps) sont ainsi journalisés eux aussi.
        """
        request.state.request_id = uuid.uuid4().hex
        request.state.trace = {}
        horodatage = datetime.now(UTC)
        debut = time.perf_counter()
        code = 500  # si la route lève une exception imprévue
        try:
            reponse = await call_next(request)
            code = reponse.status_code
            reponse.headers["X-Request-ID"] = request.state.request_id
            return reponse
        finally:
            if request.url.path.startswith("/predict"):
                route = request.scope.get("route")
                appel = Appel(
                    request_id=request.state.request_id,
                    horodatage=horodatage,
                    route=f"{request.method} {route.path if route else request.url.path}",
                    code_http=code,
                    model_version=modele.version,
                    commit_sha=reglages.git_sha,
                    latence_totale_ms=round((time.perf_counter() - debut) * 1000, 3),
                    sk_id_curr=identifiant_demande(request),
                    **request.state.trace,
                )
                await run_in_threadpool(enregistrer, appel)

    def repondre(request: Request, dossier: dict, sk_id_curr: int | None) -> PredictionResponse:
        debut = time.perf_counter()
        prediction = modele.predire([dossier])[0]
        reponse = PredictionResponse(
            request_id=request.state.request_id,
            sk_id_curr=sk_id_curr,
            score=prediction.score,
            decision="refuse" if prediction.refuse else "accorde",
            seuil=modele.seuil,
            model_version=modele.version,
            latency_ms=round((time.perf_counter() - debut) * 1000, 3),
        )
        request.state.trace.update(
            # Valeurs manquantes omises : une clé absente dit la même chose, en moins de place.
            entrees={k: v for k, v in dossier.items() if v is not None},
            score=reponse.score,
            decision=reponse.decision,
            seuil=reponse.seuil,
            latence_inference_ms=reponse.latency_ms,
        )
        return reponse

    DossierClient = modele.schema

    @app.get("/health", response_model=HealthResponse, tags=["supervision"])
    def health(request: Request) -> HealthResponse:
        """L'API répond et le modèle est chargé. Public, pour le smoke test et la supervision."""
        registre = request.app.state.clients
        return HealthResponse(
            status="ok",
            model_version=modele.version,
            commit=reglages.git_sha,
            clients_connus=len(registre) if registre is not None else None,
            stockage="postgres" if journal is not None else "sortie standard",
        )

    @app.get("/model", response_model=ModelInfo, tags=["supervision"])
    def model_info() -> ModelInfo:
        """Fiche du modèle servi : provenance, seuil, métriques, contrat d'entrée."""
        m = modele.manifest
        return ModelInfo(
            nom=m["nom"],
            version=m["version"],
            run_id=m["run_id"],
            seuil_decision=m["seuil_decision"],
            metriques=m["metriques"],
            entrainement=m["entrainement"],
            exporte_le=m["exporte_le"],
            sha256=m["fichier"]["sha256"],
            pretraitement=m["pretraitement"],
            variables=len(variables),
            obligatoires=[v["nom"] for v in modele.contrat["variables"] if v["obligatoire"]],
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["prédiction"],
        # La limite passe avant la clé : les essais de clés au hasard sont limités aussi.
        dependencies=[Depends(limite), Depends(verifier_cle_api)],
        responses={
            401: {"description": "Clé d'API absente ou invalide"},
            429: {"description": "Trop d'appels depuis cette adresse (voir Retry-After)"},
        },
    )
    def predict(dossier: DossierClient, request: Request) -> PredictionResponse:  # type: ignore[valid-type]
        """Score un dossier complet. Tout écart au contrat (champ obligatoire manquant, champ
        inconnu, type incorrect, modalité inconnue, valeur hors bornes) est refusé en 422,
        avant d'atteindre le modèle."""
        return repondre(request, dossier.model_dump(), None)

    @app.get(
        "/predict/{sk_id_curr}",
        response_model=PredictionResponse,
        tags=["prédiction"],
        dependencies=[Depends(limite), Depends(verifier_cle_api)],
        responses={
            401: {"description": "Clé d'API absente ou invalide"},
            429: {"description": "Trop d'appels depuis cette adresse (voir Retry-After)"},
            404: {"description": "Client inconnu"},
            422: {"description": "Le dossier enregistré viole le contrat d'entrée"},
            503: {"description": "Fichier clients non monté sur ce déploiement"},
        },
    )
    def predict_client(
        request: Request,
        sk_id_curr: int = Path(gt=0, description="Identifiant du client (SK_ID_CURR)"),
    ) -> PredictionResponse:
        """Score un client connu. Son dossier passe par la même validation que `POST /predict`."""
        registre: RegistreClients | None = request.app.state.clients
        if registre is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Fichier clients absent.")
        brut = registre.dossier(sk_id_curr)
        if brut is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Client {sk_id_curr} inconnu.")
        try:
            dossier = DossierClient.model_validate(brut)
        except ValidationError as e:
            erreurs = e.errors(include_url=False, include_context=False, include_input=False)
            request.state.trace["champs_invalides"] = champs_en_cause(erreurs)
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, erreurs) from e
        return repondre(request, dossier.model_dump(), sk_id_curr)

    return app


def champs_en_cause(erreurs: list[dict]) -> list[str]:
    """Noms des champs refusés par la validation, sans leurs valeurs."""
    return sorted({str(e["loc"][-1]) for e in erreurs if e.get("loc")})


def identifiant_demande(request: Request) -> int | None:
    """`sk_id_curr` du chemin, même si l'appel a été refusé avant d'atteindre la route."""
    brut = request.scope.get("path_params", {}).get("sk_id_curr")
    # Au-delà de 18 chiffres, l'identifiant ne tient pas dans un bigint : ce n'en est pas un.
    if isinstance(brut, str) and brut.isdigit() and len(brut) <= 18:
        return int(brut)
    return None
