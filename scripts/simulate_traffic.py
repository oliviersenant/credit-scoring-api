"""Simulateur de trafic de production : rejoue des clients de `features_test` contre l'API, avec
des incidents injectés à des moments connus.

    export SCORING_API_KEY=...                       # jamais en argument (historique du shell)
    uv run python -m scripts.simulate_traffic                       # production, ~56 min
    uv run python -m scripts.simulate_traffic --url http://localhost:8000 --appels 300 --debit 20

## Pourquoi `features_test`

Ce sont les clients de `application_test` : jamais vus à l'entraînement, et d'une distribution
déjà mesurée comme différente (AUC adversariale de 0,97 à la mission 5). Le drift que verra
l'analyse est donc **réel**, pas fabriqué. Les incidents ci-dessous s'y ajoutent, pour vérifier
que le monitoring les repère aussi.

## Scénario (en part du nombre d'appels, donc valable pour toute taille)

- `normal` (le reste) : `GET /predict/{id}` d'un client tiré au hasard. En fond : 2 %
  d'identifiants inconnus (404), 1 % de dossiers incomplets (422), 0,5 % de clés fausses (401).
  Signal attendu : le drift réel entre entraînement et test.
- `derive_ext_source` (de 50 à 60 %) : `POST /predict` avec `EXT_SOURCE_2` et `EXT_SOURCE_3`
  multipliés par 0,75, comme si un fournisseur recalibrait ses scores. Signal attendu : drift
  ciblé sur ces deux variables, scores et refus en hausse.
- `incident_integration` (de 80 à 83 %) : 70 % des dossiers envoient `CODE_GENDER` en toutes
  lettres (« Female »), comme si un partenaire avait changé son format. Signal attendu : pic de
  422 sur ce champ.
- `rafale` (à 90 %) : 90 appels sans pause, puis 60 s de silence. Signal attendu : pic de 429.

Au débit par défaut (0,9 appel/s), la limite de 60 appels par minute n'est jamais atteinte hors
rafale. Un 429 imprévu est respecté (attente de `Retry-After`) et l'appel est rejoué une fois.

## Vérité terrain

Chaque appel est consigné dans `data/simulation/simulation-<date>.jsonl` (hors git) : phase,
type, `request_id`, code, latence vue du client. Le notebook de drift s'en sert pour retrouver
ces appels en base et vérifier que chaque incident injecté est bien détecté.
"""

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from scoring.clients import RegistreClients
from scoring.config import RACINE
from scoring.model import ModeleScoring

FEATURES_TEST = (
    RACINE.parent.parent / "5-Initiez-vous au MLOps Partie 1/data/processed/features_test.parquet"
)
SORTIE = RACINE / "data" / "simulation"

DERIVE = (0.50, 0.60)
INCIDENT = (0.80, 0.83)
RAFALE_A = 0.90
TAILLE_RAFALE = 90
FACTEUR_EXT_SOURCE = 0.75
GENRE_EN_LETTRES = {"F": "Female", "M": "Male", "XNA": "Unknown"}


class Api:
    def __init__(self, url: str, cle: str, delai_s: float = 10.0):
        self.url = url.rstrip("/")
        self.cle = cle
        self.delai_s = delai_s

    def appeler(self, methode: str, chemin: str, corps: dict | None = None, cle: str | None = None):
        """Rend (code HTTP, request_id, Retry-After, latence vue du client en ms).

        Une coupure réseau (ou un redéploiement de l'API pendant la simulation) ne l'arrête pas :
        trois nouvelles tentatives espacées, puis l'appel est consigné avec le code 0.
        """
        for attente in (2, 5, 15, None):
            try:
                return self._appeler(methode, chemin, corps, cle)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attente is None:
                    print(f"  appel abandonné ({e})")
                    return 0, None, None, None
                time.sleep(attente)

    def _appeler(self, methode: str, chemin: str, corps: dict | None, cle: str | None):
        donnees = json.dumps(corps).encode() if corps is not None else None
        requete = urllib.request.Request(self.url + chemin, data=donnees, method=methode)
        requete.add_header("X-API-Key", self.cle if cle is None else cle)
        if donnees is not None:
            requete.add_header("Content-Type", "application/json")
        debut = time.perf_counter()
        try:
            with urllib.request.urlopen(requete, timeout=self.delai_s) as r:
                code, entetes = r.status, r.headers
                r.read()
        except urllib.error.HTTPError as e:
            code, entetes = e.code, e.headers
            e.read()
        latence = round((time.perf_counter() - debut) * 1000, 1)
        return code, entetes.get("X-Request-ID"), entetes.get("Retry-After"), latence


def phase_de(i: int, n: int) -> str:
    part = i / n
    if DERIVE[0] <= part < DERIVE[1]:
        return "derive_ext_source"
    if INCIDENT[0] <= part < INCIDENT[1]:
        return "incident_integration"
    return "normal"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="https://scoring.senant.dev")
    p.add_argument("--appels", type=int, default=3000)
    p.add_argument("--debit", type=float, default=0.9, help="appels par seconde (hors rafale)")
    p.add_argument("--clients", type=Path, default=FEATURES_TEST)
    p.add_argument("--graine", type=int, default=7)
    p.add_argument("--sans-rafale", action="store_true")
    args = p.parse_args()

    cle = os.environ.get("SCORING_API_KEY")
    if not cle:
        raise SystemExit("SCORING_API_KEY manquant (clé d'API de l'environnement visé)")

    modele = ModeleScoring.charger(RACINE / "artefacts")
    variables = [v["nom"] for v in modele.contrat["variables"]]
    obligatoires = [v["nom"] for v in modele.contrat["variables"] if v["obligatoire"]]
    registre = RegistreClients.charger(args.clients, variables)
    identifiants = registre.identifiants()
    alea = random.Random(args.graine)
    api = Api(args.url, cle)

    SORTIE.mkdir(parents=True, exist_ok=True)
    debut_sim = datetime.now(UTC)
    chemin = SORTIE / f"simulation-{debut_sim:%Y%m%dT%H%M%SZ}.jsonl"
    rafale_a = None if args.sans_rafale else int(RAFALE_A * args.appels)
    bilan: Counter = Counter()
    rejoues = 0

    def dossier_de(sk_id: int) -> dict:
        return {k: v for k, v in registre.dossier(sk_id).items() if v is not None}

    def un_appel(i: int, phase: str) -> dict:
        nonlocal rejoues
        sk_id = alea.choice(identifiants)
        tirage = alea.random()
        cle_envoyee = None
        if phase == "derive_ext_source":
            type_, methode, chemin_http = "post_derive", "POST", "/predict"
            corps = dossier_de(sk_id)
            for champ in ("EXT_SOURCE_2", "EXT_SOURCE_3"):
                if champ in corps:
                    corps[champ] = round(corps[champ] * FACTEUR_EXT_SOURCE, 6)
        elif phase == "incident_integration" and tirage < 0.7:
            type_, methode, chemin_http = "post_genre_en_lettres", "POST", "/predict"
            corps = dossier_de(sk_id)
            corps["CODE_GENDER"] = GENRE_EN_LETTRES.get(corps["CODE_GENDER"], "Unknown")
        elif phase == "normal" and tirage < 0.02:
            type_, methode, chemin_http, corps = "client_inconnu", "GET", None, None
            chemin_http = f"/predict/{alea.randint(900_000, 999_999)}"
        elif phase == "normal" and tirage < 0.03:
            type_, methode, chemin_http = "post_incomplet", "POST", "/predict"
            corps = dossier_de(sk_id)
            del corps[alea.choice(obligatoires)]
        elif phase == "normal" and tirage < 0.035:
            type_, methode, chemin_http, corps = "cle_fausse", "GET", f"/predict/{sk_id}", None
            cle_envoyee = "cle-fausse"
        else:
            type_, methode, chemin_http, corps = "get_client", "GET", f"/predict/{sk_id}", None

        code, request_id, attente, latence = api.appeler(methode, chemin_http, corps, cle_envoyee)
        if code == 429 and phase != "rafale":
            rejoues += 1
            time.sleep(int(attente or 60) + 1)
            code, request_id, attente, latence = api.appeler(
                methode, chemin_http, corps, cle_envoyee
            )
        return {
            "i": i,
            "horodatage": datetime.now(UTC).isoformat(),
            "phase": phase,
            "type": type_,
            "request_id": request_id,
            "code_http": code,
            "latence_client_ms": latence,
        }

    print(f"{args.appels} appels vers {args.url}, {args.debit}/s ; journal : {chemin}")
    intervalle = 1.0 / args.debit
    prochain = time.monotonic()
    try:
        with chemin.open("w") as journal:
            for i in range(args.appels):
                if i == rafale_a:
                    for j in range(TAILLE_RAFALE):
                        ligne = un_appel(i, "rafale") | {"i": f"{i}.{j}"}
                        bilan[("rafale", ligne["code_http"])] += 1
                        journal.write(json.dumps(ligne) + "\n")
                    journal.flush()
                    time.sleep(61)  # la fenêtre de la limite se vide
                    prochain = time.monotonic()

                time.sleep(max(0.0, prochain - time.monotonic()))
                prochain += intervalle
                ligne = un_appel(i, phase_de(i, args.appels))
                bilan[(ligne["phase"], ligne["code_http"])] += 1
                journal.write(json.dumps(ligne) + "\n")
                if i % 100 == 99:
                    journal.flush()
                    print(
                        f"  {i + 1}/{args.appels}  {dict(Counter(c for _, c in bilan.elements()))}"
                    )
    except KeyboardInterrupt:
        print("interrompu")

    print(f"\nDurée : {datetime.now(UTC) - debut_sim} ; 429 imprévus rejoués : {rejoues}")
    for (phase, code), nombre in sorted(bilan.items()):
        print(f"  {phase:22} {code}  {nombre}")


if __name__ == "__main__":
    main()
