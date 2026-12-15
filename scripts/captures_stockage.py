"""Captures de la base de production (livrable « screenshots de la solution de stockage »).

    uv run --project monitoring python scripts/captures_stockage.py [hôte SSH]

Chaque capture rejoue de vraies commandes `psql` sur la base du VPS, sous le rôle indiqué
(`scoring_lecture` pour lire, `scoring_api` pour montrer ce que l'API ne peut pas faire), et
rend la session telle qu'elle s'affiche dans un terminal. Aucune valeur de dossier client n'est
affichée : seulement la structure, les droits, des comptes et des agrégats.

Sortie : docs/captures/stockage_*.png
"""

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "docs" / "captures"
HOTE = sys.argv[1] if len(sys.argv) > 1 else "nova-vps"
POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
POLICE_GRAS = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# Docker sans root de l'utilisateur deploy ; psql dans le conteneur, SQL lu sur l'entrée standard.
DISTANT = (
    "U=$(id -u deploy); sudo -u deploy XDG_RUNTIME_DIR=/run/user/$U "
    "DOCKER_HOST=unix:///run/user/$U/docker.sock "
    "docker exec -i scoring-db-1 psql -X -U {role} -d scoring"
)

FENETRE = "horodatage >= '2026-12-10 14:35+00' AND horodatage < '2026-12-10 15:35+00'"
CINQ_MIN = "to_char(date_bin('5 minutes', horodatage, timestamptz '2026-01-01'), 'HH24:MI')"

CAPTURES = {
    "stockage_01_structure": (
        "Table predictions : colonnes, contraintes, index",
        [("scoring_lecture", r"\d predictions")],
    ),
    "stockage_02_droits": (
        "Rôles et droits : l'API insère, l'analyse lit",
        [
            (
                "scoring_lecture",
                "SELECT rolname AS role, rolsuper AS superutilisateur, rolcanlogin AS connexion\n"
                "FROM pg_roles WHERE rolname LIKE 'scoring%' ORDER BY 1;",
            ),
            ("scoring_lecture", r"\dp predictions"),
        ],
    ),
    "stockage_03_volume": (
        "Contenu : appels par code de réponse, volume stocké",
        [
            (
                "scoring_lecture",
                "SELECT code_http, count(*) AS appels,\n"
                "       count(entrees) AS avec_entrees, count(champs_invalides) AS avec_champs\n"
                "FROM predictions GROUP BY 1 ORDER BY 1;",
            ),
            (
                "scoring_lecture",
                "SELECT count(*) AS appels,\n"
                "       pg_size_pretty(pg_total_relation_size('predictions')) AS taille_totale,\n"
                "       round(avg(pg_column_size(entrees))) AS octets_par_dossier,\n"
                "       round(avg((SELECT count(*) FROM jsonb_object_keys(entrees)))) "
                "AS variables_par_dossier\n"
                "FROM predictions WHERE code_http = 200;",
            ),
        ],
    ),
    "stockage_04_service": (
        "Analyse opérationnelle : erreurs, latence et refus par fenêtre de 5 minutes",
        [
            (
                "scoring_lecture",
                f"SELECT {CINQ_MIN} AS fenetre, count(*) AS appels,\n"
                "  round(100.0 * avg((code_http = 422)::int), 1) AS pct_422,\n"
                "  round(100.0 * avg((code_http = 429)::int), 1) AS pct_429,\n"
                "  round((percentile_cont(0.95) WITHIN GROUP (ORDER BY latence_totale_ms)\n"
                "         FILTER (WHERE code_http = 200))::numeric) AS p95_ms,\n"
                "  round(100.0 * avg((decision = 'refuse')::int)\n"
                "        FILTER (WHERE code_http = 200), 1) AS pct_refus\n"
                f"FROM predictions WHERE {FENETRE} GROUP BY 1 ORDER BY 1;",
            ),
            (
                "scoring_lecture",
                "SELECT unnest(champs_invalides) AS champ_refuse, count(*)\n"
                "FROM predictions WHERE code_http = 422 GROUP BY 1 ORDER BY 2 DESC LIMIT 5;",
            ),
        ],
    ),
    "stockage_05_drift": (
        "Analyse du drift en SQL : moyenne des scores externes par fenêtre de 5 minutes",
        [
            (
                "scoring_lecture",
                f"SELECT {CINQ_MIN} AS fenetre, count(*) AS dossiers,\n"
                "  round(avg((entrees ->> 'EXT_SOURCE_2')::numeric), 3) AS ext_source_2,\n"
                "  round(avg((entrees ->> 'EXT_SOURCE_3')::numeric), 3) AS ext_source_3,\n"
                "  round(avg(score)::numeric, 3) AS score_moyen\n"
                f"FROM predictions WHERE code_http = 200 AND {FENETRE}\n"
                "GROUP BY 1 ORDER BY 1;",
            ),
        ],
    ),
    "stockage_06_securite": (
        "Moindre privilège et contraintes : ce que la base refuse",
        [
            ("scoring_api", "SELECT count(*) FROM predictions;"),
            ("scoring_lecture", "DELETE FROM predictions;"),
            (
                "scoring_api",
                "INSERT INTO predictions (request_id, horodatage, route, code_http, entrees,\n"
                "  model_version, commit_sha, latence_totale_ms)\n"
                "VALUES (gen_random_uuid(), now(), 'POST /predict', 401, "
                "'{\"AMT_CREDIT\": 1}',\n"
                "  'credit-scoring-v3', 'demo', 1.0);",
            ),
        ],
    ),
}


def executer(role: str, sql: str) -> str:
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", HOTE, DISTANT.format(role=role)],
        input=sql + "\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    return (r.stdout + r.stderr).rstrip()


def rendre(titre: str, blocs: list[tuple[str, str, str]], chemin: Path) -> None:
    police = ImageFont.truetype(POLICE, 15)
    gras = ImageFont.truetype(POLICE_GRAS, 15)
    lignes: list[tuple[str, str, ImageFont.FreeTypeFont]] = [
        (f"-- {titre}", "#6A9955", gras),
        ("", "", police),
    ]
    for role, sql, sortie in blocs:
        for k, ligne in enumerate(sql.splitlines()):
            invite = f"{role}@scoring=> " if k == 0 else " " * len(f"{role}@scoring-> ")
            lignes.append((invite + ligne, "#E6E6E6", gras))
        for ligne in sortie.splitlines():
            couleur = (
                "#F48771"
                if ligne.startswith(("ERROR", "ERREUR", "DETAIL", "DÉTAIL"))
                else "#C8C8C8"
            )
            lignes.append((ligne, couleur, police))
        lignes.append(("", "", police))

    hauteur_ligne, marge = 20, 24
    largeur = max(int(police.getlength(t)) for t, _, _ in lignes) + 2 * marge
    image = Image.new(
        "RGB", (max(largeur, 900), len(lignes) * hauteur_ligne + 2 * marge), "#1E1E1E"
    )
    dessin = ImageDraw.Draw(image)
    for i, (texte, couleur, fonte) in enumerate(lignes):
        if "@scoring=> " in texte:
            invite, reste = texte.split("=> ", 1)
            dessin.text(
                (marge, marge + i * hauteur_ligne), invite + "=> ", fill="#4EC9B0", font=fonte
            )
            decalage = fonte.getlength(invite + "=> ")
            dessin.text(
                (marge + decalage, marge + i * hauteur_ligne), reste, fill=couleur, font=fonte
            )
        else:
            dessin.text(
                (marge, marge + i * hauteur_ligne), texte, fill=couleur or "#C8C8C8", font=fonte
            )
    image.save(chemin)


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    for nom, (titre, commandes) in CAPTURES.items():
        blocs = [(role, sql, executer(role, sql)) for role, sql in commandes]
        rendre(titre, blocs, SORTIE / f"{nom}.png")
        (SORTIE / f"{nom}.txt").write_text(
            "\n\n".join(f"{role}@scoring=> {sql}\n{sortie}" for role, sql, sortie in blocs) + "\n"
        )
        print(f"{nom}.png")


if __name__ == "__main__":
    main()
