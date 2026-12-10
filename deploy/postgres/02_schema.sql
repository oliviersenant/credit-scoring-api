-- Table des appels de prédiction, écrite par l'API (scoring/journal.py).
--
-- Exécuté une seule fois, à la création de la base (dossier /docker-entrypoint-initdb.d du
-- conteneur PostgreSQL), après 01_roles.sh. Rejoué par les tests sur une base jetable.
-- Une évolution ultérieure du schéma se fait par une migration explicite, pas ici.

CREATE TABLE IF NOT EXISTS predictions (
    request_id            uuid PRIMARY KEY,
    horodatage            timestamptz      NOT NULL,
    route                 text             NOT NULL,
    code_http             smallint         NOT NULL,
    sk_id_curr            bigint,
    -- Dossier reçu (variables brutes, valeurs manquantes omises). Succès seulement.
    entrees               jsonb,
    score                 double precision CHECK (score BETWEEN 0 AND 1),
    decision              text             CHECK (decision IN ('accorde', 'refuse')),
    seuil                 double precision,
    model_version         text             NOT NULL,
    commit_sha            text             NOT NULL,
    latence_inference_ms  real,
    latence_totale_ms     real             NOT NULL,
    -- Champs refusés par la validation (422), sans leurs valeurs.
    champs_invalides      text[],

    -- Un appel refusé ne laisse pas les données d'un client en base.
    CONSTRAINT entrees_si_succes CHECK (entrees IS NULL OR code_http = 200),
    -- Un succès porte toujours son score et sa décision : l'analyse n'a pas de trous à gérer.
    CONSTRAINT succes_complet CHECK (
        code_http <> 200 OR (score IS NOT NULL AND decision IS NOT NULL AND entrees IS NOT NULL)
    )
);

-- Les lignes arrivent dans l'ordre du temps : un index BRIN (quelques Ko) suffit pour filtrer
-- une fenêtre de dates, là où un B-tree grossirait avec la table.
CREATE INDEX IF NOT EXISTS predictions_horodatage ON predictions USING brin (horodatage);

-- Moindre privilège :
-- - l'API ajoute des lignes, sans pouvoir relire ni effacer l'historique ;
-- - l'analyse (notebook, dashboard) lit, sans pouvoir rien modifier.
GRANT INSERT ON predictions TO scoring_api;
GRANT SELECT ON predictions TO scoring_lecture;
