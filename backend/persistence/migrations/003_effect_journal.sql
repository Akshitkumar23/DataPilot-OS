PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS effects (
    effect_id TEXT PRIMARY KEY,
    run_id TEXT,
    task_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    manifest_hash TEXT,
    effect_class TEXT NOT NULL CHECK(effect_class IN ('reversible','compensatable','non_reversible')),
    state TEXT NOT NULL,
    approval_id TEXT,
    compensation_id TEXT,
    error_code TEXT,
    error_detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS effect_items (
    effect_id TEXT NOT NULL REFERENCES effects(effect_id),
    ordinal INTEGER NOT NULL,
    operation TEXT NOT NULL,
    source_path TEXT,
    target_path TEXT,
    before_hash TEXT,
    after_hash TEXT,
    blob_hash TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY(effect_id, ordinal)
);

CREATE TABLE IF NOT EXISTS effect_transitions (
    transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
    effect_id TEXT NOT NULL REFERENCES effects(effect_id),
    from_state TEXT,
    to_state TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_effects_state ON effects(state);
CREATE INDEX IF NOT EXISTS idx_effects_run ON effects(run_id);
