CREATE TABLE investigation_state_versions (
    id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    revision INTEGER NOT NULL CHECK (revision > 0),
    schema_version TEXT NOT NULL,
    state_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    UNIQUE (investigation_id, revision)
);

CREATE TABLE investigation_transitions (
    id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    from_revision INTEGER NOT NULL CHECK (from_revision > 0),
    to_revision INTEGER NOT NULL CHECK (to_revision > from_revision),
    from_stage TEXT NOT NULL,
    to_stage TEXT NOT NULL,
    reason TEXT NOT NULL,
    invalidated_node_ids_json TEXT NOT NULL,
    invalidated_evidence_ids_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    FOREIGN KEY (investigation_id, from_revision)
        REFERENCES investigation_state_versions(investigation_id, revision) ON DELETE CASCADE,
    FOREIGN KEY (investigation_id, to_revision)
        REFERENCES investigation_state_versions(investigation_id, revision) ON DELETE CASCADE,
    UNIQUE (investigation_id, from_revision, to_revision)
);

CREATE INDEX idx_investigation_state_latest
    ON investigation_state_versions(investigation_id, revision DESC);
CREATE INDEX idx_investigation_transitions_order
    ON investigation_transitions(investigation_id, from_revision, to_revision);
