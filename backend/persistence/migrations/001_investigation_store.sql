CREATE TABLE investigations (
    investigation_id TEXT PRIMARY KEY,
    spec_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    version INTEGER NOT NULL DEFAULT 0 CHECK (version >= 0),
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE plan_versions (
    investigation_id TEXT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    version INTEGER NOT NULL CHECK (version > 0),
    plan_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    PRIMARY KEY (investigation_id, version)
);

CREATE TABLE plan_steps (
    investigation_id TEXT NOT NULL,
    plan_version INTEGER NOT NULL,
    step_id TEXT NOT NULL,
    step_json TEXT NOT NULL,
    PRIMARY KEY (investigation_id, plan_version, step_id),
    FOREIGN KEY (investigation_id, plan_version)
        REFERENCES plan_versions(investigation_id, version) ON DELETE CASCADE
);

CREATE TABLE step_dependencies (
    investigation_id TEXT NOT NULL,
    plan_version INTEGER NOT NULL,
    step_id TEXT NOT NULL,
    depends_on_step_id TEXT NOT NULL,
    PRIMARY KEY (investigation_id, plan_version, step_id, depends_on_step_id),
    FOREIGN KEY (investigation_id, plan_version, step_id)
        REFERENCES plan_steps(investigation_id, plan_version, step_id) ON DELETE CASCADE,
    FOREIGN KEY (investigation_id, plan_version, depends_on_step_id)
        REFERENCES plan_steps(investigation_id, plan_version, step_id) ON DELETE CASCADE
);

CREATE TABLE task_runs (
    task_id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL,
    plan_version INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    version INTEGER NOT NULL DEFAULT 0 CHECK (version >= 0),
    error_json TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (investigation_id, plan_version)
        REFERENCES plan_versions(investigation_id, version) ON DELETE RESTRICT
);

CREATE TABLE task_events (
    cursor INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES task_runs(task_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (task_id, idempotency_key)
);

CREATE TABLE source_grants (
    grant_id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    capability TEXT NOT NULL,
    scope TEXT NOT NULL,
    fingerprint TEXT,
    metadata_json TEXT NOT NULL,
    revoked_at TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE approvals (
    approval_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES task_runs(task_id) ON DELETE CASCADE,
    plan_version INTEGER NOT NULL,
    tool_id TEXT NOT NULL,
    normalized_args_hash TEXT NOT NULL,
    grant_ids_json TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    consumed_at TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE tool_calls (
    tool_call_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES task_runs(task_id) ON DELETE CASCADE,
    approval_id TEXT REFERENCES approvals(approval_id) ON DELETE RESTRICT,
    tool_id TEXT NOT NULL,
    normalized_args_json TEXT NOT NULL,
    status TEXT NOT NULL,
    receipt_json TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE receipts (
    receipt_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES task_runs(task_id) ON DELETE CASCADE,
    receipt_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE artifacts (
    artifact_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES task_runs(task_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    uri TEXT NOT NULL,
    fingerprint TEXT,
    metadata_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES task_runs(task_id) ON DELETE CASCADE,
    state_json TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE rollback_records (
    rollback_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES task_runs(task_id) ON DELETE CASCADE,
    checkpoint_id TEXT REFERENCES checkpoints(checkpoint_id) ON DELETE SET NULL,
    record_json TEXT NOT NULL,
    status TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_task_events_task_cursor ON task_events(task_id, cursor);
CREATE INDEX idx_task_runs_investigation ON task_runs(investigation_id, created_at);
CREATE INDEX idx_approvals_task ON approvals(task_id, consumed_at, expires_at);
