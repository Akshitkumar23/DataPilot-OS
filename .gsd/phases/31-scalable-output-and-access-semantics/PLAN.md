# Phase 31 — Plan Index

## Goal

Make DataPilot's access choices honest, make file-content questions produce verified content, and close every non-audio/video output gap with bounded source-backed or declarative rendering.

## Four-package dependency graph

| Package | Purpose | Depends on | Can run in parallel |
|---|---|---|---|
| 31-01 | Central access policy + file-content grounding | none | none; establishes trust boundary |
| 31-02 | Artifact descriptors + canonical output contracts + native large-file actions | 31-01 | after 31-01 only (`chat.py` and file inspector reuse) |
| 31-03 | Dataset windows + virtual grid + Canvas persistence | 31-02 | backend/frontend halves may run in parallel after contracts are fixed |
| 31-04 | Mermaid/Geo/3D rendering + independent hostile verification | 31-02 and 31-03 | renderer implementation and read-only verifier may begin in parallel; final acceptance waits for all |

Detailed executable packages:

1. `31-01-PLAN.md`
2. `31-02-PLAN.md`
3. `31-03-PLAN.md`
4. `31-04-PLAN.md`

No implementation package may start before its dependencies pass their listed verification. Files repeated across packages are deliberately sequential integration points, never concurrent ownership.

## Locked measurable budgets

- Text read chunk: at most 256 KiB; explicit cursor/truncation.
- Synchronous whole-file hash: at most 32 MiB; larger files use path-size-mtime fingerprint plus `pending`/on-demand hash status.
- Binary preview: at most 8 KiB hex/ASCII.
- Inline artifact JSON: at most 1 MiB; descriptor cache: at most 64 records.
- Dataset window: default 200, hard maximum 500 rows; client cache: at most 8 windows; mounted grid rows: at most 200.
- Browser Blob download: existing 100 MiB ceiling remains; larger desktop actions stream/copy on disk.
- Mermaid: at most 50,000 source characters and 500 edges.
- Inline GeoJSON: at most 1 MiB, 5,000 features, 200,000 coordinate scalars, nesting depth 16; larger maps require an artifact reference.
- 3D: backend display target 50,000 points; client hard maximum 100,000 points, 200,000 triangles, and 32 MiB decoded geometry buffers.
- Canvas view state: at most 128 pinned IDs, 256 collapsed IDs, and a 256-character query.
- One-million-row acceptance: no pandas full reader; renderer DOM at most 200 data rows; backend RSS delta at most 256 MiB on the controlled fixture.

## Completion gate

Phase 31 completes only after:

- all four plans pass their own commands;
- real browser/Electron acceptance verifies rendered SVG/canvas/fallback and narrow layout;
- the independent hostile suite verifies every direct-route policy bypass and large-output boundary;
- `.gsd/phases/31-scalable-output-and-access-semantics/VERIFICATION.md` records commands, exit codes, counts, screenshots/probes, and honest environment limitations;
- `PRD.md`, `.gsd/STATE.md`, and `progress.txt` are updated with evidence, not expectations.

