# Phase 31 — Research: Scalable Outputs, File Understanding, and Honest Access Modes

## User outcome

DataPilot Copilot must:

1. make the three visible access choices materially different and enforce them at every execution entry point;
2. read and explain file contents rather than stopping at a filename/directory listing;
3. render Mermaid, offline geographic maps, and bounded interactive scientific 3D;
4. explore million-row datasets without sending the full dataset to React;
5. pin and filter Run Canvas artifacts;
6. handle files above 100 MiB, proprietary/unknown binaries, and multi-GB artifacts without browser/RAM duplication;
7. keep audio/video intentionally out of this phase.

## Verified current-state problems

- The UI persists the correct legal pairs (`review+scoped`, `auto_edit+scoped`, `autonomous+expanded`), but `CopilotReActAgent._policy_requires_approval()` immediately returns false for every read-only call. Therefore Review can list/read/search without consent.
- The lower workspace tool handler also checks approvals only inside its mutation branch. Direct tool invoke, file preview, and legacy plan execution can bypass a UI-only fix.
- A directory listing can satisfy a small model even when the request asks what is inside a file. Successful file reads also lack the deterministic grounded fallback already used for directory listings.
- Text reading stops at 1 MiB without an explicit continuation cursor; document extraction is narrow and bounded; binary content is represented only by a sentinel.
- `register_artifact()` can serialize and cache the complete content; the current file card uses `fetch().blob()`; the browser endpoint rejects files above 100 MiB.
- The existing DuckDB/Arrow streaming engine, dataset handles, materialization budget, `FileResponse`, Electron IPC validation, ECharts, and Phase 29 display bundles are reusable foundations.

## Locked access semantics

| Choice | Read/list/search/metadata/system inspection | Ordinary create/edit/move | Overwrite | Command/network/external | Delete/destructive/reduced isolation | Scope |
|---|---|---|---|---|---|---|
| Ask for approval | Ask for the exact call | Ask | Ask | Ask | Ask | Authorized roots |
| Approve for me | Automatic | Automatic | Ask | Ask | Ask | Authorized roots |
| Full access | Automatic | Automatic | Ask before replacement | Independently governed; safety checks remain | Always ask | Enumerated local fixed/removable roots |

Plan/Act is orthogonal: Plan may inspect only according to the selected access policy and must not silently mutate. Approval is bound to the exact tool, normalized arguments, policy/scope version, and task; it is one-use.

## Architecture decisions

### Central approval decision

Create one shared, pure approval classifier and call it from the Copilot pre-gate and the central registry/execution boundary. All routes that execute a registered tool must pass through that boundary. Review read approvals must retain `read_only` side-effect metadata; UI labels must not call them mutations.

### File understanding

- Add cursor-based bounded text reads with explicit encoding, bytes read, truncation, and next cursor. Use an O(1) path-size-mtime fingerprint for every file; compute SHA-256 synchronously only below the fixed small-file budget and report larger hashes as pending/on-demand.
- Keep document extraction bounded and add lightweight offline adapters for formats already supported by installed libraries or standard ZIP/XML containers (DOCX, PPTX, ODT, IPYNB); return honest actionable statuses such as `OCR_REQUIRED`, `ENCRYPTED_DOCUMENT`, or `UNSUPPORTED_FORMAT`.
- Require a second-stage content read when intent asks to read/summarize/explain a file; a directory listing alone is insufficient.
- Provide deterministic grounded output after successful file/document/binary inspection when the compact LLM returns empty or weak prose.
- Unknown binary inspection is metadata + MIME/signature + timestamps + streaming hash + bounded hex/ASCII prefix. It never auto-executes, extracts, deserializes, or loads a plugin.

### Million-row grids

Use `DatasetHandle + StreamingEngine` as the only source of truth. Add a typed window service with bounded offset/limit, allow-listed columns/operators, parameterized values, stable sort, filtered/total counts, drift fingerprint, cancellation identity, and small client LRU. React renders only visible rows with `@tanstack/react-virtual`.

### Large and multi-GB artifacts

- Inline artifact content gets a strict JSON byte ceiling.
- Large content is represented by an immutable descriptor (`storage_kind`, `content_uri`/`dataset_id`, size, MIME, fingerprint, bounded preview).
- Cache descriptors, not payloads.
- Keep the 100 MiB browser Blob guard. Desktop uses narrow Electron IPC for validated Open, Reveal, and Save Copy. Save Copy streams/copies to `*.partial`, fsyncs, and atomically renames; cancellation/error removes only the partial file.
- Loading a 100 MiB+ output into system RAM is rejected as the design because it duplicates an already-local artifact, can create Chromium/IPC copies, and does not scale to multi-GB data.

### First-class visualizations

- Mermaid: lazy `mermaid`, strict mode, HTML labels/clicks off, source/edge limits, current source card as failure fallback.
- Geo: reuse ECharts 6 with `MapChart + GeoComponent`; accept only bounded local GeoJSON/SVG descriptors registered under stable IDs; never fetch map assets from the network.
- 3D: do not use ECharts-GL because its documented 2.x compatibility is ECharts 5.x while DataPilot uses ECharts 6. Add lazy `three` with a declarative scene contract for scatter, surface, and mesh; no LLM JavaScript, shaders, remote models, or remote textures. Apply CPU/GPU limits, deterministic downsampling, cleanup, context-loss handling, and 2D/JSON fallback.
- Canvas: pin/filter/collapse metadata references stable artifact IDs and never duplicates artifact content.

## Dependency decisions

- Reuse: ECharts, DuckDB, PyArrow, FastAPI/Starlette, Electron native APIs.
- Add lazy frontend dependencies: `mermaid`, `@tanstack/react-virtual`, `three`.
- Reject: `echarts-gl` under the current ECharts 6 stack; a new binary-MIME dependency; custom home-grown virtualization.

## Primary-source research

- Mermaid strict/sandbox security and render API: https://mermaid.js.org/config/usage
- Mermaid secure limits: https://mermaid.js.org/config/schema-docs/config
- ECharts registered maps and offline map-data responsibility: https://echarts.apache.org/en/api and https://echarts.apache.org/en/download-map.html
- ECharts-GL compatibility statement: https://github.com/ecomfe/echarts-gl
- Three declarative geometry/control/cleanup primitives: https://threejs.org/docs/pages/BufferGeometry.html, https://threejs.org/docs/pages/OrbitControls, https://threejs.org/manual/pages/how-to-dispose-of-objects.html
- TanStack visible-row virtualization: https://tanstack.com/virtual/latest/docs/introduction
- DuckDB bounded LIMIT/OFFSET: https://duckdb.org/docs/current/sql/query_syntax/limit
- Arrow record-batch streaming: https://arrow.apache.org/docs/python/generated/pyarrow.RecordBatchReader.html
- FastAPI streamed file response: https://fastapi.tiangolo.com/advanced/custom-response/
- Electron narrow bridge, sender validation, isolation, save dialog, and shell actions: https://www.electronjs.org/docs/latest/tutorial/security, https://www.electronjs.org/docs/latest/tutorial/context-isolation, https://www.electronjs.org/docs/latest/api/dialog, https://www.electronjs.org/docs/latest/api/shell

## Explicit non-goals

- Audio/video playback.
- Executing unknown proprietary binaries.
- Loading a million rows or multi-GB payload into the renderer.
- Remote CDNs, remote map tiles, LLM-authored JavaScript/shaders, or silent format fallbacks.
- Removing the existing 100 MiB browser safety guard; the desktop native path supersedes it.

