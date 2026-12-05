# DataPilot GSD Validation Journal

## 2026-11-19 — Phase 17 Unified Durable Agent Runtime

- Store proof: 13 focused persistence tests passed.
- Security proof: approval, verification and path-security suites passed.
- Integrated proof: 153 passed, 10 skipped.
- UI/build proof: Vite production build passed; 1,809 modules transformed.
- Independent acceptance: 12/12 truths verified; commit `8a06849`.
- Review proof: final focused ponytail review returned `Ship` after coordinated evidence binding was fixed.
- Preservation proof: pre-existing uncommitted `src/App.jsx` hunks remain outside Phase-17 commits.

## 2026-12-03 — Nested Folder and Access-State Hardening

- Reproduction proof: Qwen used bare `dropprint`, producing the wrong `C:\Users\Mr\dropprint` target and `PATH_NOT_FOUND`.
- Filesystem proof: `C:\Users\Mr\Desktop\DropPrint` exists and direct Windows enumeration returned `COUNT=0`.
- Live fix proof: the same user prompt produced `list_directory({"path":"Desktop\\DropPrint"})`, successful observation at the correct path, and grounded final answer `Items: 0`.
- Access proof: adversarial tests cover Review, Auto-edit and Full access boundaries, Plan mutation gating, destructive approval, one-use approvals, invalid persisted/API state, traversal, wrong-root absolute paths, case matching and contradictory model prose.
- Regression proof: 180 backend/security tests passed; three Copilot UI contract suites passed; Vite production build passed with 2402 modules.

## 2026-12-03 — Phase 29 Independent Hardening

- Repository proof: all three `src/components/output/*.jsx` files changed from ignored to trackable while generated `output/` directories remain ignored.
- Security proof: tests reject external bearer-token downloads, iframe navigation/network side channels, unsafe file links, non-HTML `ui://` execution and oversized MCP frames.
- Load proof: display bundles cap grids at 500 rows × 100 columns and preserve true counts/truncation; inline preview cache is capped at 32.
- Isolation proof: stale stream responses cannot enter a newer Run Canvas and Electron denies untrusted child-frame navigation/requests.
- Regression proof: 73 Phase 29 backend/MCP tests, 180 existing backend/security tests, 8 non-live analytical visualization scenarios and 19 renderer/Electron/UI security contracts passed; production build passed with 2402 modules.
- Visual limitation: Windows UI automation failed to initialize twice with a missing kernel-assets path, so no live screenshot was claimed.
