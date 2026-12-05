# Phase 33 Verification — Safe `7B` Default Migration, Live Local `7B` Install & Privacy-First Cloud Qwen UI

**Date:** 2026-12-04
**Status:** COMPLETE & LIVE-VERIFIED

---

## 1. Local `qwen2.5:7b-instruct` Fix & Storage Migration (`D:\ollama-models`)
- Removed `qwen2.5:3b-instruct` (`ollama rm qwen2.5:3b-instruct`) and persisted user environment variable `OLLAMA_MODELS=D:\ollama-models` (preserving `nomic-embed-text:latest` `274 MB`).
- Root cause of earlier `ollama pull` failure (`dial tcp [2606:4700:113::1]:443: connectex`): ISP IPv6 routing to Cloudflare R2 timed out while IPv4 worked cleanly.
- Downloaded the exact official `registry.ollama.ai/v2/library/qwen2.5/blobs/sha256:2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730` (`4683073952` bytes / `4.36 GiB`) via `curl.exe -4` (at ~32 MB/s), verified exact SHA-256 checksum (`2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730`), assembled the official Qwen2.5 `TEMPLATE`, `SYSTEM`, `stop` parameters, and `LICENSE`, registered `qwen2.5:7b-instruct` (`3d2684e28682`, `4.7 GB`, capabilities: `completion`, `tools`) via `ollama create`, and removed temporary `_download` and leftover `-partial*` blobs.
- Verified disk space (`Get-PSDrive`):
  - **`C:`**: `138.66 GB` used / **`6.8 GB` free**
  - **`D:`**: `24.34 GB` used / **`67.65 GB` free**
- `ollama.exe serve` daemon (`task-5209`) running on `http://127.0.0.1:11434` (`OLLAMA_MODELS=D:\ollama-models`).

---

## 2. Live Local `qwen2.5:7b-instruct` Benchmarks & Functional Proof
- `test_copilot_react_agent.py::test_copilot_react_agent_live_qwen_conversation`: **`1 passed` (`150.26s`)** — Ollama timing logs: prompt eval `3,407` tokens @ `31.09 t/s` (`109.6s` cold load+eval), generation `3.70 t/s`.
- Live Hinglish multi-drive query `"mere d\projects ma kitne folder hai"` (`CopilotReActAgent().run`): **`SUCCEEDED`** in **`176.92s`** (`tools: [('list_directory', {'path': 'D:\\projects', 'recursive': False}, True)]`, `Items: 11 (Folders: 8, Files: 3)`, zero regex arg overrides).
- Live Data Science analytics query `"Compute the average spend per segment from the connected dataset."`: **`SUCCEEDED`** in **`139.06s`** (`tools: [('run_python', {"code": "df.groupby('segment')['spend'].mean()", ...}, True)]`, Free `$30.00`, Pro `$150.00`, generation ~`3.49 t/s`).

---

## 3. Code Changes Implemented

### Backend (`7B` Defaults, Cloud Qwen Shield & Policy Gate)
- [ollama_service.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/intelligence/ollama_service.py) & [model_gateway.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/intelligence/model_gateway.py) & [config.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/agent/config.py) & [main.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/main.py) & [chat.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/chat.py) & [semantic_planner.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/modules/semantic_planner.py):
  - Default model upgraded to `"qwen2.5:7b-instruct"`; remote Ollama Cloud (`OLLAMA_URL` + `OLLAMA_API_KEY` + Bearer auth) and OpenAI-Compatible/Anthropic supported with fail-closed `EXTERNAL_LLM_DISABLED` / `API_KEY_MISSING` / `DATAPILOT_ALLOW_PRIVATE_LLM` SSRF checks and unconditional `_sanitize_messages_for_remote_endpoint()` PII + secret scrubbing before egress.
- [network_policy.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/agent/network_policy.py) & [extensions.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/extensions.py):
  - Added `allow_cloud_llm: bool = False` (independent of Web Search & Remote MCP) and `can_call_external_llm()`, deriving `air_gap_mode = not (allow_web_search or allow_network_mcp or allow_cloud_llm)`.
- [model_routes.py](file:///c:/Users/Mr/Desktop/DataPilot%20OS/backend/api/model_routes.py):
  - Hardened `POST /api/models/active` and `POST /api/models/ping` to enforce `_ensure_external_llm_allowed` BEFORE making outbound HTTP probes to non-local URLs (blocking Air-Gap & SSRF attacks fail-closed with HTTP `403`/`400`), with `_scrub_secret()` keeping API keys out of logs/errors.

### Frontend (`7B` Defaults + Reachable `Models` / Cloud Qwen & Privacy Switcher UI)
- [App.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/App.jsx#L333), [ResultPanel.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/components/ResultPanel.jsx#L155): upgraded default hints to `'qwen2.5:7b-instruct'` (`App.jsx` Home workspace block untouched).
- [AICoPilot.jsx](file:///c:/Users/Mr/Desktop/DataPilot%20OS/src/components/AICoPilot.jsx):
  - Added reachable `Models` button (`aria-label="Model and Privacy Settings"`) opening the lazy `Model, Cloud and Privacy Settings` dialog (removed dead `false && showExtensionsPopover` gate while keeping removed `⚡ Skills & MCP` absent).
  - Integrated `GET / POST /api/models/active` (`Cloud / Remote Qwen` collapsible form with `Ollama Cloud` & `OpenAI-Compat Qwen` presets, masked `type="password"` API key cleared immediately after submit, zero `localStorage`/`sessionStorage` key persistence, and `Use Local` reset) + `Cloud LLM (PII-Redacted)` toggle (`allow_cloud_llm`) in `Privacy & Network Shield`.

---

## 4. Empirical Verification (Post-Final-Edit)
- **17-Suite Backend Pytest (`task-5522`)**: **`281 passed, 0 failed`** in `92.10s` (`2 warnings`).
- **Centralized Config Invariant (`test_real_world_validation.py -k "test_centralized_agent_config_invariants"`)**: **`1 passed, 29 deselected`** in `9.69s`.
- **Live `qwen2.5:7b-instruct` React Agent Test (`task-5418`)**: **`1 passed, 3 deselected`** in `150.26s`.
- **Live `qwen2.5:7b-instruct` Multi-Drive & Analytics E2E (`task-5464`)**: `SUCCEEDED` (`176.92s` & `139.06s`, exit code `0`).
- **7 Frontend JS/MJS Suites (`node --test`, `task-5508`)**: **`26 passed, 0 failed, 0 skipped`** in `3337.7722ms`.
- **Static Lint (`npx oxlint`)**: **`0 errors`**, `76 warnings` (59 files, `69ms`).
- **Production Build (`npm run build` / `vite v8.1.5`)**: **`2404 modules transformed`**, built in **`1.65s`** (exit code `0`).
- **Python Compile (`py_compile`) & `git diff --check`**: exit code `0`.

---

## 5. What Was Not Run Live
- Live external internet calls to hosted Ollama Cloud (`https://ollama.com`) / OpenAI-compatible remote endpoints were verified via fail-closed HTTP `TestClient` + mocked HTTP transport tests (`test_api_models_active_enforces_airgap_and_ssrf_and_allows_cloud_qwen`, `test_privacy_first_remote_ollama_cloud_bearer_and_pii_scrubbing`), since no live user cloud API key is stored in the environment.
