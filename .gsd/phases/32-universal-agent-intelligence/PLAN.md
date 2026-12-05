# Phase 32 — Universal Agent Intelligence (7B/Cloud-Ready + Context-First + Tool Recovery)

## Goal
Make DataPilot Copilot work cleanly and flexibly on capable **7B local models** (`qwen2.5:7b-instruct` / `qwen2.5-coder:7b`) and **Cloud BYOK models** (OpenAI-compatible / Gemini OpenAI-compat / OpenRouter / Groq / Anthropic during development), without hardcoded drives or fragile 3B regex crutches interfering with capable models, while reconciling all regression suites with Phase 31 access semantics.

## Architecture Decisions
1. **Dynamic OS-Agnostic Environment Card (`copilot_agent.py`)**:
   - Dynamically enumerates platform, `Path.home()`, existing standard user dirs (`Desktop`, `Documents`, `Downloads`), active workspace, active policy + `full_access`, and ALL authorized volumes/roots (`1`, `2`, `4`, or `N` roots — zero hardcoded `C:`/`D:`) + dataset schema + model tier.
2. **Model-Tier Adaptive Reasoning (`subagent_runner.py` + `copilot_agent.py` + `copilot_tools.py`)**:
   - `compact` (`<= 4.5B`, e.g. `qwen2.5:3b`): budget `8` tools, keeps compact folder guardrail when needed.
   - `standard` (`7B`–`19B`, e.g. `qwen2.5:7b-instruct`, `qwen2.5-coder:7b`, `gemini-*-flash`, `haiku`): budget `16` tools, `max_turns=12`, **disables query-regex argument rewriting** (`allow_small_model_arg_overrides=False`) so capable models decide cleanly from context + tool feedback.
   - `deep` (`>= 20B`, `gpt-*`, `claude-*-sonnet/opus`, `deepseek-v3/r1`, `gemini-*-pro`): budget `28` tools, `max_turns=16`, full autonomy without small-model overrides.
3. **Cloud BYOK Tool-Calling Streaming Bridge (`ollama_service.py`)**:
   - Routes `chat_with_tools_stream`, `chat_with_tools`, and `verify_ready` through `model_gateway` when `active_provider` is `openai_compatible` or `anthropic` (full SSE `tool_calls` + Anthropic `tool_use` support), failing closed on air-gap (`network_policy_manager`) or missing credentials with zero silent provider swaps.
4. **Tool-Boundary Forgiveness & Actionable Self-Correction (`tools.py`, `copilot_tools.py`)**:
   - Any drive shorthand `A:\`..`Z:\` or colon-less `a\`..`z\` normalized at tool boundary (`tools.py`), dynamic cross-root `suggested_paths` on `PATH_NOT_FOUND` across arbitrary `N` drives/roots, and `similar_columns` + hints on SQL errors (`copilot_tools.py`).
5. **Contracts & Full Regression Closure (`display_bundle.py`, test suites + `test_golden_agent_eval.py`)**:
   - Normalize `.xlsx` `sheets` dict in `display_bundle.py` for `DocumentPreviewRenderer` & `test_universal_output_engine.py` while keeping `file_content.py` intact.
   - Align legacy read-execution tests with `AgentPolicy.AUTO_EDIT` (preserving strict `REVIEW` read-gating in `test_access_mode_read_semantics.py`) and fix `DATAPILOT_API_TOKEN` `monkeypatch` bleed in `test_ux_phase4_run_control.py`.

## Wave 1 — Parallel Work Packages (Zero Overlap)
- **Package A**: `backend/intelligence/ollama_service.py`, `backend/agent/subagent_runner.py`, `backend/core/display_bundle.py`
- **Package B**: `backend/agent/tools.py`, `backend/agent/copilot_tools.py`, `backend/agent/copilot_agent.py`
- **Package C**: `tests/test_copilot_agent.py`, `tests/test_logging_and_execution_trace.py`, `tests/test_copilot_reasoning_calc_system_tools.py`, `tests/test_ux_phase4_run_control.py`, `tests/test_unified_agent_architecture.py`, `tests/test_golden_agent_eval.py`

## Wave 2 — Full Verification
- Independent `gsd-verifier` verifies ALL suites (Phase 30, Phase 31, Phase 32, Universal Output, Unified Agent, Golden Eval) + `npm run build` + `npx oxlint` + live Ollama smoke check.
