# Phase 33 — Safe 7B Default Replacement & Privacy-First Cloud Qwen Support

## Goal
1. Safely replace `qwen2.5:3b-instruct` with `qwen2.5:7b-instruct` stored on `D:\ollama-models` (avoiding `C:` disk pressure) and update codebase defaults cleanly while preserving 4GB-laptop compatibility as a secondary fallback.
2. Make Cloud LLM mode genuinely **Privacy-First** and **Model-Consistent**:
   - Support **same-model Cloud Qwen** via remote/Ollama Cloud (`OLLAMA_URL` + `OLLAMA_API_KEY` + `OllamaAdapter`, e.g., `https://ollama.com` or private Tailscale/cloud GPU `ollama serve` running `qwen2.5:7b-instruct` / `32b`) AND sovereign open-weight OpenAI-compatible hosts (`Qwen/Qwen2.5-7B-Instruct` on vLLM/Together/OpenRouter/Groq).
   - Enforce **mandatory Outbound Privacy Shield Sanitization** before ANY non-local LLM HTTP call leaves the laptop: unconditional secret redaction + `network_policy_manager.sanitize_outbound_text` (`pii_vault` tokenization of emails, phones, SSN, PAN, Aadhaar, cards, IPs) + outbound audit logging. Zero payload reaches external servers with raw PII or secrets.

## Wave 1 — Parallel Work Packages (Zero Overlap)
- **Package A (Privacy-First Cloud Qwen + Outbound Shield + Backend 7B Defaults)**:
  - `backend/intelligence/ollama_service.py`
  - `backend/intelligence/model_gateway.py`
  - `backend/agent/config.py`
  - `backend/main.py`
  - `backend/api/chat.py`
  - `modules/semantic_planner.py`
- **Package B (Frontend 7B Defaults + Centralized Invariant + Privacy Cloud Eval Tests)**:
  - `src/App.jsx` (line 333 ONLY, outside Home block!)
  - `src/components/AICoPilot.jsx` (line 2469 fallback ONLY)
  - `src/components/ResultPanel.jsx` (line 155 hint ONLY)
  - `tests/test_real_world_validation.py` (line 1182 config default invariant)
  - `tests/test_golden_agent_eval.py` (add Privacy-First Remote Ollama Bearer + PII/secret scrubbing + 7B default tests)

## Wave 2 — Verification & Live `qwen2.5:7b-instruct` Test
- Confirm `ollama list` shows `qwen2.5:7b-instruct` in `D:\ollama-models` (`qwen2.5:3b-instruct` removed).
- Re-run regression suites, frontend tests, `oxlint`, `npm run build`, AND run live Ollama `qwen2.5:7b-instruct` test (`"mere d\\projects ma kitne folder hai"` + SQL/analytics!).
