# Phase 23: Evaluation-Driven Local LLM Fine-Tuning Pipeline & Trace Exporter

## Objective
Export real, empirically verified, successful investigation traces from DataPilot's `InvestigationStore` into standard JSONL fine-tuning datasets (ChatML, ShareGPT, Alpaca) so that local open models (e.g. Qwen 2.5 14B, Llama 3.1 8B) can be fine-tuned to act as Senior Data Scientists.

## Tasks
- [x] Task 1: Create `backend/intelligence/fine_tuning_exporter.py` with `FineTuningTraceExporter`. Strict quality filter via `backend.ds_engine.execution_receipt.verify_receipt`, rejecting tampered/missing receipts and errored stages. Extract system persona + ToolSpecs, user message with schema summary, and assistant response (DAG, arguments, statistical interpretations, 7-section executive report).
- [x] Task 2: Create `datapilot_finetune.py` CLI tool with `export` and `generate-config` subcommands.
- [x] Task 3: Create `configs/qwen_lora_config.yaml` with production-grade 4-bit QLoRA configuration for Axolotl / Unsloth (r=16, alpha=32, lr=2e-4, 7 target linear projection modules).
- [x] Task 4: Comprehensive test suite in `tests/test_fine_tuning_pipeline.py` verifying all 3 formats, quality filtering, tamper detection, CLI commands, and config validity.
