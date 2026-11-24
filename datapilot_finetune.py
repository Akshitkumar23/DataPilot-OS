#!/usr/bin/env python3
"""
DataPilot OS — Phase 23: Local LLM Fine-Tuning CLI & Config Generator.

Provides commands:
1. export: Extracts cryptographically verified, error-free investigation traces
   from InvestigationStore into standard JSONL datasets (ChatML, ShareGPT, Alpaca).
2. generate-config: Emits standard, production-grade 4-bit QLoRA configuration YAML
   for Axolotl / Unsloth (Qwen/Qwen2.5-Coder-14B-Instruct, meta-llama/Llama-3.1-8B-Instruct).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.intelligence.fine_tuning_exporter import FineTuningTraceExporter
from backend.persistence.investigation_store import InvestigationStore


TARGET_MODULES_DEFAULT = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def build_lora_config(
    model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct",
    dataset_path: str = "data/finetune_traces.jsonl",
    framework: str = "axolotl",
    dataset_format: str = "chatml",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    micro_batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    num_epochs: int = 3,
    sequence_len: int = 4096,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Constructs a production-grade 4-bit QLoRA configuration dictionary for Axolotl or Unsloth.
    """
    safe_name = model_id.split("/")[-1].lower().replace(".", "_")
    resolved_output_dir = output_dir or f"./lora-out-{safe_name}"

    is_qwen = "qwen" in model_id.lower()
    is_llama = "llama" in model_id.lower()

    # Determine chat template / role mapping
    if dataset_format == "chatml":
        roles_config = {
            "system": ["system"],
            "user": ["user"],
            "assistant": ["assistant"],
        }
        dataset_entry = {
            "path": dataset_path,
            "type": "chatml",
            "roles": roles_config,
        }
    elif dataset_format == "sharegpt":
        dataset_entry = {
            "path": dataset_path,
            "type": "sharegpt",
            "conversation": "conversations",
        }
    else:  # alpaca
        dataset_entry = {
            "path": dataset_path,
            "type": "alpaca",
        }

    config: Dict[str, Any] = {
        "base_model": model_id,
        "model_type": "AutoModelForCausalLM",
        "tokenizer_type": "AutoTokenizer",
        "load_in_8bit": False,
        "load_in_4bit": True,
        "strict": False,
        # LoRA Architecture
        "adapter": "qlora",
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lora_target_modules": list(TARGET_MODULES_DEFAULT),
        "lora_target_linear": True,
        # Datasets
        "datasets": [dataset_entry],
        "val_set_size": 0.05,
        "output_dir": resolved_output_dir,
        # Sequence & Batching
        "sequence_len": sequence_len,
        "sample_packing": True,
        "pad_to_sequence_len": True,
        "micro_batch_size": micro_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_epochs": num_epochs,
        # Optimizer & Scheduler
        "optimizer": "paged_adamw_8bit",
        "learning_rate": learning_rate,
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        # Hardware & Speed
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {
            "use_reentrant": False,
        },
        "flash_attention": True,
        "bf16": "auto",
        "fp16": False,
        "tf32": True,
        # Logging & Checkpoints
        "logging_steps": 10,
        "eval_steps": 50,
        "save_strategy": "steps",
        "save_steps": 100,
        "save_total_limit": 3,
        "seed": 42,
    }

    if framework.lower() == "unsloth":
        config["unsloth"] = {
            "max_seq_length": sequence_len,
            "load_in_4bit": True,
            "fast_inference": True,
        }

    return config


def run_export(
    store_path: str,
    output_path: str,
    format_type: str = "chatml",
) -> Dict[str, Any]:
    """Executes trace export pipeline from InvestigationStore."""
    db_file = Path(store_path)
    if not db_file.exists():
        raise FileNotFoundError(f"InvestigationStore database not found at: {db_file.resolve()}")

    store = InvestigationStore(db_file)
    exporter = FineTuningTraceExporter()
    summary = exporter.export_verified_traces(store, output_path, format=format_type)
    return summary


def run_generate_config(
    model_id: str,
    output_path: str,
    dataset_path: str = "data/finetune_traces.jsonl",
    framework: str = "axolotl",
    format_type: str = "chatml",
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> Path:
    """Generates and writes standard 4-bit QLoRA configuration YAML."""
    config = build_lora_config(
        model_id=model_id,
        dataset_path=dataset_path,
        framework=framework,
        dataset_format=format_type,
        learning_rate=learning_rate,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml.dump(config, sort_keys=False, default_flow_style=False)

    header = (
        f"# DataPilot OS — Autonomous Senior Data Scientist LoRA Fine-Tuning Configuration\n"
        f"# Model: {model_id}\n"
        f"# Target Framework: {framework.capitalize()} (4-bit QLoRA)\n\n"
    )

    out_file.write_text(header + yaml_text, encoding="utf-8")
    return out_file


def create_parser() -> argparse.ArgumentParser:
    """Creates top-level ArgumentParser for datapilot_finetune."""
    parser = argparse.ArgumentParser(
        prog="datapilot_finetune",
        description="DataPilot OS — Evaluation-Driven LLM Fine-Tuning Pipeline & Config Generator",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Subcommands")

    # Command: export
    export_parser = subparsers.add_parser(
        "export",
        help="Export verified successful investigation traces to JSONL fine-tuning dataset.",
    )
    export_parser.add_argument(
        "--store",
        "-s",
        type=str,
        default=".datapilot/investigations.sqlite3",
        help="Path to InvestigationStore SQLite database.",
    )
    export_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/finetune_traces.jsonl",
        help="Output JSONL dataset file path.",
    )
    export_parser.add_argument(
        "--format",
        "-f",
        type=str,
        default="chatml",
        choices=["chatml", "sharegpt", "alpaca"],
        help="Target fine-tuning format (chatml, sharegpt, alpaca).",
    )

    # Command: generate-config
    config_parser = subparsers.add_parser(
        "generate-config",
        help="Generate standard Axolotl / Unsloth 4-bit QLoRA YAML configuration.",
    )
    config_parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="Qwen/Qwen2.5-Coder-14B-Instruct",
        help="HuggingFace model ID (e.g. Qwen/Qwen2.5-Coder-14B-Instruct or meta-llama/Llama-3.1-8B-Instruct).",
    )
    config_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="configs/qwen_lora_config.yaml",
        help="Destination YAML configuration path.",
    )
    config_parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default="data/finetune_traces.jsonl",
        help="Path to exported training dataset.",
    )
    config_parser.add_argument(
        "--framework",
        type=str,
        default="axolotl",
        choices=["axolotl", "unsloth"],
        help="Fine-tuning framework (axolotl or unsloth).",
    )
    config_parser.add_argument(
        "--lr",
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate for LoRA fine-tuning (default: 2e-4).",
    )
    config_parser.add_argument(
        "--lora-r",
        "-r",
        type=int,
        default=16,
        help="LoRA rank (default: 16).",
    )
    config_parser.add_argument(
        "--lora-alpha",
        "-a",
        type=int,
        default=32,
        help="LoRA alpha (default: 32).",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI Entrypoint for datapilot_finetune."""
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command == "export":
        print("=" * 70)
        print("DataPilot OS — Verified Investigation Trace Exporter")
        print("=" * 70)
        print(f"Store Path   : {args.store}")
        print(f"Output File  : {args.output}")
        print(f"Schema Format: {args.format}")
        print("-" * 70)

        try:
            summary = run_export(args.store, args.output, args.format)
            print(" Export Summary:")
            print(f"  • Total Investigations Scanned: {summary['total_investigations']}")
            print(f"  • Successfully Exported Traces : {summary['exported_traces']}")
            print(f"  • Rejected (Tampered/Failed)   : {summary['rejected_tampered']}")
            print(f"  • Destination File             : {summary['output_file']}")
            print("=" * 70)
            return 0
        except Exception as exc:
            print(f"❌ Error during export: {exc}", file=sys.stderr)
            return 1

    elif args.command == "generate-config":
        print("=" * 70)
        print("DataPilot OS — QLoRA Training Configuration Generator")
        print("=" * 70)
        print(f"Base Model : {args.model}")
        print(f"Framework  : {args.framework}")
        print(f"Dataset    : {args.dataset}")
        print(f"Output YAML: {args.output}")
        print("-" * 70)

        try:
            out_file = run_generate_config(
                model_id=args.model,
                output_path=args.output,
                dataset_path=args.dataset,
                framework=args.framework,
                learning_rate=args.lr,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
            )
            print(f" Config successfully written to: {out_file.resolve()}")
            print("-" * 70)
            print("Launch Command (Axolotl):")
            print(f"  accelerate launch -m axolotl.cli.train {args.output}")
            print("Launch Command (Unsloth):")
            print(f"  python -m unsloth {args.output}")
            print("=" * 70)
            return 0
        except Exception as exc:
            print(f"❌ Error generating config: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
