"""Обучение LoRA SFT (4-bit QLoRA) через trl.SFTTrainer под T4 16GB VRAM.

Учит модель формату <think>...</think> + <sql>...</sql> и банковской схеме БД
на 600 русскоязычных примерах (cosine lr, gradient checkpointing, paged_adamw_8bit).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rewards import build_messages  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA SFT обучение для русскоязычного Text-to-SQL")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train_path", type=Path, default=PROJECT_ROOT / "data" / "train.jsonl")
    parser.add_argument("--val_path", type=Path, default=PROJECT_ROOT / "data" / "val.jsonl")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "artifacts" / "sft_lora")
    parser.add_argument("--log_path", type=Path, default=PROJECT_ROOT / "artifacts" / "sft_train_log.json")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Быстрый тест пайплайна за 10 шагов")
    return parser.parse_args()


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def format_sft_example(example: dict) -> dict:
    """Разделяет контекст и целевой ответ для completion-only loss."""
    return {
        "prompt": build_messages(example["question"], example["schema"]),
        "completion": [{
            "role": "assistant",
            "content": f"<think>{example['reasoning_trace']}</think>\n<sql>{example['gold_sql']}</sql>",
        }],
    }


def main() -> None:
    args = parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("Для 4-bit QLoRA включите CUDA GPU.")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Для SFT с causal LM стандартный padding_side='right'
    tokenizer.padding_side = "right"

    # 4-bit NF4 QLoRA позволяет уверенно уложить 1.5B модель в 16 ГБ VRAM на T4
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # Адаптируем все линейные проекции внимания и MLP (стандарт для Qwen2.5)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    limit = 40 if args.dry_run else None
    train_raw = load_jsonl(args.train_path, limit=limit)
    val_raw = load_jsonl(args.val_path, limit=16 if args.dry_run else None)

    train_ds = Dataset.from_list([format_sft_example(ex) for ex in train_raw])
    val_ds = Dataset.from_list([format_sft_example(ex) for ex in val_raw])

    sft_kwargs: dict = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "max_steps": 10 if args.dry_run else -1,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "fp16": True,  # T4 (Turing) не поддерживает аппаратный bf16
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit",
        "logging_steps": 5,
        "eval_strategy": "no" if args.dry_run else "epoch",
        "save_strategy": "no",
        "completion_only_loss": True,
        "max_length": args.max_seq_length,
        "warmup_ratio": 0.05,
        "report_to": "none",
        "seed": args.seed,
    }
    sft_config = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    print(
        f"Старт LoRA SFT: model={args.model_name}, train={len(train_ds)}, "
        f"val={len(val_ds)}, dry_run={args.dry_run}"
    )
    trainer.train()

    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    log_payload = {
        "model_name": args.model_name,
        "seed": args.seed,
        "dry_run": args.dry_run,
        "log_history": trainer.state.log_history,
    }
    args.log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"LoRA SFT адаптер сохранён в {args.output_dir}")
    print(f"Логи обучения сохранены в {args.log_path}")


if __name__ == "__main__":
    main()
