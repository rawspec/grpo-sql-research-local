"""Обучение LoRA GRPO (4-bit QLoRA) через trl.GRPOTrainer под T4 16GB VRAM.

Поддерживает абляцию reward-функций через флаг --reward_mode:
- exec_only: только execution_match_reward (+1.0) — разреженный сигнал (RLVR).
- full: format_reward (+0.2) + syntax_reward (+0.3) + execution_match_reward (+1.0).

Сохраняет пошаговые логи reward и длины генерации для анализа и графиков.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rewards import build_messages, make_reward_funcs, verification_db_for  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA GRPO обучение с верифицируемыми наградами")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--init_adapter",
        type=Path,
        default=None,
        help="Опциональный путь к SFT LoRA адаптеру (если не указан — старт от Base модели)",
    )
    parser.add_argument(
        "--reward_mode",
        type=str,
        choices=["exec_only", "full"],
        default="full",
        help="Режим reward: только execution accuracy или полный shaping",
    )
    parser.add_argument("--train_path", type=Path, default=PROJECT_ROOT / "data" / "train.jsonl")
    parser.add_argument("--verification_db_path", type=Path, default=None)
    parser.add_argument("--db_path", type=Path, default=PROJECT_ROOT / "data" / "bank.db")
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--log_path", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_prompt_length", type=int, default=768)
    parser.add_argument("--max_completion_length", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.04, help="Коэффициент KL-штрафа от reference policy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, help="Ограничение числа шагов обучения")
    parser.add_argument("--save_steps", type=int, default=0, help="Интервал сохранения чекпоинтов; 0 отключает")
    parser.add_argument("--resume_from_checkpoint", type=Path, help="Путь к checkpoint-N этого же прогона")
    parser.add_argument("--no_rollout_cache", action="store_true", help="Отключить кэш генерации для диагностики")
    parser.add_argument("--dry_run", action="store_true", help="Быстрый прогон 10 шагов")
    args = parser.parse_args()
    if args.num_generations < 2:
        parser.error("--num_generations должен быть не меньше 2.")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max_steps должен быть положительным.")
    if args.save_steps < 0:
        parser.error("--save_steps должен быть неотрицательным.")
    if args.resume_from_checkpoint is not None and not args.resume_from_checkpoint.is_dir():
        parser.error("Каталог для --resume_from_checkpoint не найден.")
    return args


def load_grpo_records(path: Path, limit: int | None = None) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            records.append(
                {
                    "prompt": build_messages(ex["question"], ex["schema"]),
                    "gold_sql": ex["gold_sql"],
                    "difficulty": ex["difficulty"],
                    "question": ex["question"],
                }
            )
            if limit is not None and len(records) >= limit:
                break
    return records


def normalize_grpo_history(log_history: list[dict]) -> list[dict]:
    """Приводит логи GRPOTrainer к единой схеме для plot_results.py независимо от минорной версии TRL."""
    normalized: list[dict] = []
    for entry in log_history:
        if "step" not in entry:
            continue
        # Ищем метрики reward и длины ответа по известным ключам TRL
        reward = entry.get("reward", entry.get("rewards/mean"))
        if reward is None:
            continue
        comp_len = entry.get(
            "completions/mean_length",
            entry.get("completion_length", entry.get("mean_completion_length")),
        )
        normalized.append(
            {
                "step": int(entry["step"]),
                "loss": entry.get("loss"),
                "reward": float(reward),
                "reward_std": entry.get("reward_std"),
                "format_reward": entry.get("rewards/format_reward/mean", entry.get("rewards/format_reward")),
                "syntax_reward": entry.get("rewards/syntax_reward/mean", entry.get("rewards/syntax_reward")),
                "execution_match_reward": entry.get(
                    "rewards/execution_match_reward/mean",
                    entry.get("rewards/execution_match_reward"),
                ),
                "mean_completion_length": float(comp_len) if comp_len is not None else None,
                "kl": entry.get("kl"),
            }
        )
    return normalized


def enable_cached_rollouts(model) -> None:
    """Запускает generate в eval-режиме и восстанавливает режим для forward/backward."""
    generate = model.generate

    def generate_in_eval_mode(*args, **kwargs):
        was_training = model.training
        model.eval()
        try:
            return generate(*args, **kwargs)
        finally:
            model.train(was_training)

    model.generate = generate_in_eval_mode


def main() -> None:
    args = parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("Для 4-bit QLoRA включите CUDA GPU.")
    set_seed(args.seed)
    verification_db = verification_db_for(args.db_path, args.verification_db_path)
    for path in (args.db_path, verification_db, args.init_adapter):
        if path is not None and not path.exists():
            raise FileNotFoundError(path)

    output_dir = args.output_dir or (PROJECT_ROOT / "artifacts" / f"grpo_{args.reward_mode}")
    log_path = args.log_path or (PROJECT_ROOT / "artifacts" / f"grpo_{args.reward_mode}_log.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Для батчевой генерации в GRPO обязательно выравнивание слева
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)

    if args.init_adapter is not None:
        # Важный нюанс QLoRA: если стартуем с SFT-адаптера, загружаем его как обучаемый,
        # а peft_config в GRPOTrainer передаём None, чтобы не оборачивать PeftModel дважды.
        model = PeftModel.from_pretrained(base_model, str(args.init_adapter), is_trainable=True)
        peft_config = None
    else:
        model = base_model
        peft_config = LoraConfig(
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
    train_ds = Dataset.from_list(load_grpo_records(args.train_path, limit=limit))

    grpo_kwargs: dict = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps if args.max_steps is not None else (10 if args.dry_run else -1),
        "per_device_train_batch_size": 1,
        "generation_batch_size": args.num_generations,
        "max_prompt_length": args.max_prompt_length,
        "remove_unused_columns": False,
        "warmup_ratio": 0.05,
        "gradient_accumulation_steps": args.grad_accum,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "generation_kwargs": {"use_cache": not args.no_rollout_cache},
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "beta": args.beta,
        "fp16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit",
        "logging_steps": 1 if args.dry_run else 5,
        "save_strategy": "steps" if args.save_steps else "no",
        "save_steps": args.save_steps or 500,
        "save_total_limit": 2,
        "report_to": "none",
        "seed": args.seed,
    }
    grpo_config = GRPOConfig(**grpo_kwargs)

    reward_funcs = make_reward_funcs(reward_mode=args.reward_mode, db_path=args.db_path, verification_db_path=verification_db)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=grpo_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    if not args.no_rollout_cache:
        enable_cached_rollouts(trainer.accelerator.unwrap_model(trainer.model))

    print(
        f"Старт LoRA GRPO: mode={args.reward_mode}, init_adapter={args.init_adapter}, "
        f"num_generations={args.num_generations}, max_completion_length={args.max_completion_length}, "
        f"beta={args.beta}, dry_run={args.dry_run}"
    )
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    steps_history = normalize_grpo_history(trainer.state.log_history)
    payload = {
        "reward_mode": args.reward_mode,
        "model_name": args.model_name,
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "beta": args.beta,
        "seed": args.seed,
        "num_generations": args.num_generations,
        "verification_database": verification_db.name if verification_db else None,
        "dry_run": args.dry_run,
        "max_steps": grpo_config.max_steps,
        "rollout_cache": not args.no_rollout_cache,
        "max_completion_length": args.max_completion_length,
        "steps": steps_history,
        "raw_log_history": trainer.state.log_history,
    }
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"LoRA GRPO ({args.reward_mode}) адаптер сохранён в {output_dir}")
    print(f"Логи GRPO сохранены в {log_path}")


if __name__ == "__main__":
    main()
