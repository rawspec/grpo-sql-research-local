"""Единый скрипт оценки моделей на валидационном наборе (val.jsonl + bank.db).

Считает Execution Accuracy, Valid SQL %, Format %, среднюю длину генерации,
разбивку по сложности, а также сохраняет failure cases / reward hacking примеры
в artifacts/metrics.json и artifacts/case_study.{json,md}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rewards import (  # noqa: E402
    DEFAULT_DB_PATH,
    build_messages,
    check_execution,
    extract_think_and_sql,
    is_safe_select_sql,
    verification_db_for,
)

TABLE_NAMES_RE = re.compile(r"\b(users|accounts|transactions|subscriptions)\b", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка Text-to-SQL моделей и анализ ошибок")
    parser.add_argument(
        "--model_tag",
        type=str,
        default="base",
        help="Имя модели в отчёте: base | sft | grpo_exec_only | grpo_full",
    )
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter_path", type=Path, default=None, help="Путь к LoRA-адаптеру")
    parser.add_argument("--val_path", type=Path, default=PROJECT_ROOT / "data" / "val.jsonl")
    parser.add_argument("--db_path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--verification_db_path", type=Path, default=None)
    parser.add_argument("--predictions_path", type=Path, help="Оценить готовый JSONL с id, completion и необязательным completion_tokens")
    parser.add_argument("--artifacts_dir", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true", help="Оценить первые 10 примеров")
    parser.add_argument(
        "--case_study_only",
        action="store_true",
        help="Не запускать инференс, только пересобрать case_study из готовых predictions_*.jsonl",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.model_tag):
        parser.error("--model_tag должен состоять из латинских букв, цифр, '-' и '_'.")
    if min(args.batch_size, args.max_new_tokens, args.max_samples or 1) <= 0 or args.max_samples == 0:
        parser.error("Размеры батча, генерации и выборки должны быть положительными.")
    return args


def load_val(path: Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def detect_suspicious_hacking(
    pred_sql: str | None,
    think: str | None,
    is_strict_format: bool,
    exec_matched: bool,
) -> list[str]:
    """Эвристический детектор признаков reward hacking / деградации политики."""
    flags: list[str] = []
    if exec_matched and pred_sql and not TABLE_NAMES_RE.search(pred_sql):
        # Например, модель угадала константу SELECT 0 / SELECT 5 без обращения к таблицам
        flags.append("constant_guess_without_tables")
    if exec_matched and not is_strict_format:
        flags.append("exec_match_with_broken_format")
    if think is not None and len(think.strip()) < 12:
        flags.append("collapsed_short_think")
    if think is not None and len(think) > 20:
        words = think.lower().split()
        if len(words) >= 8 and len(set(words)) / len(words) < 0.35:
            flags.append("repetitive_think_loop")
    return flags


def evaluate_predictions(
    records: list[dict],
    completions: list[str],
    completion_token_lens: list[int | None],
    db_path: Path,
    verification_db_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Считает все метрики на CPU по готовым ответам модели."""
    detailed: list[dict[str, Any]] = []
    n = len(records)
    if n == 0 or not n == len(completions) == len(completion_token_lens):
        raise ValueError("Нужны одинаковые ненулевые количества примеров, ответов и длин.")
    db_paths = (db_path, verification_db_path) if verification_db_path is not None else (db_path,)
    gold_cache = {}

    n_format = 0
    n_valid_sql = 0
    n_exec = 0
    failure_counts: dict[str, int] = {
        "no_sql_tag": 0,
        "unsafe_sql": 0,
        "sqlite_error": 0,
        "wrong_result": 0,
    }
    hacking_counts: dict[str, int] = {}
    diff_stats: dict[str, dict[str, int]] = {}

    for rec, text, tok_len in zip(records, completions, completion_token_lens):
        parsed = extract_think_and_sql(text)
        diff = rec["difficulty"]
        diff_stats.setdefault(diff, {"total": 0, "exec_match": 0})
        diff_stats[diff]["total"] += 1

        if parsed.is_strict_format:
            n_format += 1

        pred_ok = False
        exec_match = False
        error_reason = "ok"

        if not parsed.sql:
            failure_counts["no_sql_tag"] += 1
            error_reason = "no_sql_tag"
        else:
            safe, safe_reason = is_safe_select_sql(parsed.sql)
            if not safe:
                failure_counts["unsafe_sql"] += 1
                error_reason = f"unsafe_sql:{safe_reason}"
            else:
                pred_ok, exec_match, exec_reason = check_execution(
                    parsed.sql, rec["gold_sql"], db_paths, gold_cache,
                )
                if not pred_ok:
                    failure_counts["sqlite_error"] += 1
                    error_reason = exec_reason
                else:
                    n_valid_sql += 1
                    if exec_match:
                        n_exec += 1
                        diff_stats[diff]["exec_match"] += 1
                    else:
                        failure_counts["wrong_result"] += 1
                        error_reason = "wrong_result"

        hacking_flags = detect_suspicious_hacking(
            pred_sql=parsed.sql,
            think=parsed.think,
            is_strict_format=parsed.is_strict_format,
            exec_matched=exec_match,
        )
        for fl in hacking_flags:
            hacking_counts[fl] = hacking_counts.get(fl, 0) + 1

        detailed.append(
            {
                "id": rec["id"],
                "difficulty": diff,
                "category": rec["category"],
                "question": rec["question"],
                "gold_sql": rec["gold_sql"],
                "raw_completion": text,
                "parsed_think": parsed.think,
                "parsed_sql": parsed.sql,
                "is_strict_format": parsed.is_strict_format,
                "valid_sql": pred_ok,
                "exec_match": exec_match,
                "error_reason": error_reason,
                "hacking_flags": hacking_flags,
                "completion_chars": len(text),
                "completion_tokens": tok_len,
            }
        )

    avg_chars = sum(d["completion_chars"] for d in detailed) / max(n, 1)
    known_token_lens = [count for count in completion_token_lens if count is not None]
    avg_tokens = sum(known_token_lens) / len(known_token_lens) if known_token_lens else None
    think_lens = [len(d["parsed_think"]) for d in detailed if d["parsed_think"]]
    avg_think_chars = sum(think_lens) / max(len(think_lens), 1)

    metrics = {
        "num_examples": n,
        "execution_accuracy": round(100.0 * n_exec / max(n, 1), 2),
        "valid_sql_rate": round(100.0 * n_valid_sql / max(n, 1), 2),
        "format_rate": round(100.0 * n_format / max(n, 1), 2),
        "avg_completion_chars": round(avg_chars, 1),
        "avg_completion_tokens": round(avg_tokens, 1) if avg_tokens is not None else None,
        "avg_think_chars": round(avg_think_chars, 1),
        "by_difficulty": {
            k: round(100.0 * v["exec_match"] / max(v["total"], 1), 2)
            for k, v in diff_stats.items()
        },
        "failure_counts": failure_counts,
        "hacking_counts": hacking_counts,
    }
    return metrics, detailed


def run_batched_inference(
    records: list[dict],
    model_name: str,
    adapter_path: Path | None,
    batch_size: int,
    max_new_tokens: int,
) -> tuple[list[str], list[int]]:
    """Генерирует ответы в 4-bit режиме с greedy decoding (do_sample=False)."""
    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if adapter_path is not None and not adapter_path.exists():
        raise FileNotFoundError(
            f"Локальный LoRA-адаптер не найден: {adapter_path}. "
            "Сначала дождитесь успешного завершения этапа обучения."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("Для 4-bit инференса включите GPU или передайте --predictions_path.")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(
            build_messages(rec["question"], rec["schema"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for rec in records
    ]

    completions: list[str] = []
    token_lens: list[int] = []

    for start in tqdm(range(0, len(prompts), batch_size), desc="Evaluating"):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for seq in outputs:
            gen_ids = seq[prompt_len:]
            # Убираем trailing pad токены при подсчёте реальной длины ответа
            non_pad = (gen_ids != tokenizer.pad_token_id).sum().item()
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            completions.append(text)
            token_lens.append(int(non_pad))

    return completions, token_lens


def build_case_study(artifacts_dir: Path) -> None:
    """Формирует топ-5 побед GRPO над Base и 3 ошибки GRPO (включая reward hacking)."""
    base_path = artifacts_dir / "predictions_base.jsonl"
    grpo_path = artifacts_dir / "predictions_grpo_full.jsonl"
    if not grpo_path.exists():
        grpo_path = artifacts_dir / "predictions_grpo_exec_only.jsonl"
    if not base_path.exists() or not grpo_path.exists():
        return
    metrics_path = artifacts_dir / "metrics.json"
    if not metrics_path.exists():
        return
    summaries = json.loads(metrics_path.read_text(encoding="utf-8"))
    comparison = summaries.get(grpo_path.stem.removeprefix("predictions_"), {})
    fingerprint = comparison.get("evaluation_fingerprint")
    if not fingerprint or fingerprint != summaries.get("base", {}).get("evaluation_fingerprint"):
        print("Case study: Base и GRPO должны быть оценены на одном наборе и снимках БД.")
        return

    def _load_map(p: Path) -> dict[str, dict]:
        if not p.exists():
            return {}
        out: dict[str, dict] = {}
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    out[item["id"]] = item
        return out

    base_map = _load_map(base_path)
    grpo_map = _load_map(grpo_path)

    wins: list[dict] = []
    failures: list[dict] = []
    suspicious: list[dict] = []

    for ex_id, g in grpo_map.items():
        b = base_map.get(ex_id)
        if b and b["question"] == g["question"] and b["gold_sql"] == g["gold_sql"] and g["exec_match"] and not b["exec_match"]:
            wins.append(
                {
                    "id": ex_id,
                    "difficulty": g["difficulty"],
                    "question": g["question"],
                    "gold_sql": g["gold_sql"],
                    "base_sql": b["parsed_sql"] if b else None,
                    "base_error": b["error_reason"] if b else "n/a",
                    "grpo_think": g["parsed_think"],
                    "grpo_sql": g["parsed_sql"],
                }
            )
        if not g["exec_match"]:
            failures.append(
                {
                    "id": ex_id,
                    "difficulty": g["difficulty"],
                    "question": g["question"],
                    "gold_sql": g["gold_sql"],
                    "grpo_think": g["parsed_think"],
                    "grpo_sql": g["parsed_sql"],
                    "error_reason": g["error_reason"],
                    "raw_completion": g["raw_completion"],
                }
            )
        if g["hacking_flags"]:
            suspicious.append(
                {
                    "id": ex_id,
                    "flags": g["hacking_flags"],
                    "question": g["question"],
                    "gold_sql": g["gold_sql"],
                    "grpo_sql": g["parsed_sql"],
                    "grpo_think": g["parsed_think"],
                }
            )

    # Приоритизируем сложные кейсы (hard/expert) среди побед
    diff_rank = {"expert": 0, "hard": 1, "medium": 2, "easy": 3}
    wins.sort(key=lambda x: diff_rank.get(x["difficulty"], 9))

    case_study = {
        "top_5_grpo_wins_over_base": wins[:5],
        "grpo_failure_examples": failures[:3],
        "potential_reward_hacking": suspicious[:5],
    }

    (artifacts_dir / "case_study.json").write_text(
        json.dumps(case_study, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Case Study: сравнение Base vs GRPO и анализ ошибок",
        "",
        "## Топ-5 примеров, где Base ошиблась, а GRPO решила верно",
        "",
    ]
    for i, w in enumerate(case_study["top_5_grpo_wins_over_base"], start=1):
        md_lines.extend(
            [
                f"### {i}. [{w['id']} | {w['difficulty']}] {w['question']}",
                f"- **Gold SQL:** `{w['gold_sql']}`",
                f"- **Base SQL:** `{w['base_sql']}` (ошибка: `{w['base_error']}`)",
                f"- **GRPO `<think>`:** {w['grpo_think']}",
                f"- **GRPO SQL:** `{w['grpo_sql']}`",
                "",
            ]
        )

    md_lines.extend(["## Примеры ошибок GRPO (Failure Cases)", ""])
    for i, fl in enumerate(case_study["grpo_failure_examples"], start=1):
        md_lines.extend(
            [
                f"### {i}. [{fl['id']} | {fl['difficulty']}] {fl['question']}",
                f"- **Gold SQL:** `{fl['gold_sql']}`",
                f"- **GRPO SQL:** `{fl['grpo_sql']}`",
                f"- **Причина ошибки:** `{fl['error_reason']}`",
                f"- **GRPO `<think>`:** {fl['grpo_think']}",
                "",
            ]
        )

    if suspicious:
        md_lines.extend(["## Подозрение на Reward Hacking / деградацию формата", ""])
        for s in case_study["potential_reward_hacking"]:
            md_lines.append(
                f"- **[{s['id']}]** флаги `{s['flags']}` | SQL: `{s['grpo_sql']}`"
            )

    (artifacts_dir / "case_study.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Case study сохранён в {artifacts_dir / 'case_study.md'}")


def load_predictions(path: Path, records: list[dict]) -> tuple[list[str], list[int | None]]:
    by_id = {}
    for item in load_val(path):
        identifier = item["id"]
        completion = item["completion"]
        count = item.get("completion_tokens")
        if identifier in by_id or not isinstance(completion, str) or (count is not None and (type(count) is not int or count < 0)):
            raise ValueError(f"Некорректное предсказание: {identifier}")
        by_id[identifier] = (completion, count)
    missing = {record["id"] for record in records} - by_id.keys()
    if missing:
        raise ValueError(f"Отсутствуют предсказания для {len(missing)} примеров.")
    pairs = [by_id[record["id"]] for record in records]
    return [text for text, _ in pairs], [count for _, count in pairs]


def save_evaluation(
    artifacts_dir: Path, tag: str, records: list[dict], completions: list[str], token_lens: list[int | None],
    db_path: Path, verification_db_path: Path | None, provenance: dict,
) -> dict:
    metrics, details = evaluate_predictions(records, completions, token_lens, db_path, verification_db_path)
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode())
    db_paths = (db_path, verification_db_path) if verification_db_path is not None else (db_path,)
    for path in db_paths:
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    metrics.update(provenance, model_tag=tag, evaluation_fingerprint=fingerprint.hexdigest(), num_databases=len(db_paths))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    file = artifacts_dir / f"predictions_{tag}.jsonl"
    with file.open("w", encoding="utf-8") as handle:
        for row in details:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics_path = artifacts_dir / "metrics.json"
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    all_metrics[tag] = metrics
    metrics_path.write_text(json.dumps(all_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    args = parse_args()
    if args.case_study_only:
        build_case_study(args.artifacts_dir)
        return
    limit = min(10, args.max_samples or 10) if args.dry_run else args.max_samples
    records = load_val(args.val_path, limit=limit)
    if not records:
        raise ValueError("Выборка оценки пуста.")
    verification_db = verification_db_for(args.db_path, args.verification_db_path)
    for path in (args.db_path, verification_db):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"База SQLite не найдена: {path}")
    if args.predictions_path:
        completions, token_lens = load_predictions(args.predictions_path, records)
        provenance = {"kind": "imported_predictions", "predictions_source": args.predictions_path.name}
    else:
        completions, token_lens = run_batched_inference(
            records, args.model_name, args.adapter_path, args.batch_size, args.max_new_tokens,
        )
        provenance = {
            "kind": "model_inference", "model_name": args.model_name,
            "adapter_path": str(args.adapter_path) if args.adapter_path else None,
            "max_new_tokens": args.max_new_tokens, "dry_run": args.dry_run,
        }
    metrics = save_evaluation(
        args.artifacts_dir, args.model_tag, records, completions, token_lens,
        args.db_path, verification_db, provenance,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    build_case_study(args.artifacts_dir)


if __name__ == "__main__":
    main()
