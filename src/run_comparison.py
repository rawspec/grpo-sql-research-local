"""Run paired Base, SFT and GRPO evaluations and publish compact results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from src.rewards import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--artifacts_dir", type=Path, default=PROJECT_ROOT / "artifacts" / "qwen2.5-1.5b-comparison")
    parser.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "results" / "qwen2.5-1.5b-comparison")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--sft_epochs", type=int, default=2)
    parser.add_argument("--grpo_steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grpo_init", choices=("base", "sft"), default="base")
    parser.add_argument("--sft_adapter", type=Path, help="Use a saved SFT adapter instead of training it")
    parser.add_argument("--resume", action="store_true", help="Reuse completed Base/SFT evaluations in artifacts_dir")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    args = parse_args()
    if args.max_samples < 1 or args.sft_epochs < 1 or args.grpo_steps < 1:
        raise SystemExit("max_samples, sft_epochs и grpo_steps должны быть положительными")
    artifacts = args.artifacts_dir.resolve()
    results = args.results_dir.resolve()
    if artifacts.exists() and any(artifacts.iterdir()) and not args.resume:
        raise SystemExit(f"Каталог артефактов уже занят: {artifacts}")
    artifacts.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    def run(module: str, *options: str) -> None:
        subprocess.run([sys.executable, "-m", module, *options], cwd=PROJECT_ROOT, check=True, env=os.environ.copy())

    model_flags = ["--model_name", args.model_name]
    eval_flags = [*model_flags, "--max_samples", str(args.max_samples), "--batch_size", "8", "--max_new_tokens", "256", "--artifacts_dir", str(artifacts)]
    seed_flags = ["--seed", str(args.seed)]

    print(f"Сравнение: {args.model_name}; validation={args.max_samples}; SFT={args.sft_epochs} epochs; GRPO={args.grpo_steps} steps from {args.grpo_init}", flush=True)
    metrics_path = artifacts / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    if "base" not in metrics:
        run("src.evaluate", *eval_flags, "--model_tag", "base")

    sft = args.sft_adapter.resolve() if args.sft_adapter else artifacts / "sft_lora"
    if not sft.exists():
        run(
            "src.train_sft", *model_flags, *seed_flags,
            "--epochs", str(args.sft_epochs), "--batch_size", "1", "--grad_accum", "8",
            "--output_dir", str(sft), "--log_path", str(artifacts / "sft_train_log.json"),
        )
    if "sft" not in metrics:
        run("src.evaluate", *eval_flags, "--model_tag", "sft", "--adapter_path", str(sft))

    grpo = artifacts / "grpo_full"
    grpo_flags = [*model_flags, *seed_flags, "--reward_mode", "full", "--max_steps", str(args.grpo_steps),
                  "--num_generations", "2", "--grad_accum", "2", "--max_completion_length", "256",
                  "--output_dir", str(grpo), "--log_path", str(artifacts / "grpo_full_log.json")]
    if args.grpo_init == "sft":
        grpo_flags.extend(["--init_adapter", str(sft)])
    run("src.train_grpo", *grpo_flags)
    run("src.evaluate", *eval_flags, "--model_tag", "grpo_full", "--adapter_path", str(grpo))

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    previous_path = PROJECT_ROOT / "results" / "long" / "evaluation" / "metrics.json"
    if previous_path.exists():
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        metrics["previous_0_5b_grpo"] = previous.get("grpo_full", previous)
    for entry in metrics.values():
        adapter_path = entry.get("adapter_path")
        if adapter_path:
            path = Path(adapter_path)
            try:
                entry["adapter_path"] = path.resolve().relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                entry["adapter_path"] = path.name
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    run("src.plot_results", "--artifacts_dir", str(artifacts))

    for name in ("training_dynamics.png", "model_comparison.png", "sft_train_log.json", "grpo_full_log.json"):
        source = artifacts / name
        if source.exists():
            shutil.copy2(source, results / name)
    for source in artifacts.glob("predictions_*.jsonl"):
        shutil.copy2(source, results / source.name)

    metrics = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    fingerprints = {entry.get("evaluation_fingerprint") for entry in metrics.values()}
    if len(fingerprints) != 1:
        raise RuntimeError("Оценки используют разные validation fingerprints")
    tags = tuple(tag for tag in ("previous_0_5b_grpo", "base", "sft", "grpo_full") if tag in metrics)
    lines = [
        "# Qwen2.5-1.5B: Base vs SFT vs GRPO",
        "",
        f"Модель: `{args.model_name}` · одинаковые {args.max_samples} отложенных вопросов · seed {args.seed}.",
        f"SFT: {args.sft_epochs} эпохи на train; GRPO full: {args.grpo_steps} шагов, запуск с {args.grpo_init}.",
        "",
        "| Этап | Точное совпадение SQL (%) | Исполнимый SQL (%) | Формат (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    labels = {
        "previous_0_5b_grpo": "Previous 0.5B + GRPO",
        "base": "1.5B Base",
        "sft": "1.5B SFT",
        "grpo_full": f"1.5B GRPO from {args.grpo_init}",
    }
    for tag in tags:
        entry = metrics[tag]
        lines.append(f"| {labels[tag]} | {entry['execution_accuracy']:.1f} | {entry['valid_sql_rate']:.1f} | {entry['format_rate']:.1f} |")
    base, final = metrics["base"], metrics["grpo_full"]
    lines.extend([
        "",
        f"Изменение Base → GRPO: execution accuracy {final['execution_accuracy'] - base['execution_accuracy']:+.1f} п.п.; "
        f"valid SQL {final['valid_sql_rate'] - base['valid_sql_rate']:+.1f} п.п.; "
        f"format {final['format_rate'] - base['format_rate']:+.1f} п.п.",
        "",
        "Предыдущий 0.5B результат взят из `results/long/evaluation/metrics.json`. Там использовался few-shot prompt; новый запуск использует общий system/user prompt, поэтому прежний результат дан как ориентир, а этапы нового запуска сравниваются напрямую.",
        "",
        "![Сравнение этапов](model_comparison.png)",
        "",
        "![Динамика обучения](training_dynamics.png)",
        "",
        "Ответы на каждый validation-вопрос и логи обучения лежат рядом. Адаптеры остаются локальными и не входят в опубликованные результаты. Метрики — доли на малой фиксированной выборке, не оценка качества для произвольных баз данных.",
    ])
    (results / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (results / "run-config.json").write_text(json.dumps({
        "model_name": args.model_name,
        "seed": args.seed,
        "validation_examples": args.max_samples,
        "sft_epochs": args.sft_epochs,
        "grpo_steps": args.grpo_steps,
        "grpo_init": args.grpo_init,
        "sft_adapter": "not included (local artifact)",
        "adapter_weights_included": False,
        "evaluation_fingerprints": sorted(fingerprints),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    public_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for entry in public_metrics.values():
        if entry.get("adapter_path"):
            entry["adapter_path"] = "not included (local artifact)"
    (results / "metrics.json").write_text(json.dumps(public_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Готовый отчёт: {results / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
