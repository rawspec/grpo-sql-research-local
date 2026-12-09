"""Построение 2 научных графиков matplotlib по результатам экспериментов.

1) artifacts/training_dynamics.png: динамика reward и средней длины генерации в GRPO (exec_only vs full)
2) artifacts/model_comparison.png: сравнение Base vs LoRA SFT vs GRPO (exec_only) vs GRPO (full)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = PROJECT_ROOT / "artifacts"

MODEL_ORDER = [
    ("previous_0_5b_grpo", "Previous\n(Qwen2.5-0.5B + GRPO)"),
    ("base", "Base\n(Qwen2.5-1.5B)"),
    ("sft", "LoRA SFT"),
    ("grpo_exec_only", "GRPO\n(exec_only)"),
    ("grpo_full", "GRPO\n(from base)"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Построение графиков результатов GRPO")
    parser.add_argument("--artifacts_dir", type=Path, default=DEFAULT_ARTIFACTS)
    return parser.parse_args()


def _moving_average(values: list[float], window: int = 3) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) < window or window <= 1:
        return arr
    kernel = np.ones(window) / window
    # Сглаживание с сохранением длины массива
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_training_dynamics(artifacts_dir: Path) -> Path | None:
    """Строит график динамики reward (в т.ч. execution_match) и длины ответа по шагам."""
    exec_log_path = artifacts_dir / "grpo_exec_only_log.json"
    full_log_path = artifacts_dir / "grpo_full_log.json"

    logs: dict[str, dict[str, Any]] = {}
    if exec_log_path.exists():
        logs["exec_only"] = json.loads(exec_log_path.read_text(encoding="utf-8"))
    if full_log_path.exists():
        logs["full"] = json.loads(full_log_path.read_text(encoding="utf-8"))

    if not logs:
        print("Логи GRPO не найдены — пропускаем training_dynamics.png")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    colors = {"exec_only": "#d95f02", "full": "#1b9e77"}
    labels = {"exec_only": "GRPO (exec_only)", "full": "GRPO (full: format+syntax+exec)"}

    # Панель 1: Reward (общий и execution_match)
    ax = axes[0]
    for mode, payload in logs.items():
        steps_data = payload.get("steps", [])
        if not steps_data:
            continue
        steps = [s["step"] for s in steps_data]
        rewards = [s["reward"] for s in steps_data if s.get("reward") is not None]
        if len(rewards) == len(steps) and steps:
            ax.plot(steps, rewards, alpha=0.25, color=colors[mode])
            ax.plot(
                steps,
                _moving_average(rewards, window=3),
                linewidth=2.2,
                color=colors[mode],
                label=f"{labels[mode]} — total reward",
            )
        exec_r = [
            s["execution_match_reward"]
            for s in steps_data
            if s.get("execution_match_reward") is not None
        ]
        if len(exec_r) == len(steps) and steps and mode == "full":
            ax.plot(
                steps,
                _moving_average(exec_r, window=3),
                linewidth=1.8,
                linestyle="--",
                color="#7570b3",
                label="GRPO (full) — exec_match component",
            )

    ax.set_title("Динамика Reward в процессе GRPO", fontsize=11, fontweight="bold")
    ax.set_xlabel("Шаг обучения (step)")
    ax.set_ylabel("Средний Reward на группу")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5, loc="best")

    # Панель 2: Длина ответа (completion length)
    ax2 = axes[1]
    has_len = False
    for mode, payload in logs.items():
        steps_data = payload.get("steps", [])
        pts = [
            (s["step"], s["mean_completion_length"])
            for s in steps_data
            if s.get("mean_completion_length") is not None
        ]
        if not pts:
            continue
        has_len = True
        xs, ys = zip(*pts)
        ax2.plot(xs, ys, alpha=0.25, color=colors[mode])
        ax2.plot(
            xs,
            _moving_average(list(ys), window=3),
            linewidth=2.2,
            color=colors[mode],
            label=labels[mode],
        )

    ax2.set_title("Динамика длины генерации (токены)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Шаг обучения (step)")
    ax2.set_ylabel("Средняя длина ответа (tokens)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    if has_len:
        ax2.legend(fontsize=8.5, loc="best")

    plt.tight_layout()
    out_path = artifacts_dir / "training_dynamics.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"График сохранён: {out_path}")
    return out_path


def plot_model_comparison(artifacts_dir: Path) -> Path | None:
    """Строит сравнительную диаграмму Base vs SFT vs GRPO (exec_only) vs GRPO (full)."""
    metrics_path = artifacts_dir / "metrics.json"
    if not metrics_path.exists():
        print("Файл metrics.json не найден — пропускаем model_comparison.png")
        return None

    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    fingerprints = {value.get("evaluation_fingerprint") for value in all_metrics.values()}
    if len(fingerprints) > 1:
        raise ValueError("Для сравнения используйте один набор вопросов и одинаковые снимки БД.")
    present = [(key, label) for key, label in MODEL_ORDER if key in all_metrics]
    # Добавляем нестандартные теги, если пользователь оценивал дополнительные чекпоинты
    known_keys = {k for k, _ in MODEL_ORDER}
    for extra_key in all_metrics:
        if extra_key not in known_keys:
            present.append((extra_key, extra_key))

    if not present:
        return None

    labels = [{"retrieval": "Retrieval (train only)", "oracle_check": "Проверка эталонов"}.get(lbl, lbl) for _, lbl in present]
    exec_acc = [all_metrics[k]["execution_accuracy"] for k, _ in present]
    valid_sql = [all_metrics[k]["valid_sql_rate"] for k, _ in present]
    fmt_rate = [all_metrics[k]["format_rate"] for k, _ in present]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=150)
    b1 = ax.bar(x - width, exec_acc, width, label="Execution Accuracy (%)", color="#1b9e77")
    b2 = ax.bar(x, valid_sql, width, label="Valid SQL (%)", color="#386cb0")
    b3 = ax.bar(x + width, fmt_rate, width, label="Format Compliance (%)", color="#fdc086")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_ylabel("Доля верных ответов (%)", fontsize=10)
    ax.set_title(
        "Text-to-SQL · CPU-демо оценки" if "oracle_check" in all_metrics
        else "Text-to-SQL · сравнение моделей на validation",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    plt.tight_layout()
    out_path = artifacts_dir / "model_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"График сохранён: {out_path}")
    return out_path


def main() -> None:
    args = parse_args()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    plot_training_dynamics(args.artifacts_dir)
    plot_model_comparison(args.artifacts_dir)


if __name__ == "__main__":
    main()
