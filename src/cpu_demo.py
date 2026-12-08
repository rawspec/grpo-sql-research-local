"""Демо оценки без модели: поиск ближайшего train-вопроса и контроль на эталонах."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path

from src.evaluate import load_val, save_evaluation
from src.plot_results import plot_model_comparison
from src.rewards import DEFAULT_DB_PATH, DEFAULT_VERIFICATION_DB_PATH, PROJECT_ROOT


def _vector(question: str) -> dict[str, float]:
    text = " " + " ".join(re.findall(r"\w+", question.casefold())) + " "
    counts = Counter(text[i:i + 3] for i in range(len(text) - 2))
    norm = math.sqrt(sum(count ** 2 for count in counts.values()))
    return {gram: count / norm for gram, count in counts.items()}


def _completion(row: dict) -> str:
    return f"<think>{row['reasoning_trace']}</think>\n<sql>{row['gold_sql']}</sql>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts_dir", type=Path, default=PROJECT_ROOT / "artifacts" / "cpu_demo")
    args = parser.parse_args()

    train = load_val(PROJECT_ROOT / "data" / "train.jsonl")
    val = load_val(PROJECT_ROOT / "data" / "val.jsonl")
    vectors = [_vector(row["question"]) for row in train]
    retrieved = []
    for row in val:
        query = _vector(row["question"])
        index = max(
            range(len(train)),
            key=lambda i: sum(weight * vectors[i].get(gram, 0.0) for gram, weight in query.items()),
        )
        retrieved.append(_completion(train[index]))

    for tag, completions, kind in (
        ("retrieval", retrieved, "train_only_retrieval"),
        ("oracle_check", [_completion(row) for row in val], "reference_answers"),
    ):
        result = save_evaluation(
            args.artifacts_dir, tag, val, completions, [None] * len(val),
            DEFAULT_DB_PATH, DEFAULT_VERIFICATION_DB_PATH, {"kind": kind, "has_tokenizer": False},
        )
        print(f"{tag}: execution accuracy {result['execution_accuracy']:.2f}%, "
              f"valid SQL {result['valid_sql_rate']:.2f}%, формат {result['format_rate']:.2f}%")
    plot_model_comparison(args.artifacts_dir)


if __name__ == "__main__":
    main()
