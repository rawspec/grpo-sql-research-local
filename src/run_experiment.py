"""Запускает Base, SFT и два GRPO-режима с одинаковой оценкой."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from src.rewards import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--artifacts_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="10 шагов обучения и до 10 вопросов оценки")
    args = parser.parse_args()

    if args.artifacts_dir is None:
        root = PROJECT_ROOT / "artifacts"
        root.mkdir(exist_ok=True)
        mode = "gpu_smoke" if args.dry_run else "gpu_full"
        artifacts = Path(tempfile.mkdtemp(prefix=f"{mode}_", dir=root))
    else:
        artifacts = args.artifacts_dir.resolve()
        if artifacts.is_dir() and any(artifacts.iterdir()):
            parser.error("Укажите пустой каталог для нового эксперимента.")
        artifacts.mkdir(parents=True, exist_ok=True)

    print(f"Артефакты эксперимента: {artifacts}", flush=True)
    flags = ["--dry_run"] if args.dry_run else []
    model_flags = ["--model_name", args.model_name, *flags]
    train_flags = [*model_flags, "--seed", str(args.seed)]

    def run(module: str, *options: str) -> None:
        subprocess.run([sys.executable, "-m", module, *options], cwd=PROJECT_ROOT, check=True)

    def evaluate(tag: str, *adapter: str) -> None:
        run("src.evaluate", *model_flags, "--model_tag", tag, "--artifacts_dir", str(artifacts), *adapter)

    evaluate("base")
    sft = str(artifacts / "sft_lora")
    run("src.train_sft", *train_flags, "--output_dir", sft, "--log_path", str(artifacts / "sft_train_log.json"))
    evaluate("sft", "--adapter_path", sft)
    for mode in ("exec_only", "full"):
        tag = f"grpo_{mode}"
        adapter = str(artifacts / tag)
        run(
            "src.train_grpo", *train_flags, "--reward_mode", mode,
            "--output_dir", adapter, "--log_path", str(artifacts / f"{tag}_log.json"),
        )
        evaluate(tag, "--adapter_path", adapter)
    run("src.plot_results", "--artifacts_dir", str(artifacts))


if __name__ == "__main__":
    main()
