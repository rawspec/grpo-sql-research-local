"""Run the archived training or evaluation with the prompt used for the GPU report."""

import argparse
from pathlib import Path
import runpy
import sys


def build_chat_example(question: str, schema: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": (
            "Преобразуй вопрос в один запрос SQLite SELECT. "
            "Ответ должен содержать только два блока: <think>короткое пояснение</think> "
            "и <sql>запрос</sql>. Используй только таблицы и поля из схемы."
        )},
        {"role": "user", "content": (
            "Схема SQLite: users(user_id, age). "
            "Вопрос: сколько пользователей не моложе 21 года?"
        )},
        {"role": "assistant", "content": (
            "<think>Считаю пользователей от 21 года.</think>\n"
            "<sql>SELECT COUNT(*) FROM users WHERE age >= 21;</sql>"
        )},
        {"role": "user", "content": f"Схема SQLite:\n{schema.strip()}\n\nВопрос: {question.strip()}"},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("stage", choices=("train_grpo", "evaluate"))
    parser.add_argument("--chat-example", action="store_true")
    args, forwarded = parser.parse_known_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if args.chat_example:
        from src import rewards

        rewards.build_messages = build_chat_example

    sys.argv[1:] = forwarded
    runpy.run_module(f"src.{args.stage}", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
