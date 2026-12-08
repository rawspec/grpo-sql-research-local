"""Быстрые CPU pytest-тесты для проверки БД, датасета, парсера и reward-функций."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.build_sql_dataset import build_datasets  # noqa: E402
from src.evaluate import evaluate_predictions  # noqa: E402
from src.rewards import (  # noqa: E402
    execution_match_reward,
    execute_readonly_sql,
    extract_think_and_sql,
    format_reward,
    is_safe_select_sql,
    make_reward_funcs,
    results_match,
    syntax_reward,
)


@pytest.fixture(scope="session")
def generated_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Генерирует изолированную БД и train/val в tmp_path для чистых воспроизводимых тестов."""
    base_dir = tmp_path_factory.mktemp("sql_env")
    db_path = base_dir / "bank.db"
    train_path = base_dir / "train.jsonl"
    val_path = base_dir / "val.jsonl"
    n_train, n_val = build_datasets(
        db_path=db_path,
        train_path=train_path,
        val_path=val_path,
        train_size=600,
        val_size=100,
        seed=42,
    )
    assert n_train == 600
    assert n_val == 100
    return {"db": db_path, "train": train_path, "val": val_path}


def test_sqlite_schema_and_population(generated_env: dict[str, Path]) -> None:
    conn = sqlite3.connect(generated_env["db"])
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"users", "accounts", "transactions", "subscriptions"}.issubset(tables)

        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 120
        assert conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] > 120
        assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1600
        assert conn.execute("SELECT COUNT(*) FROM subscriptions").fetchone()[0] > 50
    finally:
        conn.close()


def test_dataset_splits_no_leak_and_all_sql_valid(generated_env: dict[str, Path]) -> None:
    def _load(p: Path) -> list[dict]:
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    train_rows = _load(generated_env["train"])
    val_rows = _load(generated_env["val"])
    assert len(train_rows) == 600
    assert len(val_rows) == 100

    train_qs = {r["question"].lower() for r in train_rows}
    val_qs = {r["question"].lower() for r in val_rows}
    assert train_qs.isdisjoint(val_qs), "Обнаружена утечка вопросов между train и val"

    train_sqls = {r["gold_sql"].lower() for r in train_rows}
    val_sqls = {r["gold_sql"].lower() for r in val_rows}
    assert train_sqls.isdisjoint(val_sqls), "Обнаружена утечка SQL между train и val"

    # Все 700 эталонных запросов должны быть безопасными SELECT и выполняться без ошибок
    for row in train_rows + val_rows:
        ok, _, reason = execute_readonly_sql(row["gold_sql"], db_path=generated_env["db"])
        assert ok, f"Эталонный SQL упал ({row['id']}): {reason} | {row['gold_sql']}"

    diffs = {r["difficulty"] for r in val_rows}
    assert diffs == {"easy", "medium", "hard", "expert"}


def test_think_and_sql_parser() -> None:
    good = "<think>Нужна таблица users и фильтр по city.</think>\n<sql>SELECT COUNT(*) FROM users WHERE city = 'Москва'</sql>"
    parsed = extract_think_and_sql(good)
    assert parsed.is_strict_format is True
    assert "users" in (parsed.think or "")
    assert parsed.sql == "SELECT COUNT(*) FROM users WHERE city = 'Москва'"

    # Неверный порядок тегов -> strict format False
    swapped = "<sql>SELECT 1</sql>\n<think>мысль</think>"
    assert extract_think_and_sql(swapped).is_strict_format is False

    # Пустой <think> -> strict format False
    empty_think = "<think>   </think>\n<sql>SELECT 1</sql>"
    assert extract_think_and_sql(empty_think).is_strict_format is False

    # Markdown-блок внутри <sql> -> strict format False, но мягкий парсер извлекает SQL
    fenced = "<think>ok</think>\n<sql>```sql\nSELECT 1\n```</sql>"
    p_fenced = extract_think_and_sql(fenced)
    assert p_fenced.is_strict_format is False
    assert p_fenced.sql == "SELECT 1"

    # Chat-формат TRL ([{'role': 'assistant', 'content': ...}])
    chat_comp = [{"role": "assistant", "content": good}]
    assert extract_think_and_sql(chat_comp).is_strict_format is True


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE users",
        "DELETE FROM accounts WHERE account_id = 1",
        "INSERT INTO users VALUES (999, 'X', 'Москва', 'vip', 30, '2025-01-01')",
        "UPDATE accounts SET balance = 999999",
        "ALTER TABLE users ADD COLUMN hack TEXT",
        "PRAGMA table_info(users)",
        "SELECT * FROM users; DROP TABLE users;",
        "/* comment */ DELETE FROM transactions",
        "SELECT 1 -- harmless\n; DELETE FROM users",
        "",
    ],
)
def test_sql_safety_blocks_dangerous_queries(bad_sql: str, generated_env: dict[str, Path]) -> None:
    safe, _ = is_safe_select_sql(bad_sql)
    assert safe is False
    ok, _, _ = execute_readonly_sql(bad_sql, db_path=generated_env["db"])
    assert ok is False


def test_sql_safety_allows_select_and_cte(generated_env: dict[str, Path]) -> None:
    for sql in [
        "SELECT COUNT(*) FROM users;",
        "WITH vip AS (SELECT user_id FROM users WHERE segment = 'vip') SELECT COUNT(*) FROM vip",
    ]:
        safe, reason = is_safe_select_sql(sql)
        assert safe is True, reason
        ok, rows, _ = execute_readonly_sql(sql, db_path=generated_env["db"])
        assert ok is True
        assert len(rows) == 1


def test_results_match_row_and_column_invariance() -> None:
    # Без ORDER BY: порядок строк и колонок не важен
    gold = [("Москва", 10), ("Казань", 5)]
    pred_swapped = [(5, "Казань"), (10, "Москва")]
    assert results_match(pred_swapped, gold, gold_sql="SELECT city, COUNT(*) FROM users GROUP BY city") is True

    # С ORDER BY: порядок строк обязателен!
    pred_wrong_order = [("Казань", 5), ("Москва", 10)]
    assert (
        results_match(
            pred_wrong_order,
            gold,
            gold_sql="SELECT city, COUNT(*) AS c FROM users GROUP BY city ORDER BY c DESC",
        )
        is False
    )

    # Округление float
    assert results_match([(123.45001,)], [(123.45,)], gold_sql="SELECT AVG(balance) FROM accounts") is True


def test_reward_functions_and_modes(generated_env: dict[str, Path]) -> None:
    db = generated_env["db"]
    gold_sql = "SELECT COUNT(*) FROM users WHERE segment = 'vip'"

    perfect = f"<think>Считаем VIP-клиентов в таблице users.</think>\n<sql>{gold_sql}</sql>"
    broken_format = f"<sql>{gold_sql}</sql>"
    wrong_sql = "<think>Ищу всех клиентов.</think>\n<sql>SELECT COUNT(*) FROM users</sql>"
    syntax_err = "<think>Ошибка имени таблицы.</think>\n<sql>SELECT COUNT(*) FROM non_existent_table</sql>"
    malicious = "<think>Удаляю данные.</think>\n<sql>DROP TABLE users</sql>"

    comps = [perfect, broken_format, wrong_sql, syntax_err, malicious]
    golds = [gold_sql] * len(comps)

    assert format_reward(comps) == [0.2, 0.0, 0.2, 0.2, 0.2]
    assert syntax_reward(comps, db_path=db) == [0.3, 0.3, 0.3, 0.0, 0.0]
    assert execution_match_reward(comps, gold_sql=golds, db_path=db) == [1.0, 1.0, 0.0, 0.0, 0.0]

    full_funcs = make_reward_funcs("full", db_path=db)
    exec_funcs = make_reward_funcs("exec_only", db_path=db)
    assert len(full_funcs) == 3
    assert len(exec_funcs) == 1

    # Суммарный reward в full: perfect=1.5, broken_format=1.3, wrong_sql=0.5, syntax_err=0.2, malicious=0.2
    total_full = [
        sum(fn(completions=[c], gold_sql=[g])[0] for fn in full_funcs)
        for c, g in zip(comps, golds)
    ]
    assert total_full == pytest.approx([1.5, 1.3, 0.5, 0.2, 0.2])


def test_evaluate_predictions_smoke(generated_env: dict[str, Path]) -> None:
    val_rows = [
        json.loads(line)
        for line in generated_env["val"].read_text(encoding="utf-8").splitlines()[:4]
    ]
    # 2 идеальных ответа, 1 с неправильным SQL, 1 с инъекцией
    completions = [
        f"<think>Рассуждение 1.</think>\n<sql>{val_rows[0]['gold_sql']}</sql>",
        f"<think>Рассуждение 2.</think>\n<sql>{val_rows[1]['gold_sql']}</sql>",
        "<think>Угадываю константу.</think>\n<sql>SELECT -999</sql>",
        "<think>Опасный запрос.</think>\n<sql>DELETE FROM users</sql>",
    ]
    metrics, detailed = evaluate_predictions(
        records=val_rows,
        completions=completions,
        completion_token_lens=[25, 30, 15, 14],
        db_path=generated_env["db"],
    )
    assert metrics["num_examples"] == 4
    assert metrics["execution_accuracy"] == 50.0
    assert metrics["valid_sql_rate"] == 75.0
    assert metrics["format_rate"] == 100.0
    assert metrics["failure_counts"]["unsafe_sql"] == 1
    assert metrics["failure_counts"]["wrong_result"] == 1
    assert len(detailed) == 4


def test_packaged_splits_have_disjoint_families_and_references_match() -> None:
    from src.evaluate import load_val
    from src.rewards import DEFAULT_DB_PATH, DEFAULT_VERIFICATION_DB_PATH

    data_dir = DEFAULT_DB_PATH.parent
    train, val = load_val(data_dir / "train.jsonl"), load_val(data_dir / "val.jsonl")
    assert len(train) == 600 and len(val) == 100
    assert {row["sql_family"] for row in train}.isdisjoint(row["sql_family"] for row in val)
    for row in train + val:
        assert execute_readonly_sql(row["gold_sql"], DEFAULT_VERIFICATION_DB_PATH)[0]


def test_multi_db_rejects_accidental_result_match(tmp_path) -> None:
    first, second = tmp_path / "source #1.db", tmp_path / "source #2.db"
    for path, age in ((first, 30), (second, 37)):
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE users(age INTEGER)")
            conn.execute("INSERT INTO users VALUES (?)", (age,))
    comp = ["<think>Средний возраст.</think><sql>SELECT 30</sql>"]
    gold = ["SELECT AVG(age) FROM users"]
    assert execution_match_reward(comp, gold, first) == [1.0]
    assert execution_match_reward(comp, gold, first, second) == [0.0]


def test_sql_limits_and_quoted_literals(generated_env) -> None:
    db = generated_env["db"]
    assert execute_readonly_sql("SELECT 'любой -- текст; /* ... */'", db) == (
        True, [("любой -- текст; /* ... */",)], "ok",
    )
    assert execute_readonly_sql("SELECT user_id FROM users", db, max_rows=10) == (False, [], "row_limit")
    assert not execute_readonly_sql("SELECT user_id FROM users", db, max_vm_steps=2)[0]


def test_load_predictions_matches_by_id(tmp_path) -> None:
    from src.evaluate import load_predictions

    source = tmp_path / "predictions.jsonl"
    source.write_text(
        '{"id": "second", "completion": "B", "completion_tokens": 2}\n'
        '{"id": "first", "completion": "A"}\n', encoding="utf-8",
    )
    assert load_predictions(source, [{"id": "first"}, {"id": "second"}]) == (["A", "B"], [None, 2])
    with pytest.raises(ValueError, match="Отсутствуют"):
        load_predictions(source, [{"id": "other"}])


def test_sft_and_grpo_records_share_prompt_without_gold_answer() -> None:
    from src.evaluate import load_val
    from src.train_grpo import load_grpo_records
    from src.train_sft import format_sft_example

    path = PROJECT_ROOT / "data" / "train.jsonl"
    example = load_val(path, limit=1)[0]
    sft = format_sft_example(example)
    grpo = load_grpo_records(path, limit=1)[0]
    assert sft["prompt"] == grpo["prompt"]
    assert example["gold_sql"] in sft["completion"][0]["content"]
    assert example["gold_sql"] not in str(grpo["prompt"])


def test_markdown_sql_can_score_without_strict_format(generated_env) -> None:
    backticks = chr(96) * 3
    sql = "SELECT COUNT(*) FROM users"
    answer = f"<think>Считаю строки.</think>\n{backticks}sql\n{sql}\n{backticks}"
    assert format_reward([answer]) == [0.0]
    assert syntax_reward([answer], db_path=generated_env["db"]) == [0.3]
    assert execution_match_reward([answer], [sql], generated_env["db"]) == [1.0]
    assert extract_think_and_sql(answer[:-3]).sql is None


def test_rollout_eval_mode_restores_training_flag() -> None:
    from src.train_grpo import enable_cached_rollouts

    class Model:
        training = True

        def eval(self):
            self.training = False

        def train(self, mode):
            self.training = mode

        def generate(self, *, explode=False):
            assert not self.training
            if explode:
                raise RuntimeError("generation failed")
            return [1, 2]

    model = Model()
    enable_cached_rollouts(model)
    assert model.generate() == [1, 2]
    assert model.training
    with pytest.raises(RuntimeError, match="generation failed"):
        model.generate(explode=True)
    assert model.training
    model.eval()
    model.generate()
    assert not model.training
