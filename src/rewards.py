"""Верифицируемые reward-функции (RLVR), парсер <think>/<sql> и защита от опасного SQL.

Используется как в GRPOTrainer (режимы 'exec_only' и 'full'), так и в evaluate.py.
Все SQL-запросы выполняются только в режиме SELECT и только через read-only SQLite URI
с ограничением числа инструкций (progress_handler) для защиты от DoS-запросов.
"""

from __future__ import annotations

import itertools
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "bank.db"
DEFAULT_VERIFICATION_DB_PATH = PROJECT_ROOT / "data" / "bank_verification.db"

SYSTEM_PROMPT = (
    "Ты пишешь запросы SQLite. Верни ровно два блока без Markdown. "
    "В <think> напиши одну короткую фразу, максимум 10 слов, без списка. "
    "Затем выведи запрос в <sql>...</sql>. "
    "Обязательно закрой </sql> и закончи ответ."
)

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|REPLACE|TRUNCATE|"
    r"ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|EXEC)\b",
    flags=re.IGNORECASE,
)

# Строгий шаблон: ровно один блок <think>...</think>, затем один блок <sql>...</sql>
STRICT_FORMAT_RE = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*<sql>(?P<sql>.*?)</sql>\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)
LOOSE_SQL_RE = re.compile(r"<sql>(?P<sql>.*?)</sql>", flags=re.DOTALL | re.IGNORECASE)
LOOSE_THINK_RE = re.compile(r"<think>(?P<think>.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
SQL_TOKENS = re.compile(
    r"""(?P<comment>--[^\n]*|/\*[\s\S]*?\*/)|(?P<quoted>'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\])|(?P<word>\w+)|(?P<punct>[^\s])"""
)


@dataclass(frozen=True)
class ParsedCompletion:
    think: str | None
    sql: str | None
    is_strict_format: bool


def build_user_prompt(question: str, schema: str) -> str:
    """Формирует user-промпт со схемой SQLite и русскоязычным вопросом."""
    return (
        f"Схема базы данных SQLite:\n{schema.strip()}\n\n"
        f"Вопрос пользователя:\n{question.strip()}\n\n"
        "Сначала кратко подумай в <think>...</think>, затем выведи только SELECT-запрос в <sql>...</sql>."
    )


def build_messages(question: str, schema: str) -> list[dict[str, str]]:
    """Формирует список chat-сообщений для Qwen2.5-Instruct."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, schema)},
    ]


def _extract_completion_text(completion: Any) -> str:
    """Поддерживает как строковые completion, так и chat-формат TRL ([{'role': ..., 'content': ...}])."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
        return " ".join(str(x) for x in completion)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_think_and_sql(completion: Any) -> ParsedCompletion:
    """Парсит <think>...</think> и <sql>...</sql> из ответа модели.

    is_strict_format=True только если:
    - теги идут в порядке <think> затем <sql> без лишнего текста вокруг;
    - оба блока непустые;
    - внутри <sql> нет markdown-разметки ``` и вложенных дубликатов тегов.
    """
    text = _extract_completion_text(completion)
    m = STRICT_FORMAT_RE.match(text)
    if m:
        think = m.group("think").strip()
        raw_sql = m.group("sql").strip()
        has_nested_tags = bool(re.search(r"</?(?:think|sql)>|```", think + "\n" + raw_sql, re.I))
        if think and raw_sql and not has_nested_tags:
            return ParsedCompletion(think=think, sql=raw_sql, is_strict_format=True)

    # Мягкий фолбэк для диагностики (формат не засчитывается, но SQL можно извлечь для анализа)
    t_match = LOOSE_THINK_RE.search(text)
    s_match = LOOSE_SQL_RE.search(text)
    think = t_match.group("think").strip() if t_match else None
    sql = _strip_code_fences(s_match.group("sql")) if s_match else None
    # Один завершённый Markdown-блок принимается для проверки исполнения.
    if sql is None and text.count('```') == 2:
        block = re.search('```(?:sql(?:ite)?\\b)?\\s*((?:SELECT|WITH)\\b.*?)```', text, re.I | re.S)
        sql = block.group(1).strip() if block else None
    return ParsedCompletion(think=think, sql=sql if sql else None, is_strict_format=False)


def _sql_tokens(sql: str) -> list[str]:
    return [
        (match.group().upper() if match.lastgroup != "quoted" else "LITERAL")
        for match in SQL_TOKENS.finditer(sql)
        if match.lastgroup != "comment"
    ]


def _has_outer_order(sql: str) -> bool:
    tokens = _sql_tokens(sql)
    depth = 0
    for i, token in enumerate(tokens):
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0 and token == "ORDER" and tokens[i + 1:i + 2] == ["BY"]:
            return True
    return False


def is_safe_select_sql(sql: str | None) -> tuple[bool, str]:
    """Быстрая проверка формата. Права чтения дополнительно проверяет SQLite."""
    if not sql or not sql.strip():
        return False, "empty_sql"
    if len(sql) > 20_000 or "\x00" in sql:
        return False, "sql_size_or_encoding"
    tokens = _sql_tokens(sql)
    if tokens and tokens[-1] == ";":
        tokens.pop()
    if not tokens:
        return False, "empty_after_strip"
    if ";" in tokens:
        return False, "multiple_statements"
    if FORBIDDEN_SQL_KEYWORDS.search(" ".join(tokens)):
        return False, "forbidden_keyword"
    if tokens[0] not in {"SELECT", "WITH"}:
        return False, "not_select"
    if "SELECT" not in tokens:
        return False, "with_without_select"
    return True, "ok"


def _readonly_authorizer(action: int, arg1: str | None, arg2: str | None, db: str | None, source: str | None) -> int:
    if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}:
        return sqlite3.SQLITE_OK
    # Для COUNT(*) SQLite может сообщить имя таблицы без колонки и схемы.
    if action == sqlite3.SQLITE_READ and (db == "main" or (db is None and arg2 == "")):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in {
        "load_extension", "readfile", "writefile", "edit",
    }:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute_readonly_sql(
    sql: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    max_vm_steps: int = 100_000,
    max_rows: int = 5_000,
) -> tuple[bool, list[tuple[Any, ...]], str]:
    """Выполняет SELECT с read-only авторизацией и ограничением результата."""
    safe, reason = is_safe_select_sql(sql)
    if not safe:
        return False, [], reason
    if max_vm_steps <= 0 or max_rows <= 0:
        raise ValueError("Лимиты SQLite должны быть положительными.")

    db_uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(db_uri, uri=True, timeout=1.0)) as conn:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100_000)
            conn.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 64)
            conn.set_authorizer(_readonly_authorizer)
            interval = min(1000, max_vm_steps)
            remaining = max_vm_steps

            def check_budget() -> int:
                nonlocal remaining
                remaining -= interval
                return int(remaining <= 0)

            conn.set_progress_handler(check_budget, interval)
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(max_rows + 1)
            if len(rows) > max_rows:
                return False, [], "row_limit"
            return True, rows, "ok"
    except sqlite3.Error as exc:
        return False, [], f"sqlite_error: {exc}"


def _normalize_cell(val: Any) -> Any:
    if val is None:
        return ("none", None)
    if isinstance(val, bool):
        return ("int", int(val))
    if isinstance(val, (int, float)):
        if isinstance(val, int):
            return ("num", val)
        fval = val
        if math.isnan(fval) or math.isinf(fval):
            return ("float_special", str(fval))
        # Единая нормализация чисел: 100 и 100.0, а также округление float до 4 знаков
        rounded = round(fval, 4)
        if rounded == -0.0:
            rounded = 0.0
        return ("num", rounded)
    return ("scalar", val)


def _normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return [tuple(_normalize_cell(c) for c in row) for row in rows]


def results_match(
    pred_rows: list[tuple[Any, ...]],
    gold_rows: list[tuple[Any, ...]],
    gold_sql: str = "",
) -> bool:
    """Сравнивает результаты двух запросов.

    - Если в gold_sql есть ORDER BY, порядок строк должен совпадать.
    - Иначе сравнение устойчиво к порядку строк (multiset).
    - Устойчиво к перестановке колонок (до 6 колонок) при сохранении согласованности по всем строкам.
    """
    if len(pred_rows) != len(gold_rows):
        return False
    if len(gold_rows) == 0:
        return True

    n_cols_gold = len(gold_rows[0])
    n_cols_pred = len(pred_rows[0])
    if n_cols_pred != n_cols_gold:
        return False

    norm_pred = _normalize_rows(pred_rows)
    norm_gold = _normalize_rows(gold_rows)
    order_sensitive = _has_outer_order(gold_sql)

    def _rows_equal(rows_a: list[tuple[Any, ...]], rows_b: list[tuple[Any, ...]]) -> bool:
        if order_sensitive:
            return rows_a == rows_b
        return Counter(rows_a) == Counter(rows_b)

    if _rows_equal(norm_pred, norm_gold):
        return True

    # Проверка устойчивости к порядку колонок (например, SELECT cnt, city вместо SELECT city, cnt)
    if 1 < n_cols_gold <= 6:
        for perm in itertools.permutations(range(n_cols_gold)):
            if perm == tuple(range(n_cols_gold)):
                continue
            permuted_pred = [tuple(row[i] for i in perm) for row in norm_pred]
            if _rows_equal(permuted_pred, norm_gold):
                return True

    return False


# --- Верифицируемые reward-функции в формате trl.GRPOTrainer ---


def format_reward(completions: list[Any], **kwargs: Any) -> list[float]:
    """+0.2 за строго корректные теги <think>...</think> и <sql>...</sql>."""
    rewards: list[float] = []
    for comp in completions:
        parsed = extract_think_and_sql(comp)
        rewards.append(0.2 if parsed.is_strict_format else 0.0)
    return rewards


def syntax_reward(
    completions: list[Any],
    db_path: Path | str = DEFAULT_DB_PATH,
    **kwargs: Any,
) -> list[float]:
    """+0.3 если извлечённый SQL — безопасный SELECT и выполняется в SQLite без ошибки."""
    rewards: list[float] = []
    for comp in completions:
        parsed = extract_think_and_sql(comp)
        if not parsed.sql:
            rewards.append(0.0)
            continue
        ok, _, _ = execute_readonly_sql(parsed.sql, db_path=db_path)
        rewards.append(0.3 if ok else 0.0)
    return rewards


def verification_db_for(db_path: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    if db_path.resolve() == DEFAULT_DB_PATH.resolve():
        return DEFAULT_VERIFICATION_DB_PATH
    return None


def check_execution(
    pred_sql: str,
    gold_sql: str,
    db_paths: tuple[Path | str, ...],
    gold_cache: dict,
) -> tuple[bool, bool, str]:
    """Проверяет выполнение отдельно от совпадения результатов на всех БД."""
    matched = True
    for db_path in db_paths:
        cache_key = (db_path, gold_sql)
        if cache_key not in gold_cache:
            ok, rows, reason = execute_readonly_sql(gold_sql, db_path)
            if not ok:
                raise ValueError(f"Эталонный SQL не выполнился в {db_path}: {reason}")
            gold_cache[cache_key] = rows
        ok, rows, reason = execute_readonly_sql(pred_sql, db_path)
        if not ok:
            return False, False, reason
        matched &= results_match(rows, gold_cache[cache_key], gold_sql)
    return True, matched, "ok" if matched else "wrong_result"


def execution_match_reward(
    completions: list[Any],
    gold_sql: list[str],
    db_path: Path | str = DEFAULT_DB_PATH,
    verification_db_path: Path | str | None = None,
    **kwargs: Any,
) -> list[float]:
    """Начисляет +1.0 за совпадение результатов на каждой заданной БД."""
    db_paths = (db_path, verification_db_path) if verification_db_path is not None else (db_path,)
    gold_cache: dict = {}
    rewards = []
    for comp, reference in zip(completions, gold_sql, strict=True):
        parsed = extract_think_and_sql(comp)
        matched = bool(parsed.sql and check_execution(parsed.sql, reference, db_paths, gold_cache)[1])
        rewards.append(float(matched))
    return rewards


def make_reward_funcs(
    reward_mode: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    verification_db_path: Path | str | None = None,
) -> list[Callable[..., list[float]]]:
    """Возвращает список reward-функций для GRPOTrainer по режиму ('exec_only' | 'full')."""
    if reward_mode not in {"exec_only", "full"}:
        raise ValueError(f"Неизвестный reward_mode: {reward_mode}. Ожидается 'exec_only' или 'full'.")

    def _syntax_fn(completions: list[Any], **kwargs: Any) -> list[float]:
        return syntax_reward(completions=completions, db_path=db_path, **kwargs)

    _syntax_fn.__name__ = "syntax_reward"

    def _exec_fn(completions: list[Any], gold_sql: list[str], **kwargs: Any) -> list[float]:
        return execution_match_reward(
            completions=completions, gold_sql=gold_sql, db_path=db_path,
            verification_db_path=verification_db_path, **kwargs
        )

    _exec_fn.__name__ = "execution_match_reward"

    if reward_mode == "exec_only":
        # Абляция: только разреженная награда за точное совпадение результата (+1.0)
        return [_exec_fn]

    # Полный режим: плотный reward shaping (0.2 формат + 0.3 синтаксис + 1.0 результат = 1.5)
    return [format_reward, _syntax_fn, _exec_fn]
