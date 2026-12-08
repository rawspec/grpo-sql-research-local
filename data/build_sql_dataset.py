"""Детерминированный генератор SQLite БД и русскоязычного Text-to-SQL датасета.

Создаёт банковско-продуктовую БД (users, accounts, transactions, subscriptions)
и 700 валидированных пар (600 train / 100 val): русский вопрос -> эталонный SQL
+ краткий reasoning_trace для инициализации формата <think>...</think> в SFT.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "bank.db"
DEFAULT_TRAIN_PATH = DATA_DIR / "train.jsonl"
DEFAULT_VAL_PATH = DATA_DIR / "val.jsonl"
DEFAULT_VERIFICATION_DB_PATH = DATA_DIR / "bank_verification.db"
DEFAULT_SCHEMA_PATH = DATA_DIR / "schema.sql"

SEED = 42

SCHEMA_SQL = """
CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    city TEXT NOT NULL,
    segment TEXT NOT NULL,       -- 'mass', 'prime', 'vip'
    age INTEGER NOT NULL,
    registered_at TEXT NOT NULL  -- 'YYYY-MM-DD'
);

CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    account_type TEXT NOT NULL,  -- 'debit', 'credit', 'savings'
    currency TEXT NOT NULL,      -- 'RUB', 'USD', 'EUR', 'CNY'
    balance REAL NOT NULL,
    status TEXT NOT NULL,        -- 'active', 'frozen', 'closed'
    opened_at TEXT NOT NULL,     -- 'YYYY-MM-DD'
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE transactions (
    tx_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    tx_type TEXT NOT NULL,       -- 'payment', 'transfer', 'cashback', 'deposit', 'withdrawal'
    category TEXT NOT NULL,      -- 'supermarkets', 'restaurants', 'transport', 'electronics', 'travel', 'utilities', 'salary', 'p2p'
    amount REAL NOT NULL,
    status TEXT NOT NULL,        -- 'completed', 'pending', 'declined'
    tx_date TEXT NOT NULL,       -- 'YYYY-MM-DD'
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

CREATE TABLE subscriptions (
    sub_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    product_name TEXT NOT NULL,  -- 'Prime', 'Music', 'Cinema', 'Cloud', 'Insurance', 'Delivery'
    monthly_price REAL NOT NULL,
    status TEXT NOT NULL,        -- 'active', 'cancelled', 'paused'
    started_at TEXT NOT NULL,    -- 'YYYY-MM-DD'
    auto_renew INTEGER NOT NULL, -- 1 или 0
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);
""".strip()

CITIES = [
    "Москва",
    "Санкт-Петербург",
    "Казань",
    "Екатеринбург",
    "Новосибирск",
    "Нижний Новгород",
    "Краснодар",
    "Самара",
]
SEGMENTS = ["mass", "prime", "vip"]
ACCOUNT_TYPES = ["debit", "credit", "savings"]
CURRENCIES = ["RUB", "USD", "EUR", "CNY"]
ACCOUNT_STATUSES = ["active", "frozen", "closed"]
TX_TYPES = ["payment", "transfer", "cashback", "deposit", "withdrawal"]
TX_CATEGORIES = [
    "supermarkets",
    "restaurants",
    "transport",
    "electronics",
    "travel",
    "utilities",
    "salary",
    "p2p",
]
TX_STATUSES = ["completed", "pending", "declined"]
PRODUCTS = {
    "Prime": 299.0,
    "Music": 199.0,
    "Cinema": 399.0,
    "Cloud": 149.0,
    "Insurance": 890.0,
    "Delivery": 249.0,
}
SUB_STATUSES = ["active", "cancelled", "paused"]

FIRST_NAMES_M = [
    "Алексей", "Дмитрий", "Иван", "Сергей", "Михаил",
    "Андрей", "Артём", "Максим", "Кирилл", "Егор",
]
LAST_NAMES_M = [
    "Иванов", "Петров", "Сидоров", "Смирнов", "Кузнецов",
    "Попов", "Васильев", "Соколов", "Морозов", "Волков",
]
FIRST_NAMES_F = [
    "Анна", "Мария", "Елена", "Ольга", "Дарья",
    "Наталья", "Виктория", "Екатерина", "Полина", "Алина",
]
LAST_NAMES_F = [
    "Иванова", "Петрова", "Сидорова", "Смирнова", "Кузнецова",
    "Попова", "Васильева", "Соколова", "Морозова", "Волкова",
]

SEGMENT_RU = {
    "mass": "массового (mass)",
    "prime": "прайм (prime)",
    "vip": "VIP (vip)",
}
ACC_TYPE_RU = {
    "debit": "дебетовых (debit)",
    "credit": "кредитных (credit)",
    "savings": "накопительных (savings)",
}
ACC_STATUS_RU = {
    "active": "активных (active)",
    "frozen": "замороженных (frozen)",
    "closed": "закрытых (closed)",
}
TX_TYPE_RU = {
    "payment": "оплат (payment)",
    "transfer": "переводов (transfer)",
    "cashback": "кешбэков (cashback)",
    "deposit": "пополнений (deposit)",
    "withdrawal": "снятий (withdrawal)",
}
TX_CAT_RU = {
    "supermarkets": "супермаркетов (supermarkets)",
    "restaurants": "ресторанов (restaurants)",
    "transport": "транспорта (transport)",
    "electronics": "электроники (electronics)",
    "travel": "путешествий (travel)",
    "utilities": "ЖКХ (utilities)",
    "salary": "зарплаты (salary)",
    "p2p": "P2P-переводов (p2p)",
}
TX_STATUS_RU = {
    "completed": "успешных (completed)",
    "pending": "в обработке (pending)",
    "declined": "отклонённых (declined)",
}
SUB_STATUS_RU = {
    "active": "активных (active)",
    "cancelled": "отменённых (cancelled)",
    "paused": "приостановленных (paused)",
}


def _random_date(rng: random.Random, start_year: int, end_year: int) -> str:
    start = date(start_year, 1, 1)
    end = date(end_year, 12, 28)
    delta = (end - start).days
    return (start + timedelta(days=rng.randint(0, delta))).isoformat()


def create_database(db_path: Path = DEFAULT_DB_PATH, seed: int = SEED) -> None:
    """Создаёт и наполняет SQLite БД детерминированными синтетическими данными."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    rng = random.Random(seed)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)

        # 1. Клиенты (120 записей)
        users_rows = []
        for uid in range(1, 121):
            if rng.random() < 0.5:
                name = f"{rng.choice(FIRST_NAMES_M)} {rng.choice(LAST_NAMES_M)}"
            else:
                name = f"{rng.choice(FIRST_NAMES_F)} {rng.choice(LAST_NAMES_F)}"
            city = rng.choices(CITIES, weights=[28, 18, 10, 10, 9, 9, 8, 8], k=1)[0]
            segment = rng.choices(SEGMENTS, weights=[60, 28, 12], k=1)[0]
            age = rng.randint(19, 68)
            reg_at = _random_date(rng, 2022, 2025)
            users_rows.append((uid, name, city, segment, age, reg_at))
        conn.executemany(
            "INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)", users_rows
        )

        # 2. Счета (220 записей, у части клиентов по 2-3 счёта)
        accounts_rows = []
        account_id = 1
        for uid in range(1, 121):
            n_acc = rng.choices([1, 2, 3], weights=[40, 42, 18], k=1)[0]
            for _ in range(n_acc):
                acc_type = rng.choices(ACCOUNT_TYPES, weights=[55, 25, 20], k=1)[0]
                currency = rng.choices(CURRENCIES, weights=[75, 12, 8, 5], k=1)[0]
                if currency == "RUB":
                    balance = round(rng.uniform(500, 450000), 2)
                else:
                    balance = round(rng.uniform(50, 12000), 2)
                status = rng.choices(ACCOUNT_STATUSES, weights=[78, 12, 10], k=1)[0]
                opened_at = _random_date(rng, 2022, 2025)
                accounts_rows.append(
                    (account_id, uid, acc_type, currency, balance, status, opened_at)
                )
                account_id += 1
        conn.executemany(
            "INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?)", accounts_rows
        )
        total_accounts = account_id - 1

        # 3. Транзакции (1600 записей за 2024-2025)
        tx_rows = []
        for tx_id in range(1, 1601):
            acc_id = rng.randint(1, total_accounts)
            tx_type = rng.choices(TX_TYPES, weights=[48, 20, 10, 14, 8], k=1)[0]
            if tx_type == "deposit":
                cat = rng.choice(["salary", "p2p"])
            elif tx_type == "transfer":
                cat = "p2p"
            else:
                cat = rng.choice(TX_CATEGORIES[:6])
            amount = round(rng.uniform(120, 85000), 2)
            status = rng.choices(TX_STATUSES, weights=[82, 8, 10], k=1)[0]
            tx_date = _random_date(rng, 2024, 2025)
            tx_rows.append((tx_id, acc_id, tx_type, cat, amount, status, tx_date))
        conn.executemany(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?)", tx_rows
        )

        # 4. Подписки / заказы сервисов (240 записей; ~15% клиентов без подписок)
        sub_rows = []
        sub_id = 1
        for uid in range(1, 121):
            if rng.random() < 0.15:
                continue
            n_subs = rng.choices([1, 2, 3], weights=[55, 35, 10], k=1)[0]
            chosen_products = rng.sample(list(PRODUCTS.keys()), k=n_subs)
            for prod in chosen_products:
                price = PRODUCTS[prod]
                status = rng.choices(SUB_STATUSES, weights=[65, 22, 13], k=1)[0]
                started_at = _random_date(rng, 2023, 2025)
                auto_renew = 1 if (status == "active" and rng.random() < 0.85) else 0
                sub_rows.append(
                    (sub_id, uid, prod, price, status, started_at, auto_renew)
                )
                sub_id += 1
        conn.executemany(
            "INSERT INTO subscriptions VALUES (?, ?, ?, ?, ?, ?, ?)", sub_rows
        )

        conn.commit()
    finally:
        conn.close()



@dataclass(frozen=True)
class ExampleSpec:
    question: str
    gold_sql: str
    reasoning_trace: str
    difficulty: str
    category: str


def _validate_sql(conn: sqlite3.Connection, sql: str) -> bool:
    """Проверяет, что эталонный SQL выполняется без ошибок."""
    try:
        cur = conn.execute(sql)
        cur.fetchall()
        return True
    except sqlite3.Error:
        return False


def _generate_candidate_pool(rng: random.Random) -> list[ExampleSpec]:
    """Генерирует разнообразный пул кандидатов разных уровней сложности."""
    pool: list[ExampleSpec] = []

    def add(q: str, sql: str, trace: str, diff: str, cat: str) -> None:
        pool.append(
            ExampleSpec(
                question=q.strip(),
                gold_sql=" ".join(sql.split()),
                reasoning_trace=trace.strip(),
                difficulty=diff,
                category=cat,
            )
        )

    # --- EASY: фильтрация, простые агрегации, сортировка ---
    for city in CITIES:
        for seg in SEGMENTS:
            for min_age in [25, 30, 35, 40, 45]:
                q = rng.choice([
                    f"Сколько клиентов {SEGMENT_RU[seg]} сегмента из города {city} старше {min_age} лет?",
                    f"Посчитай количество клиентов из города {city} в сегменте '{seg}' с возрастом более {min_age} лет.",
                ])
                sql = (
                    f"SELECT COUNT(*) FROM users "
                    f"WHERE city = '{city}' AND segment = '{seg}' AND age > {min_age}"
                )
                trace = (
                    f"Нужно посчитать строки в таблице users с фильтрами: "
                    f"city = '{city}', segment = '{seg}' и age > {min_age}."
                )
                add(q, sql, trace, "easy", "filter")

    for acc_type in ACCOUNT_TYPES:
        for curr in CURRENCIES:
            for status in ACCOUNT_STATUSES:
                q = rng.choice([
                    f"Найди суммарный баланс всех {ACC_STATUS_RU[status]} {ACC_TYPE_RU[acc_type]} счетов в валюте {curr}.",
                    f"Каков общий баланс по счетам типа '{acc_type}' со статусом '{status}' в валюте {curr}?",
                ])
                sql = (
                    f"SELECT ROUND(COALESCE(SUM(balance), 0), 2) FROM accounts "
                    f"WHERE account_type = '{acc_type}' AND currency = '{curr}' AND status = '{status}'"
                )
                trace = (
                    f"Агрегируем balance из таблицы accounts с фильтром "
                    f"account_type = '{acc_type}', currency = '{curr}', status = '{status}'."
                )
                add(q, sql, trace, "easy", "filter")

    for prod in PRODUCTS:
        for sub_st in SUB_STATUSES:
            q = rng.choice([
                f"Сколько подписок на продукт '{prod}' сейчас находятся в статусе '{sub_st}'?",
                f"Выведи число {SUB_STATUS_RU[sub_st]} подписок на сервис {prod}.",
            ])
            sql = (
                f"SELECT COUNT(*) FROM subscriptions "
                f"WHERE product_name = '{prod}' AND status = '{sub_st}'"
            )
            trace = (
                f"Фильтруем таблицу subscriptions по product_name = '{prod}' "
                f"и status = '{sub_st}', считаем COUNT(*)."
            )
            add(q, sql, trace, "easy", "filter")

    for cat in TX_CATEGORIES:
        for st in TX_STATUSES:
            for thr in [5000, 15000, 30000, 50000]:
                q = rng.choice([
                    f"Выведи ID, сумму и дату топ-5 {TX_STATUS_RU[st]} транзакций в категории {TX_CAT_RU[cat]} на сумму свыше {thr}.",
                    f"Покажи 5 самых крупных транзакций категории '{cat}' со статусом '{st}' и суммой больше {thr} (tx_id, amount, tx_date).",
                ])
                sql = (
                    f"SELECT tx_id, amount, tx_date FROM transactions "
                    f"WHERE category = '{cat}' AND status = '{st}' AND amount > {thr} "
                    f"ORDER BY amount DESC LIMIT 5"
                )
                trace = (
                    f"Из таблицы transactions отбираем category = '{cat}', status = '{st}', "
                    f"amount > {thr}, сортируем по убыванию суммы и берём 5 записей."
                )
                add(q, sql, trace, "easy", "filter")

    # --- MEDIUM: GROUP BY, агрегации по датам, JOIN 2 таблиц ---
    for seg in SEGMENTS:
        for age_min in [18, 25, 30, 35, 40]:
            q = rng.choice([
                f"Посчитай количество клиентов сегмента '{seg}' старше {age_min} лет в каждом городе, отсортировав по убыванию.",
                f"Сколько клиентов {SEGMENT_RU[seg]} сегмента с возрастом > {age_min} проживает в каждом городе? Выведи город и количество.",
            ])
            sql = (
                f"SELECT city, COUNT(*) AS user_cnt FROM users "
                f"WHERE segment = '{seg}' AND age > {age_min} "
                f"GROUP BY city ORDER BY user_cnt DESC"
            )
            trace = (
                f"Фильтруем users по segment = '{seg}' и age > {age_min}, группируем по city, "
                f"считаем COUNT(*) и сортируем по убыванию."
            )
            add(q, sql, trace, "medium", "groupby")

    for status in ACCOUNT_STATUSES:
        for min_bal in [0, 5000, 20000, 50000]:
            q = rng.choice([
                f"Найди средний баланс {ACC_STATUS_RU[status]} счетов с балансом выше {min_bal} в разрезе типа счёта и валюты.",
                f"Выведи тип счёта, валюту и средний баланс для счетов со статусом '{status}' и balance > {min_bal}.",
            ])
            sql = (
                f"SELECT account_type, currency, ROUND(AVG(balance), 2) AS avg_balance "
                f"FROM accounts WHERE status = '{status}' AND balance > {min_bal} "
                f"GROUP BY account_type, currency"
            )
            trace = (
                f"Группируем таблицу accounts (где status = '{status}' и balance > {min_bal}) "
                f"по account_type и currency, вычисляя AVG(balance)."
            )
            add(q, sql, trace, "medium", "groupby")

    for year in [2024, 2025]:
        for tx_type in TX_TYPES:
            for st in TX_STATUSES:
                q = rng.choice([
                    f"Посчитай помесячную сумму и количество {TX_STATUS_RU[st]} {TX_TYPE_RU[tx_type]} за {year} год.",
                    f"Выведи статистику по месяцам {year} года (месяц, число операций, общая сумма) для транзакций типа '{tx_type}' и статуса '{st}'.",
                ])
                sql = (
                    f"SELECT strftime('%Y-%m', tx_date) AS ym, COUNT(*) AS tx_cnt, "
                    f"ROUND(SUM(amount), 2) AS total_amount "
                    f"FROM transactions "
                    f"WHERE tx_type = '{tx_type}' AND status = '{st}' "
                    f"AND strftime('%Y', tx_date) = '{year}' "
                    f"GROUP BY ym ORDER BY ym"
                )
                trace = (
                    f"Извлекаем месяц через strftime('%Y-%m', tx_date), фильтруем по году {year}, "
                    f"tx_type = '{tx_type}' и status = '{st}', группируем по месяцу."
                )
                add(q, sql, trace, "medium", "date_agg")

    for year in [2024, 2025]:
        for cat in TX_CATEGORIES:
            for st in TX_STATUSES:
                q = (
                    f"Найди количество и среднюю сумму {TX_STATUS_RU[st]} транзакций в категории {TX_CAT_RU[cat]} по месяцам {year} года."
                )
                sql = (
                    f"SELECT strftime('%Y-%m', tx_date) AS ym, COUNT(*) AS cnt, ROUND(AVG(amount), 2) AS avg_amt "
                    f"FROM transactions "
                    f"WHERE category = '{cat}' AND status = '{st}' "
                    f"AND tx_date BETWEEN '{year}-01-01' AND '{year}-12-31' "
                    f"GROUP BY ym ORDER BY ym"
                )
                trace = (
                    f"Фильтруем транзакции категории '{cat}' и статуса '{st}' за {year} год, "
                    f"группируем по месяцу и считаем COUNT(*) и AVG(amount)."
                )
                add(q, sql, trace, "medium", "date_agg")

    for curr in CURRENCIES:
        for acc_type in ACCOUNT_TYPES:
            for st in ACCOUNT_STATUSES:
                q = rng.choice([
                    f"Выведи имена топ-5 клиентов с наибольшим суммарным балансом на {ACC_STATUS_RU[st]} {ACC_TYPE_RU[acc_type]} счетах в валюте {curr}.",
                    f"Найди 5 клиентов с максимальным общим балансом по счетам типа '{acc_type}' со статусом '{st}' в валюте {curr} (full_name, total_balance).",
                ])
                sql = (
                    f"SELECT u.full_name, ROUND(SUM(a.balance), 2) AS total_balance "
                    f"FROM users u JOIN accounts a ON u.user_id = a.user_id "
                    f"WHERE a.account_type = '{acc_type}' AND a.currency = '{curr}' AND a.status = '{st}' "
                    f"GROUP BY u.user_id, u.full_name "
                    f"ORDER BY total_balance DESC LIMIT 5"
                )
                trace = (
                    f"Объединяем users и accounts по user_id, фильтруем по account_type = '{acc_type}', "
                    f"currency = '{curr}' и status = '{st}', суммируем balance на клиента и берём топ-5."
                )
                add(q, sql, trace, "medium", "join")

    for city in CITIES:
        for prod in PRODUCTS:
            for sub_st in ["active", "cancelled"]:
                q = rng.choice([
                    f"Сколько уникальных клиентов из города {city} имеют {SUB_STATUS_RU[sub_st]} подписку на '{prod}'?",
                    f"Посчитай число клиентов города {city}, у которых оформлена подписка '{prod}' со статусом '{sub_st}'.",
                ])
                sql = (
                    f"SELECT COUNT(DISTINCT u.user_id) FROM users u "
                    f"JOIN subscriptions s ON u.user_id = s.user_id "
                    f"WHERE u.city = '{city}' AND s.product_name = '{prod}' AND s.status = '{sub_st}'"
                )
                trace = (
                    f"Соединяем users и subscriptions по user_id, фильтруем city = '{city}', "
                    f"product_name = '{prod}', status = '{sub_st}' и считаем уникальных user_id."
                )
                add(q, sql, trace, "medium", "join")

    for city in CITIES:
        for seg in SEGMENTS:
            q = (
                f"Выведи средний и максимальный баланс активных RUB-счетов клиентов сегмента '{seg}' в городе {city}."
            )
            sql = (
                f"SELECT ROUND(AVG(a.balance), 2) AS avg_bal, ROUND(MAX(a.balance), 2) AS max_bal "
                f"FROM users u JOIN accounts a ON u.user_id = a.user_id "
                f"WHERE u.city = '{city}' AND u.segment = '{seg}' AND a.currency = 'RUB' AND a.status = 'active'"
            )
            trace = (
                f"Объединяем users и accounts, фильтруем city = '{city}', segment = '{seg}', "
                f"currency = 'RUB' и status = 'active', считаем AVG и MAX по balance."
            )
            add(q, sql, trace, "medium", "join")

    # --- HARD: HAVING, 3-table JOINs, сложные агрегации ---
    for min_tx in [3, 5, 7, 9, 11]:
        for st in TX_STATUSES:
            for tx_type in TX_TYPES:
                q = rng.choice([
                    f"Найди ID счетов и количество операций для счетов, у которых больше {min_tx} {TX_STATUS_RU[st]} {TX_TYPE_RU[tx_type]}.",
                    f"Выведи account_id и число транзакций типа '{tx_type}' со статусом '{st}' для счетов, где их строго больше {min_tx}.",
                ])
                sql = (
                    f"SELECT account_id, COUNT(*) AS tx_cnt FROM transactions "
                    f"WHERE status = '{st}' AND tx_type = '{tx_type}' "
                    f"GROUP BY account_id HAVING COUNT(*) > {min_tx} ORDER BY tx_cnt DESC"
                )
                trace = (
                    f"Фильтруем транзакции по status = '{st}' и tx_type = '{tx_type}', группируем по account_id "
                    f"и отсекаем группы через HAVING COUNT(*) > {min_tx}."
                )
                add(q, sql, trace, "hard", "having")

    for min_spend in [50000, 100000, 150000, 250000]:
        for cat in TX_CATEGORIES:
            for year in [2024, 2025]:
                q = rng.choice([
                    f"Покажи города и общую сумму успешных трат в категории {TX_CAT_RU[cat]} за {year} год, где итоговые траты превысили {min_spend}.",
                    f"Выведи города, суммарные completed-расходы клиентов которых в категории '{cat}' за {year} год больше {min_spend}.",
                ])
                sql = (
                    f"SELECT u.city, ROUND(SUM(t.amount), 2) AS total_spent "
                    f"FROM users u "
                    f"JOIN accounts a ON u.user_id = a.user_id "
                    f"JOIN transactions t ON a.account_id = t.account_id "
                    f"WHERE t.category = '{cat}' AND t.status = 'completed' "
                    f"AND strftime('%Y', t.tx_date) = '{year}' "
                    f"GROUP BY u.city "
                    f"HAVING SUM(t.amount) > {min_spend} "
                    f"ORDER BY total_spent DESC"
                )
                trace = (
                    f"Цепочка JOIN: users -> accounts -> transactions. Фильтр по category = '{cat}', "
                    f"status = 'completed' и году {year}, группировка по u.city с HAVING SUM(t.amount) > {min_spend}."
                )
                add(q, sql, trace, "hard", "having")

    for seg in SEGMENTS:
        for min_subs in [2, 3]:
            for auto_r in [0, 1]:
                q = rng.choice([
                    f"Найди клиентов сегмента '{seg}', у которых не менее {min_subs} активных подписок с auto_renew = {auto_r}, и покажи их общую ежемесячную стоимость.",
                    f"Выведи user_id, имя и ежемесячный чек по активным подпискам (auto_renew = {auto_r}) для клиентов сегмента '{seg}' с {min_subs}+ такими подписками.",
                ])
                sql = (
                    f"SELECT u.user_id, u.full_name, ROUND(SUM(s.monthly_price), 2) AS total_monthly "
                    f"FROM users u JOIN subscriptions s ON u.user_id = s.user_id "
                    f"WHERE u.segment = '{seg}' AND s.status = 'active' AND s.auto_renew = {auto_r} "
                    f"GROUP BY u.user_id, u.full_name "
                    f"HAVING COUNT(*) >= {min_subs} ORDER BY total_monthly DESC"
                )
                trace = (
                    f"Соединяем users и subscriptions, фильтруем segment = '{seg}', status = 'active' и auto_renew = {auto_r}, "
                    f"группируем по клиенту и проверяем HAVING COUNT(*) >= {min_subs}."
                )
                add(q, sql, trace, "hard", "having")

    for city in CITIES:
        for acc_type in ACCOUNT_TYPES:
            for st in ["completed", "declined"]:
                q = (
                    f"Рассчитай сумму {TX_STATUS_RU[st]} транзакций по каждой категории для клиентов из города {city} "
                    f"по {ACC_TYPE_RU[acc_type]} счетам."
                )
                sql = (
                    f"SELECT t.category, ROUND(SUM(t.amount), 2) AS total_amount "
                    f"FROM users u "
                    f"JOIN accounts a ON u.user_id = a.user_id "
                    f"JOIN transactions t ON a.account_id = t.account_id "
                    f"WHERE u.city = '{city}' AND a.account_type = '{acc_type}' AND t.status = '{st}' "
                    f"GROUP BY t.category ORDER BY total_amount DESC"
                )
                trace = (
                    f"Объединяем 3 таблицы (users, accounts, transactions), фильтруем город '{city}', "
                    f"тип счёта '{acc_type}' и статус транзакции '{st}', группируем по category."
                )
                add(q, sql, trace, "hard", "join")

    for year in [2024, 2025]:
        for prod in PRODUCTS:
            for auto_r in [0, 1]:
                q = (
                    f"Посчитай, сколько активных подписок на '{prod}' (auto_renew={auto_r}) было оформлено "
                    f"по каждому сегменту клиентов начиная с {year}-01-01."
                )
                sql = (
                    f"SELECT u.segment, COUNT(*) AS sub_cnt "
                    f"FROM users u JOIN subscriptions s ON u.user_id = s.user_id "
                    f"WHERE s.product_name = '{prod}' AND s.status = 'active' "
                    f"AND s.auto_renew = {auto_r} AND s.started_at >= '{year}-01-01' "
                    f"GROUP BY u.segment ORDER BY sub_cnt DESC"
                )
                trace = (
                    f"JOIN users и subscriptions с фильтрами product_name = '{prod}', "
                    f"status = 'active', auto_renew = {auto_r}, started_at >= '{year}-01-01', группировка по segment."
                )
                add(q, sql, trace, "hard", "join")

    # --- EXPERT: подзапросы (IN / NOT IN / скалярные / коррелированные) ---
    for curr in CURRENCIES:
        for acc_type in ACCOUNT_TYPES:
            for st in ["active", "frozen"]:
                q = rng.choice([
                    f"Выведи ID и имена клиентов, у которых баланс хотя бы одного {ACC_STATUS_RU[st]} {ACC_TYPE_RU[acc_type]} счёта в валюте {curr} превышает средний баланс таких счетов.",
                    f"Найди клиентов (user_id, full_name) со счётом типа '{acc_type}' (status='{st}') в {curr}, чей баланс выше среднего по аналогичным счетам.",
                ])
                sql = (
                    f"SELECT DISTINCT u.user_id, u.full_name "
                    f"FROM users u JOIN accounts a ON u.user_id = a.user_id "
                    f"WHERE a.account_type = '{acc_type}' AND a.currency = '{curr}' AND a.status = '{st}' "
                    f"AND a.balance > (SELECT AVG(balance) FROM accounts WHERE account_type = '{acc_type}' AND currency = '{curr}' AND status = '{st}') "
                    f"ORDER BY u.user_id"
                )
                trace = (
                    f"Сравниваем баланс каждого счёта типа '{acc_type}' ({st}, {curr}) со скалярным подзапросом "
                    f"AVG(balance) по таким же счетам."
                )
                add(q, sql, trace, "expert", "subquery")

    for seg in SEGMENTS:
        for city in CITIES:
            for sub_st in ["active", "paused"]:
                q = (
                    f"Сколько клиентов сегмента '{seg}' из города {city} не имеют ни одной подписки со статусом '{sub_st}'?"
                )
                sql = (
                    f"SELECT COUNT(*) FROM users u "
                    f"WHERE u.segment = '{seg}' AND u.city = '{city}' "
                    f"AND u.user_id NOT IN (SELECT user_id FROM subscriptions WHERE status = '{sub_st}')"
                )
                trace = (
                    f"Берём клиентов из users с segment = '{seg}' и city = '{city}', "
                    f"исключаем тех, чей user_id есть в subscriptions со статусом '{sub_st}' через NOT IN."
                )
                add(q, sql, trace, "expert", "subquery")

    for cat in TX_CATEGORIES:
        for seg in SEGMENTS:
            for year in [2024, 2025]:
                q = (
                    f"Найди клиентов сегмента '{seg}' (user_id, full_name), совершивших за {year} год хотя бы одну успешную "
                    f"транзакцию в категории '{cat}' на сумму больше средней успешной транзакции в этой категории за тот же год."
                )
                sql = (
                    f"SELECT DISTINCT u.user_id, u.full_name "
                    f"FROM users u "
                    f"JOIN accounts a ON u.user_id = a.user_id "
                    f"JOIN transactions t ON a.account_id = t.account_id "
                    f"WHERE u.segment = '{seg}' AND t.category = '{cat}' AND t.status = 'completed' "
                    f"AND strftime('%Y', t.tx_date) = '{year}' "
                    f"AND t.amount > (SELECT AVG(amount) FROM transactions WHERE category = '{cat}' AND status = 'completed' AND strftime('%Y', tx_date) = '{year}') "
                    f"ORDER BY u.user_id"
                )
                trace = (
                    f"Соединяем users -> accounts -> transactions, фильтруем по segment = '{seg}', "
                    f"category = '{cat}', status = 'completed', году {year} и сравниваем amount со средним через подзапрос."
                )
                add(q, sql, trace, "expert", "subquery")

    for prod in PRODUCTS:
        for acc_st in ["frozen", "closed"]:
            q = (
                f"Выведи города и количество клиентов с активной подпиской '{prod}', "
                f"у которых есть хотя бы один счёт в статусе '{acc_st}'."
            )
            sql = (
                f"SELECT u.city, COUNT(DISTINCT u.user_id) AS cnt "
                f"FROM users u JOIN subscriptions s ON u.user_id = s.user_id "
                f"WHERE s.product_name = '{prod}' AND s.status = 'active' "
                f"AND u.user_id IN (SELECT user_id FROM accounts WHERE status = '{acc_st}') "
                f"GROUP BY u.city ORDER BY cnt DESC"
            )
            trace = (
                f"Фильтруем пользователей с активной подпиской '{prod}' и проверяем наличие "
                f"счёта со статусом '{acc_st}' через подзапрос IN (SELECT user_id FROM accounts WHERE status = '{acc_st}')."
            )
            add(q, sql, trace, "expert", "subquery")

    for age_min in [25, 30, 35, 45]:
        for min_bal in [50000, 100000, 200000]:
            for acc_st in ["active", "frozen"]:
                q = (
                    f"Найди количество счетов, открытых клиентами старше {age_min} лет, "
                    f"чей суммарный рублевый баланс по счетам со статусом '{acc_st}' превышает {min_bal}."
                )
                sql = (
                    f"SELECT COUNT(*) FROM accounts a "
                    f"WHERE a.user_id IN ("
                    f"SELECT u.user_id FROM users u JOIN accounts a2 ON u.user_id = a2.user_id "
                    f"WHERE u.age > {age_min} AND a2.currency = 'RUB' AND a2.status = '{acc_st}' "
                    f"GROUP BY u.user_id HAVING SUM(a2.balance) > {min_bal})"
                )
                trace = (
                    f"Внутренний подзапрос находит user_id клиентов старше {age_min} лет с суммарным "
                    f"RUB-балансом ({acc_st}) > {min_bal}, внешний запрос считает их счета."
                )
                add(q, sql, trace, "expert", "subquery")

    return pool


def sql_family(sql: str) -> str:
    """Идентификатор SQL-структуры без строковых и числовых параметров."""
    structure = re.sub(r"'(?:''|[^'])*'|\b\d+(?:\.\d+)?\b", "?", sql.casefold())
    return hashlib.sha256(" ".join(structure.split()).encode()).hexdigest()[:16]


def _quotas(size: int) -> dict[str, int]:
    weights = {"easy": 25, "medium": 35, "hard": 25, "expert": 15}
    quotas = {diff: size * weight // 100 for diff, weight in weights.items()}
    ranked = sorted(weights, key=lambda diff: size * weights[diff] % 100, reverse=True)
    for diff in ranked[:size - sum(quotas.values())]:
        quotas[diff] += 1
    return quotas


def build_datasets(
    db_path: Path = DEFAULT_DB_PATH,
    train_path: Path = DEFAULT_TRAIN_PATH,
    val_path: Path = DEFAULT_VAL_PATH,
    train_size: int = 600,
    val_size: int = 100,
    seed: int = SEED,
    verification_db_path: Path | None = None,
) -> tuple[int, int]:
    """Создаёт train/val с непересекающимися семействами SQL-шаблонов."""
    if train_size <= 0 or val_size <= 0:
        raise ValueError("Размеры train и val должны быть положительными.")
    if verification_db_path is not None and verification_db_path.resolve() == db_path.resolve():
        raise ValueError("Для двух снимков SQLite нужны разные пути.")
    create_database(db_path=db_path, seed=seed)
    if verification_db_path is not None:
        create_database(db_path=verification_db_path, seed=seed + 1)

    rng = random.Random(seed)
    raw_pool = _generate_candidate_pool(rng)
    rng.shuffle(raw_pool)
    seen_q: set[str] = set()
    seen_sql: set[str] = set()
    families_by_diff: dict[str, dict[str, list[ExampleSpec]]] = defaultdict(lambda: defaultdict(list))
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for item in raw_pool:
            q_norm, sql_norm = item.question.casefold(), item.gold_sql.casefold()
            if q_norm in seen_q or sql_norm in seen_sql or not _validate_sql(conn, item.gold_sql):
                continue
            seen_q.add(q_norm)
            seen_sql.add(sql_norm)
            families_by_diff[item.difficulty][sql_family(item.gold_sql)].append(item)

    selected_train: list[ExampleSpec] = []
    selected_val: list[ExampleSpec] = []
    train_quotas = _quotas(train_size)
    val_quotas = _quotas(val_size)
    for diff, train_quota in train_quotas.items():
        val_quota = val_quotas[diff]
        families = list(families_by_diff[diff].values())
        total = sum(map(len, families))
        choices = (
            (sum(len(families[i]) for i in indices), indices)
            for count in range(len(families) + 1)
            for indices in itertools.combinations(range(len(families)), count)
        )
        best = min(
            ((size, idx) for size, idx in choices if val_quota <= size <= total - train_quota),
            default=None,
        )
        if best is None:
            raise ValueError(f"Недостаточно семейств для разбиения {diff}: train={train_quota}, val={val_quota}.")
        val_families = set(best[1])
        train_pool = [row for i, family in enumerate(families) if i not in val_families for row in family]
        val_pool = [row for i, family in enumerate(families) if i in val_families for row in family]
        rng.shuffle(train_pool)
        rng.shuffle(val_pool)
        selected_train.extend(train_pool[:train_quota])
        selected_val.extend(val_pool[:val_quota])

    if {sql_family(item.gold_sql) for item in selected_train}.intersection(
        sql_family(item.gold_sql) for item in selected_val
    ):
        raise RuntimeError("Одно семейство SQL попало в обе выборки.")

    rng.shuffle(selected_train)
    rng.shuffle(selected_val)

    def _dump(path: Path, items: list[ExampleSpec], prefix: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for idx, ex in enumerate(items, start=1):
                record = {
                    "id": f"{prefix}_{idx:04d}",
                    "question": ex.question,
                    "gold_sql": ex.gold_sql,
                    "sql_family": sql_family(ex.gold_sql),
                    "reasoning_trace": ex.reasoning_trace,
                    "difficulty": ex.difficulty,
                    "category": ex.category,
                    "schema": SCHEMA_SQL,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    _dump(train_path, selected_train[:train_size], "train")
    _dump(val_path, selected_val[:val_size], "val")
    return len(selected_train[:train_size]), len(selected_val[:val_size])


def main() -> None:
    n_train, n_val = build_datasets(verification_db_path=DEFAULT_VERIFICATION_DB_PATH)
    DEFAULT_SCHEMA_PATH.write_text(SCHEMA_SQL + "\n", encoding="utf-8")
    print(f"SQLite БД для повторной проверки: {DEFAULT_VERIFICATION_DB_PATH}")
    print(f"SQLite БД создана: {DEFAULT_DB_PATH}")
    print(f"Схема сохранена:   {DEFAULT_SCHEMA_PATH}")
    print(f"Train примеров:    {n_train} -> {DEFAULT_TRAIN_PATH}")
    print(f"Val примеров:      {n_val} -> {DEFAULT_VAL_PATH}")


if __name__ == "__main__":
    main()
