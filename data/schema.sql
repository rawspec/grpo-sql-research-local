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
