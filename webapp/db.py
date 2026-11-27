"""SQLite storage: users, scored transactions, rules, notifications, model runs, audit log.

init_db() also upgrades databases created by earlier versions of the app in place,
so existing users and transactions are kept.
"""
import sqlite3
from datetime import datetime, timezone

from flask import current_app, g

TX_TABLE = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL CHECK (source IN ('manual','batch','api','stream')),
    batch_id INTEGER REFERENCES batches(id),
    user_id INTEGER NOT NULL REFERENCES users(id),
    reference TEXT,
    card_id TEXT,
    amount REAL NOT NULL,
    time REAL NOT NULL,
    features TEXT NOT NULL,
    probability REAL NOT NULL,
    risk TEXT NOT NULL,
    flagged INTEGER NOT NULL,
    rules TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending','confirmed','false_alarm','cleared')),
    reviewed_by INTEGER REFERENCES users(id),
    reviewed_at TEXT,
    note TEXT,
    created_at TEXT NOT NULL
)"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
    full_name TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'analyst' CHECK (role IN ('admin','analyst')),
    active INTEGER NOT NULL DEFAULT 1,
    api_key TEXT UNIQUE,
    totp_secret TEXT,
    notif_seen INTEGER NOT NULL DEFAULT 0,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    last_login TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    filename TEXT NOT NULL,
    rows INTEGER NOT NULL,
    flagged INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
""" + TX_TABLE + """;
CREATE TABLE IF NOT EXISTS rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    conditions TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    hits INTEGER NOT NULL DEFAULT 0,
    created_by INTEGER REFERENCES users(id),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS blocked_cards (
    card_id TEXT PRIMARY KEY,
    reason TEXT,
    blocked_by INTEGER REFERENCES users(id),
    blocked_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'info',
    message TEXT NOT NULL,
    tx_id INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id),
    kind TEXT NOT NULL DEFAULT 'retrain',
    status TEXT NOT NULL,
    labels INTEGER NOT NULL DEFAULT 0,
    best_model TEXT,
    recall REAL, precision_ REAL, pr_auc REAL, roc_auc REAL,
    message TEXT,
    log TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id),
    action TEXT NOT NULL,
    detail TEXT,
    ip TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS ix_tx_status ON transactions(status);
CREATE INDEX IF NOT EXISTS ix_tx_created ON transactions(created_at);
CREATE INDEX IF NOT EXISTS ix_tx_card ON transactions(card_id);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"], timeout=15)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def _columns(con, table):
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def migrate(con: sqlite3.Connection):
    """Bring a database from an earlier app version up to the current schema."""
    for table, col, ddl in [("users", "totp_secret", "TEXT"),
                            ("users", "notif_seen", "INTEGER NOT NULL DEFAULT 0"),
                            ("transactions", "card_id", "TEXT"),
                            ("transactions", "rules", "TEXT")]:
        if col not in _columns(con, table):
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
    sql = con.execute("SELECT sql FROM sqlite_master WHERE name='transactions'").fetchone()[0]
    if "'stream'" not in sql:          # old CHECK constraint: rebuild the table, keep the rows
        cols = ",".join(sorted(_columns(con, "transactions")))
        con.executescript(f"""
            PRAGMA foreign_keys=OFF;
            BEGIN;
            ALTER TABLE transactions RENAME TO transactions_old;
            {TX_TABLE};
            INSERT INTO transactions({cols}) SELECT {cols} FROM transactions_old;
            DROP TABLE transactions_old;
            COMMIT;
            PRAGMA foreign_keys=ON;""")


def init_db(app):
    with sqlite3.connect(app.config["DATABASE"]) as con:
        con.executescript(SCHEMA)
        migrate(con)
        con.executescript(INDEXES)
    app.teardown_appcontext(close_db)


def query(sql, args=(), one=False):
    cur = get_db().execute(sql, args)
    rows = cur.fetchall()
    return (rows[0] if rows else None) if one else rows


def execute(sql, args=()):
    db = get_db()
    cur = db.execute(sql, args)
    db.commit()
    return cur.lastrowid


def get_setting(key, default=None):
    row = query("SELECT value FROM settings WHERE key = ?", (key,), one=True)
    return row["value"] if row else default


def set_setting(key, value):
    execute("INSERT INTO settings(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, str(value)))


def del_setting(key):
    execute("DELETE FROM settings WHERE key = ?", (key,))
