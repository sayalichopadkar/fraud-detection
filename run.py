"""Start the Fraud Sentinel web app.

    python run.py            # http://127.0.0.1:5000  (first visit asks you to create the admin)
    python run.py --demo     # also creates demo accounts + sample alerts
    python run.py --host 0.0.0.0 --port 8000
"""
import argparse
import json
from datetime import datetime, timedelta, timezone

import numpy as np
from werkzeug.security import generate_password_hash

from webapp.app import create_app
from webapp import db as D
from webapp import notify

DEMO_USERS = [("admin", "Admin User", "Admin@123", "admin"),
              ("analyst", "Priya Analyst", "Analyst@123", "analyst")]
DEMO_RULES = [("Very large amount", [{"field": "Amount", "op": ">=", "value": 3000}]),
              ("Night-time high value", [{"field": "Amount", "op": ">=", "value": 1000},
                                         {"field": "Hour", "op": "<=", "value": 4}])]


def seed_demo(app):
    from flask import g
    from webapp.app import card_for, store
    with app.test_request_context():
        for u, full, pw, role in DEMO_USERS:
            if not D.query("SELECT 1 FROM users WHERE username=?", (u,), one=True):
                D.execute("INSERT INTO users(username,full_name,password_hash,role,created_at) VALUES (?,?,?,?,?)",
                          (u, full, generate_password_hash(pw, method="pbkdf2:sha256:600000"), role, D.now()))
        if not D.query("SELECT 1 FROM rules", one=True):
            admin = D.query("SELECT id FROM users WHERE username='admin'", one=True)
            for name, conds in DEMO_RULES:
                D.execute("INSERT INTO rules(name, conditions, created_by, created_at) VALUES (?,?,?,?)",
                          (name, json.dumps(conds), admin["id"] if admin else None, D.now()))
        if app.scorer and D.query("SELECT COUNT(*) c FROM transactions", one=True)["c"] == 0:
            g.user = D.query("SELECT * FROM users WHERE username='analyst'", one=True)
            raw = app.samples.sample(800, random_state=3).reset_index(drop=True)
            truth = raw["Class"].to_numpy()
            df = raw.drop(columns=["Class", "_p"], errors="ignore")
            df.insert(0, "reference", [f"TXN-{200000 + i}" for i in range(len(df))])
            df.insert(1, "card_id", [card_for(i) for i in range(len(df))])
            bid = D.execute("INSERT INTO batches(user_id,filename,rows,flagged,created_at) VALUES (?,?,?,?,?)",
                            (g.user["id"], "demo_transactions.csv", len(df), 0, D.now()))
            ids = store(app, df, "batch", batch_id=bid, ref_col="reference", card_col="card_id", notify_each=False)
            # spread the demo over the last 14 days and pre-review some alerts so every page has data
            rng = np.random.default_rng(7)
            now = datetime.now(timezone.utc)
            for k, tid in enumerate(ids):
                when = (now - timedelta(days=int(rng.integers(0, 14)), minutes=int(rng.integers(0, 1440))))
                when = min(when, now).strftime("%Y-%m-%d %H:%M:%S")
                t = D.query("SELECT flagged FROM transactions WHERE id=?", (tid,), one=True)
                status, reviewed = None, rng.random() < 0.6
                if t["flagged"] and reviewed:
                    status = "confirmed" if truth[k] == 1 else "false_alarm"
                elif not t["flagged"] and truth[k] == 1 and rng.random() < 0.5:
                    status = "confirmed"            # fraud the model missed, reported later
                if status:
                    D.execute("UPDATE transactions SET created_at=?, status=?, reviewed_by=?, reviewed_at=? WHERE id=?",
                              (when, status, g.user["id"], when, tid))
                else:
                    D.execute("UPDATE transactions SET created_at=? WHERE id=?", (when, tid))
            n = D.query("SELECT COUNT(*) c FROM transactions WHERE batch_id=? AND flagged=1", (bid,), one=True)["c"]
            D.execute("UPDATE batches SET flagged=? WHERE id=?", (n, bid))
            notify.create("batch", f"Demo batch loaded: 800 transactions, {n} flagged.", "info")
    print("Demo accounts:  admin / Admin@123   analyst / Analyst@123")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--demo", action="store_true")
    a = p.parse_args()
    app = create_app()
    if a.demo:
        seed_demo(app)
    print(f"Fraud Sentinel running at http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, debug=False)
