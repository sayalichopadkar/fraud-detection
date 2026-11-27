"""Tests for live feed, what-if, rules, cards, monitoring, reports, 2FA, notifications,
email settings, migration and retraining.   Run:  python -m pytest -q"""
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from webapp import totp  # noqa: E402
from webapp.app import create_app  # noqa: E402

from test_app import ADMIN, login, logout, post, token  # noqa: E402


@pytest.fixture()
def app(tmp_path):
    shutil.copy(ROOT / "models" / "best_model.joblib", tmp_path / "best_model.joblib")
    (tmp_path / "out").mkdir()
    return create_app({"DATABASE": str(tmp_path / "t.db"), "TESTING": True, "EMAIL_SYNC": True,
                       "RETRAIN_SYNC": True, "RETRAIN_FAST": True,
                       "MODEL_PATH": str(tmp_path / "best_model.joblib"), "OUTPUT_DIR": str(tmp_path / "out")})


@pytest.fixture()
def admin(app):
    c = app.test_client()
    post(c, "/setup", {"username": ADMIN[0], "full_name": "Boss", "password": ADMIN[1], "confirm": ADMIN[1]})
    return c


def meta_csrf(c, page="/live"):
    return re.search(rb'name="csrf-token" content="([^"]+)"', c.get(page).data).group(1).decode()


def tx_row(app, kind="legit"):
    s = app.samples
    r = s[s.Class == (1 if kind == "fraud" else 0)].iloc[0]
    return {f: float(r[f]) for f in app.scorer.features}


def check(c, app, values, **extra):
    data = {k: str(v) for k, v in values.items()}
    data.update(extra)
    return post(c, "/check", data, follow_redirects=True)


# ---------------- pages ----------------
@pytest.mark.parametrize("url", ["/live", "/whatif", "/whatif?sample=legit", "/monitoring", "/reports",
                                 "/cards", "/rules", "/notifications", "/settings", "/model", "/profile"])
def test_new_pages_render(admin, url):
    assert admin.get(url).status_code == 200


def test_live_tick_needs_csrf_and_stores(admin):
    assert admin.post("/live/tick", json={}).status_code == 400
    r = admin.post("/live/tick", json={}, headers={"X-CSRF-Token": meta_csrf(admin)})
    d = r.get_json()
    assert r.status_code == 200 and d["reference"].startswith("LIVE-") and d["card_id"].startswith("CARD-")
    assert 0 <= d["probability"] <= 1 and d["today"] >= 1
    assert admin.get(d["url"]).status_code == 200


def test_whatif_score(admin, app):
    h = {"X-CSRF-Token": meta_csrf(admin)}
    r = admin.post("/whatif/score", json={"values": tx_row(app)}, headers=h)
    d = r.get_json()
    assert r.status_code == 200 and {"probability", "risk", "reasons", "flagged"} <= d.keys()
    assert admin.post("/whatif/score", json={"values": {"Amount": 1}}, headers=h).status_code == 400


# ---------------- rules & cards ----------------
def test_rule_flags_low_score_transaction(admin, app):
    r = post(admin, "/rules", {"action": "create", "name": "Big", "field_0": "Amount", "op_0": ">=", "value_0": "100"},
             follow_redirects=True)
    assert b"created" in r.data
    v = tx_row(app)
    v["Amount"] = 500
    r = check(admin, app, v)
    assert b"Flagged for review" in r.data and b"Big" in r.data
    assert b"Rules hit" in r.data


def test_rule_validation(admin):
    r = post(admin, "/rules", {"action": "create", "name": "x", "field_0": "Amount", "op_0": ">=", "value_0": "abc"})
    assert b"must be a number" in r.data


def test_analyst_cannot_create_rules(admin):
    post(admin, "/users", {"action": "create", "username": "ana", "password": "Analyst@123", "role": "analyst"})
    logout(admin)
    login(admin, "ana", "Analyst@123")
    r = post(admin, "/rules", {"action": "create", "name": "x", "field_0": "Amount", "op_0": ">=", "value_0": "1"})
    assert r.status_code == 403


def test_blocked_card_flags_everything(admin, app):
    check(admin, app, tx_row(app), card_id="CARD-9999")
    r = post(admin, "/cards/CARD-9999/block", {"action": "block", "reason": "stolen"}, page="/cards/CARD-9999",
             follow_redirects=True)
    assert b"Card is blocked" in r.data
    r = check(admin, app, tx_row(app), card_id="CARD-9999")
    assert b"Flagged for review" in r.data and b"Blocked card" in r.data
    r = post(admin, "/cards/CARD-9999/block", {"action": "unblock"}, page="/cards/CARD-9999", follow_redirects=True)
    assert b"Block this card" in r.data
    assert b"CARD-9999" in admin.get("/cards").data


# ---------------- feedback, monitoring, reports ----------------
def test_missed_fraud_counts_in_monitoring(admin, app):
    r = check(admin, app, tx_row(app))
    tid = int(re.search(rb"<h1>#(\d+)", r.data).group(1))
    assert b"Report missed fraud" in r.data
    r = post(admin, f"/transactions/{tid}/review", {"decision": "missed"}, page=f"/transactions/{tid}",
             follow_redirects=True)
    assert b"reported as missed fraud" in r.data
    m = admin.get("/monitoring").data
    assert b"1 missed fraud reported" in m
    assert b"missed fraud" in admin.get("/notifications").data


def test_reports_and_csv(admin, app):
    check(admin, app, tx_row(app, "fraud"), reference="R-1", card_id="CARD-1")
    r = admin.get("/reports?start=2000-01-01&end=2100-01-01")
    assert r.status_code == 200 and b"Print / save as PDF" in r.data
    csv = admin.get("/reports/export.csv?start=2000-01-01&end=2100-01-01").data.decode("utf-8-sig")
    assert csv.splitlines()[0].startswith("transaction_id,created_utc") and "R-1" in csv and "CARD-1" in csv


# ---------------- 2FA ----------------
def test_two_factor_flow(admin, app):
    post(admin, "/profile", {"action": "2fa_start"})
    html = admin.get("/profile").data
    key = re.search(rb'id="totpkey" class="mono" value="([^"]+)"', html).group(1).decode().replace(" ", "")
    r = post(admin, "/profile", {"action": "2fa_confirm", "code": "000000"})
    assert b"t match" in r.data or totp.now_code(key) == "000000"
    r = post(admin, "/profile", {"action": "2fa_confirm", "code": totp.now_code(key)}, follow_redirects=True)
    assert b"Two-factor sign-in is on" in r.data
    logout(admin)
    r = login(admin, *ADMIN)
    assert b"Enter your 6-digit code" in r.data
    assert admin.get("/dashboard").status_code == 302          # not signed in yet
    r = post(admin, "/login/2fa", {"code": "123456" if totp.now_code(key) != "123456" else "654321"})
    assert b"t right" in r.data
    r = post(admin, "/login/2fa", {"code": totp.now_code(key)}, follow_redirects=True)
    assert b"Good to see you" in r.data
    r = post(admin, "/profile", {"action": "2fa_disable", "current": ADMIN[1]}, follow_redirects=True)
    assert b"Two-factor sign-in is off" in r.data


def test_totp_known_vector():
    # RFC 6238 test secret "12345678901234567890" in base32, T=59 -> 94287082 (8 digits) -> last 6 = 287082
    assert totp.now_code("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ", at=59) == "287082"


# ---------------- notifications & email ----------------
def test_test_email_failure_is_reported(admin):
    post(admin, "/settings", {"action": "save", "smtp_host": "127.0.0.1", "smtp_port": "1", "smtp_to": "a@b.c",
                              "email_enabled": "1"})
    post(admin, "/settings", {"action": "test"})
    assert b"Email could not be sent" in admin.get("/notifications").data


# ---------------- migration ----------------
def test_migrates_old_database(tmp_path):
    p = tmp_path / "old.db"
    con = sqlite3.connect(p)
    con.executescript("""
    CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, full_name TEXT, password_hash TEXT,
      role TEXT, active INTEGER DEFAULT 1, api_key TEXT, failed_logins INTEGER DEFAULT 0, locked_until TEXT,
      last_login TEXT, created_at TEXT);
    CREATE TABLE transactions(id INTEGER PRIMARY KEY, source TEXT CHECK(source IN ('manual','batch','api')),
      batch_id INTEGER, user_id INTEGER, reference TEXT, amount REAL, time REAL, features TEXT, probability REAL,
      risk TEXT, flagged INTEGER, status TEXT, note TEXT, reviewed_by INTEGER, reviewed_at TEXT, created_at TEXT);
    INSERT INTO transactions(source,user_id,amount,time,features,probability,risk,flagged,status,created_at)
      VALUES ('manual',1,10,0,'{}',0.1,'low',0,'cleared','2026-01-01 00:00:00');
    """)
    con.commit(); con.close()
    app = create_app({"DATABASE": str(p), "TESTING": True})
    con = sqlite3.connect(p)
    cols = {r[1] for r in con.execute("PRAGMA table_info(transactions)")}
    assert {"card_id", "rules"} <= cols
    assert {r[1] for r in con.execute("PRAGMA table_info(users)")} >= {"totp_secret", "notif_seen"}
    assert con.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1
    con.execute("INSERT INTO transactions(source,user_id,amount,time,features,probability,risk,flagged,status,created_at)"
                " VALUES ('stream',1,1,0,'{}',0,'low',0,'cleared','x')")
    assert app


# ---------------- retrain ----------------
def test_retrain_needs_labels(admin):
    r = post(admin, "/model/retrain", {}, page="/model", follow_redirects=True)
    assert b"Review at least" in r.data


def test_retrain_and_rollback(admin, app, tmp_path):
    for kind in ["fraud", "legit"] * 3:
        r = check(admin, app, tx_row(app, kind))
        tid = int(re.search(rb"<h1>#(\d+)", r.data).group(1))
        flagged = b"Flagged for review" in r.data
        decision = ("confirmed" if kind == "fraud" else "false_alarm") if flagged else "missed"
        if not flagged and kind == "legit":
            continue
        post(admin, f"/transactions/{tid}/review", {"decision": decision}, page=f"/transactions/{tid}")
    with app.app_context():
        assert app.labels_summary()["fraud"] >= 3
    # top up labels with false alarms via a broad rule
    post(admin, "/rules", {"action": "create", "name": "All", "field_0": "Amount", "op_0": ">=", "value_0": "0"})
    for _ in range(3):
        r = check(admin, app, tx_row(app))
        tid = int(re.search(rb"<h1>#(\d+)", r.data).group(1))
        post(admin, f"/transactions/{tid}/review", {"decision": "false_alarm"}, page=f"/transactions/{tid}")
    r = post(admin, "/model/retrain", {}, page="/model", follow_redirects=True)
    assert b"Retraining started" in r.data
    html = admin.get("/model").data
    assert b"Done" in html and b"Roll back" in html, _debug_runs(app)
    assert (tmp_path / "previous_model.joblib").exists()
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert metrics["split"]["analyst_labels"] >= 6
    assert b"Retraining finished" in admin.get("/notifications").data
    r = post(admin, "/model/rollback", {}, page="/model", follow_redirects=True)
    assert b"Switched back" in r.data
    assert app.scorer is not None


def _debug_runs(app):
    import sqlite3 as s
    return s.connect(app.config["DATABASE"]).execute("SELECT status, message, substr(log,-800) FROM model_runs").fetchall()
