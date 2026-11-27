"""End-to-end tests for the web app.   Run:  python -m pytest -q"""
import io
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webapp.app import create_app  # noqa: E402

ADMIN = ("boss", "Admin@123")


def token(html: bytes) -> str:
    return re.search(rb'name="csrf_token" value="([^"]+)"', html).group(1).decode()


def post(c, url, data, page=None, **kw):
    """POST with a fresh CSRF token scraped from `page` (or url)."""
    html = c.get(page or url).data
    data = {**data, "csrf_token": token(html)}
    return c.post(url, data=data, **kw)


@pytest.fixture()
def app(tmp_path):
    return create_app({"DATABASE": str(tmp_path / "t.db"), "TESTING": True})


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def admin(client):
    post(client, "/setup", {"username": ADMIN[0], "full_name": "Boss", "password": ADMIN[1], "confirm": ADMIN[1]})
    return client


def login(c, u, p):
    return post(c, "/login", {"username": u, "password": p}, follow_redirects=True)


def logout(c):
    return post(c, "/logout", {}, page="/dashboard", follow_redirects=True)


# ---------------- auth ----------------
def test_first_run_goes_to_setup(client):
    r = client.get("/login")
    assert r.status_code == 302 and "/setup" in r.headers["Location"]


def test_setup_validates_password(client):
    r = post(client, "/setup", {"username": "boss", "password": "short", "confirm": "short"})
    assert b"at least 8 characters" in r.data


def test_setup_creates_admin_and_logs_in(admin):
    r = admin.get("/dashboard")
    assert r.status_code == 200 and b"Good to see you" in r.data
    assert admin.get("/setup").status_code == 302           # setup closed afterwards


def test_protected_pages_need_login(client, admin):
    logout(admin)
    for url in ["/dashboard", "/alerts", "/check", "/batch", "/model", "/profile"]:
        r = client.get(url)
        assert r.status_code == 302 and "/login" in r.headers["Location"], url


def test_login_wrong_and_right_password(admin):
    logout(admin)
    assert b"Incorrect username or password" in login(admin, "boss", "nope12345").data
    assert b"Incorrect username or password" in login(admin, "ghost", "nope12345").data
    assert b"Good to see you" in login(admin, *ADMIN).data


def test_lockout_after_five_failures(admin):
    logout(admin)
    for _ in range(4):
        login(admin, "boss", "wrong1234")
    assert b"locked" in login(admin, "boss", "wrong1234").data
    assert b"locked" in login(admin, *ADMIN).data              # even correct pw is blocked


def test_csrf_required(admin):
    r = admin.post("/logout", data={})
    assert r.status_code == 400


def test_open_redirect_blocked(admin):
    logout(admin)
    html = admin.get("/login").data
    r = admin.post("/login?next=//evil.com", data={"username": "boss", "password": ADMIN[1], "csrf_token": token(html)})
    assert r.headers["Location"].endswith("/dashboard")


def test_register_needs_approval_then_works(admin):
    logout(admin)
    r = post(admin, "/register", {"username": "priya", "full_name": "Priya", "password": "Analyst@1", "confirm": "Analyst@1"},
             follow_redirects=True)
    assert b"administrator must approve" in r.data
    assert b"deactivated" in login(admin, "priya", "Analyst@1").data
    login(admin, *ADMIN)
    uid = re.search(rb'name="user_id" value="(\d+)"', admin.get("/users").data).group(1).decode()
    post(admin, "/users", {"action": "toggle", "user_id": uid})
    logout(admin)
    assert b"Good to see you" in login(admin, "priya", "Analyst@1").data
    assert admin.get("/users").status_code == 403              # analyst can't manage users
    assert admin.get("/audit").status_code == 403


def test_security_headers(admin):
    r = admin.get("/dashboard")
    assert r.headers["X-Frame-Options"] == "DENY" and "default-src 'self'" in r.headers["Content-Security-Policy"]


# ---------------- scoring flow ----------------
def test_check_fraud_sample_flags_and_review(admin, app):
    row = app.samples[app.samples.Class == 1].iloc[0]
    data = {f: row[f] for f in app.scorer.features}
    data["reference"] = "TXN-T1"
    r = post(admin, "/check", data, follow_redirects=True)
    assert r.status_code == 200 and b"TXN-T1" in r.data
    assert b"Why this score" in r.data
    tid = re.search(rb"/transactions/(\d+)/review", r.data)
    if tid:                                                    # flagged -> review it
        r = post(admin, f"/transactions/{tid.group(1).decode()}/review", {"decision": "confirmed", "note": "phoned"},
                 page=f"/transactions/{tid.group(1).decode()}", follow_redirects=True)
        assert b"confirmed as fraud" in r.data


def test_check_rejects_bad_input(admin, app):
    data = {f: "1" for f in app.scorer.features}
    data["V3"] = "abc"
    assert b"Non-numeric" in post(admin, "/check", data).data
    data["V3"], data["Amount"] = "1", "-5"
    assert b"cannot be negative" in post(admin, "/check", data).data


def test_batch_upload_and_download(admin):
    csv_bytes = admin.get("/sample.csv").data
    assert csv_bytes.startswith(b"reference,card_id,Time,V1")
    r = post(admin, "/batch", {"file": (io.BytesIO(csv_bytes), "sample.csv")},
             content_type="multipart/form-data", follow_redirects=True)
    assert b"Scored 500 transactions" in r.data
    bid = re.search(rb"/batch/(\d+)/download", r.data).group(1).decode()
    out = admin.get(f"/batch/{bid}/download")
    assert out.mimetype == "text/csv" and out.data.count(b"\n") == 501
    assert b"TXN-100000" in out.data
    assert admin.get("/alerts?status=all").status_code == 200
    assert admin.get("/transactions").status_code == 200


def test_batch_rejects_wrong_columns(admin):
    r = post(admin, "/batch", {"file": (io.BytesIO(b"a,b\n1,2\n"), "x.csv")}, content_type="multipart/form-data")
    assert b"Missing required column" in r.data
    r = post(admin, "/batch", {"file": (io.BytesIO(b"hello"), "x.txt")}, content_type="multipart/form-data")
    assert b"Only .csv" in r.data


def test_threshold_change(admin):
    r = post(admin, "/model/threshold", {"threshold": "0.6"}, page="/model", follow_redirects=True)
    assert b"Alert threshold set to 0.600" in r.data
    r = post(admin, "/model/threshold", {"threshold": "7"}, page="/model", follow_redirects=True)
    assert b"between 0.001 and 0.999" in r.data


# ---------------- API ----------------
def test_api(admin, app):
    assert admin.post("/api/v1/predict", json={}).status_code == 401
    post(admin, "/profile", {"action": "api_key"})
    key = re.search(rb'id="apikey" value="([^"]+)"', admin.get("/profile").data).group(1).decode()
    rows = app.samples.head(3)
    body = {"transactions": [{"reference": f"API-{i}", **{f: float(r[f]) for f in app.scorer.features}}
                             for i, (_, r) in enumerate(rows.iterrows())]}
    r = admin.post("/api/v1/predict", json=body, headers={"X-API-Key": key})
    assert r.status_code == 200
    res = r.get_json()["results"]
    assert len(res) == 3 and res[0]["reference"] == "API-0" and 0 <= res[0]["fraud_probability"] <= 1
    assert admin.post("/api/v1/predict", json={"Amount": 1}, headers={"X-API-Key": key}).status_code == 422
    assert admin.post("/api/v1/predict", data="x", headers={"X-API-Key": key}).status_code == 400
    assert admin.get("/api/v1/health").get_json()["model_loaded"] is True
