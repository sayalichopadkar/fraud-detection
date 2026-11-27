"""Authentication, roles, CSRF protection, lockout and audit logging."""
import re
import secrets
from datetime import datetime, timedelta, timezone
from functools import wraps

from flask import abort, flash, g, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from .db import execute, now, query

MAX_FAILED = 5
LOCK_MINUTES = 10
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


# ---------- passwords ----------
def hash_password(pw: str) -> str:
    return generate_password_hash(pw, method="pbkdf2:sha256:600000")


def password_problem(pw: str) -> str | None:
    if len(pw) < 8:
        return "Password must be at least 8 characters."
    if not re.search(r"[A-Za-z]", pw) or not re.search(r"\d", pw):
        return "Password must contain both letters and numbers."
    return None


def username_problem(name: str) -> str | None:
    if not USERNAME_RE.match(name):
        return "Username must be 3–32 characters: letters, numbers, dot, dash or underscore."
    return None


# ---------- audit ----------
def audit(action: str, detail: str = "", user_id=None):
    uid = user_id if user_id is not None else (g.user["id"] if g.get("user") else None)
    execute("INSERT INTO audit(user_id, action, detail, ip, created_at) VALUES (?,?,?,?,?)",
            (uid, action, detail[:500], request.remote_addr, now()))


# ---------- login ----------
def _utc(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def attempt_login(username: str, password: str):
    """Returns (user_row, error_message)."""
    user = query("SELECT * FROM users WHERE username = ?", (username,), one=True)
    generic = "Incorrect username or password."
    if user is None:
        check_password_hash(hash_password("timing-equaliser"), password)  # same cost
        return None, generic
    if user["locked_until"] and _utc(user["locked_until"]) > datetime.now(timezone.utc):
        mins = int((_utc(user["locked_until"]) - datetime.now(timezone.utc)).total_seconds() // 60) + 1
        return None, f"Account locked after too many failed attempts. Try again in {mins} min."
    if not check_password_hash(user["password_hash"], password):
        fails = user["failed_attempts"] + 1
        locked = None
        if fails >= MAX_FAILED:
            locked = (datetime.now(timezone.utc) + timedelta(minutes=LOCK_MINUTES)).strftime("%Y-%m-%d %H:%M:%S")
            fails = 0
        execute("UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?", (fails, locked, user["id"]))
        audit("login_failed", username, user_id=user["id"])
        if locked:
            return None, f"Too many failed attempts. Account locked for {LOCK_MINUTES} minutes."
        return None, generic
    if not user["active"]:
        return None, "This account has been deactivated. Contact an administrator."
    execute("UPDATE users SET failed_attempts = 0, locked_until = NULL, last_login = ? WHERE id = ?",
            (now(), user["id"]))
    return user, None


def start_session(user):
    session.clear()                     # prevent session fixation
    session.permanent = True
    session["uid"] = user["id"]
    session["csrf"] = secrets.token_urlsafe(32)


def load_user():
    g.user = None
    uid = session.get("uid")
    if uid:
        user = query("SELECT * FROM users WHERE id = ?", (uid,), one=True)
        if user and user["active"]:
            g.user = user
        else:
            session.clear()


def login_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        if g.user is None:
            flash("Please sign in to continue.", "info")
            return redirect(url_for("login", next=request.path))
        return view(*a, **kw)
    return wrapped


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped(*a, **kw):
        if g.user["role"] != "admin":
            abort(403)
        return view(*a, **kw)
    return wrapped


# ---------- CSRF ----------
def csrf_token() -> str:
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


def check_csrf():
    if request.method == "POST" and not request.path.startswith("/api/"):
        sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
        if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
            abort(400, description="Your form expired. Reload the page and try again.")


# ---------- API keys ----------
def new_api_key() -> str:
    return "fs_" + secrets.token_urlsafe(30)


def user_from_api_key(key: str):
    if not key:
        return None
    return query("SELECT * FROM users WHERE api_key = ? AND active = 1", (key,), one=True)
