"""In-app notifications and optional email alerts (SMTP, standard library only)."""
import smtplib
import sqlite3
import threading
import time
from email.message import EmailMessage

from flask import current_app

from . import db as D

EMAIL_KEYS = ["email_enabled", "smtp_host", "smtp_port", "smtp_user", "smtp_password",
              "smtp_from", "smtp_to", "smtp_tls", "email_min_prob"]
THROTTLE_SECONDS = 30
_last_sent = {"t": 0.0}


def create(kind: str, message: str, level: str = "info", tx_id=None):
    D.execute("INSERT INTO notifications(kind, level, message, tx_id, created_at) VALUES (?,?,?,?,?)",
              (kind, level, message[:400], tx_id, D.now()))


def email_config() -> dict:
    cfg = {k: D.get_setting(k, "") for k in EMAIL_KEYS}
    cfg["email_enabled"] = cfg["email_enabled"] == "1"
    cfg["smtp_tls"] = cfg["smtp_tls"] != "0"
    cfg["smtp_port"] = int(cfg["smtp_port"] or 587)
    cfg["email_min_prob"] = float(cfg["email_min_prob"] or 0.9)
    return cfg


def _send(cfg: dict, subject: str, body: str, db_path: str):
    try:
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, cfg["smtp_from"] or cfg["smtp_user"], cfg["smtp_to"]
        msg.set_content(body)
        with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=15) as s:
            if cfg["smtp_tls"]:
                s.starttls()
            if cfg["smtp_user"]:
                s.login(cfg["smtp_user"], cfg["smtp_password"])
            s.send_message(msg)
        level, text = "info", f"Email sent to {cfg['smtp_to']}: {subject}"
    except Exception as e:
        level, text = "error", f"Email could not be sent ({type(e).__name__}: {e}). Check Settings → Email."
    with sqlite3.connect(db_path, timeout=15) as con:
        con.execute("INSERT INTO notifications(kind, level, message, created_at) VALUES (?,?,?,?)",
                    ("email", level, text[:400], D.now()))


def send_email(subject: str, body: str, force: bool = False) -> bool:
    """Send in the background. Returns False if email is off or throttled."""
    cfg = email_config()
    if not force and not cfg["email_enabled"]:
        return False
    if not cfg["smtp_host"] or not cfg["smtp_to"]:
        return False
    if not force and time.time() - _last_sent["t"] < THROTTLE_SECONDS:
        return False
    _last_sent["t"] = time.time()
    db_path = current_app.config["DATABASE"]
    if current_app.config.get("EMAIL_SYNC"):
        _send(cfg, subject, body, db_path)
    else:
        threading.Thread(target=_send, args=(cfg, subject, body, db_path), daemon=True).start()
    return True


def alert(tx_id: int, probability: float, amount: float, reference, card_id, rules, base_url: str):
    """Notification for one flagged transaction (+ email when it is above the email threshold)."""
    why = f"rules: {', '.join(rules)}" if rules else f"model score {probability:.1%}"
    ref = f" ({reference})" if reference else ""
    create("alert", f"Transaction #{tx_id}{ref} flagged · amount {amount:,.2f} · {why}", "alert", tx_id)
    cfg = email_config()
    if cfg["email_enabled"] and (probability >= cfg["email_min_prob"] or rules):
        send_email(f"[Fraud Sentinel] High-risk transaction #{tx_id}",
                   f"Transaction #{tx_id}{ref} was flagged.\n\n"
                   f"Fraud probability: {probability:.1%}\nAmount: {amount:,.2f}\n"
                   f"Card: {card_id or '-'}\nRules matched: {', '.join(rules) or '-'}\n\n"
                   f"Review it: {base_url}transactions/{tx_id}\n")
