"""Fraud Sentinel web app: login -> score transactions -> review alerts."""
import csv
import io
import json
import os
import secrets
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from flask import (Flask, Response, abort, flash, g, jsonify, redirect,
                   render_template, request, session, url_for)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from . import db as D                                       # noqa: E402
from . import notify, totp                                  # noqa: E402
from . import rules as R                                    # noqa: E402
from .scoring import MODEL_PATH, ModelNotTrained, Scorer    # noqa: E402
from .security import (admin_required, attempt_login, audit, check_csrf,  # noqa: E402
                       csrf_token, hash_password, load_user, login_required,
                       new_api_key, password_problem, start_session,
                       user_from_api_key, username_problem)

MAX_BATCH_ROWS = 50_000
MAX_API_ROWS = 1_000


def _secret_key(instance: Path) -> str:
    if os.environ.get("FRAUD_SECRET_KEY"):
        return os.environ["FRAUD_SECRET_KEY"]
    f = instance / "secret_key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


def create_app(test_config: dict | None = None) -> Flask:
    instance = ROOT / "instance"
    instance.mkdir(exist_ok=True)
    app = Flask(__name__, instance_path=str(instance))
    app.config.update(
        SECRET_KEY=_secret_key(instance),
        DATABASE=str(instance / "fraud_sentinel.db"),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("FRAUD_SECURE_COOKIES") == "1",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
        MODEL_PATH=str(MODEL_PATH),
        OUTPUT_DIR=str(ROOT / "outputs"),
    )
    if test_config:
        app.config.update(test_config)

    D.init_db(app)
    app.scorer = None
    app.model_error = None
    load_model(app)

    from src.data_loader import make_synthetic
    app.samples = make_synthetic(n_rows=3000, fraud_rate=0.02, seed=7)

    register_hooks(app)
    register_routes(app)
    from .features import register_feature_routes
    register_feature_routes(app)
    return app


def load_model(app):
    try:
        app.scorer = Scorer(Path(app.config["MODEL_PATH"]))
        app.model_error = None
    except ModelNotTrained as e:
        app.scorer, app.model_error = None, str(e)
        app.logger.warning(str(e))


# ====================================================================
def register_hooks(app):
    @app.before_request
    def _before():
        load_user()
        check_csrf()

    @app.after_request
    def _headers(resp):
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src https://fonts.gstatic.com; script-src 'self' 'unsafe-inline'; img-src 'self' data:")
        return resp

    @app.context_processor
    def _ctx():
        pending = notif = 0
        if g.get("user"):
            pending = D.query("SELECT COUNT(*) c FROM transactions WHERE status='pending'", one=True)["c"]
            notif = D.query("SELECT COUNT(*) c FROM notifications WHERE id > ?",
                            (g.user["notif_seen"],), one=True)["c"]
        return {"csrf_token": csrf_token, "pending_count": pending, "notif_count": notif,
                "model_ready": app.scorer is not None, "model_error": app.model_error,
                "describe_rule": R.describe}

    @app.template_filter("num")
    def _num(v, d=0):
        return f"{v:,.{d}f}"

    @app.template_filter("fromjson")
    def _fromjson(v):
        try:
            return json.loads(v) if v else []
        except ValueError:
            return []

    @app.template_filter("pct")
    def _pct(v, d=1):
        return f"{v * 100:.{d}f}%"

    def err(code, title, default_msg):
        def handler(e):
            msg = getattr(e, "description", None) or default_msg
            if request.path.startswith("/api/"):
                return jsonify(error=msg), code
            return render_template("error.html", code=code, title=title, message=msg), code
        return handler

    app.register_error_handler(400, err(400, "Bad request", "The request could not be processed."))
    app.register_error_handler(403, err(403, "Not allowed", "Your role does not have access to this page."))
    app.register_error_handler(404, err(404, "Page not found", "That page does not exist."))
    app.register_error_handler(413, err(413, "File too large", "Uploads are limited to 10 MB."))
    app.register_error_handler(503, err(503, "Model unavailable", "The model is not loaded."))


# ====================================================================
def threshold(app) -> float:
    return float(D.get_setting("threshold", app.scorer.default_threshold))


def find_col(df, names):
    for c in df.columns:
        if str(c).lower().replace(" ", "_") in names:
            return c
    return None


def find_ref_col(df):
    return find_col(df, ("reference", "transaction_id", "transactionid", "txn_id", "id"))


def find_card_col(df):
    return find_col(df, ("card_id", "card", "cardid", "card_number"))


def store(app, df: pd.DataFrame, source: str, batch_id=None, ref_col=None, card_col=None,
          notify_each=True) -> list[int]:
    """Score a dataframe (model + rules + blocked cards) and persist every row."""
    proba, _ = app.scorer.score(df)
    thr = threshold(app)
    feats = app.scorer.features
    ts, uid = D.now(), g.user["id"]
    active_rules = R.load_active(D.query)
    blocked = {r["card_id"] for r in D.query("SELECT card_id FROM blocked_cards")}
    rows, hits, flagged_rows = [], {}, []
    for i, p in enumerate(proba):
        r = df.iloc[i]
        feat = {f: float(r[f]) for f in feats}
        card = str(r[card_col]).strip()[:40] if card_col and pd.notna(r[card_col]) else None
        matched = R.evaluate(active_rules, feat)
        if card and card in blocked:
            matched.append("Blocked card")
        for m in matched:
            hits[m] = hits.get(m, 0) + 1
        flagged = int(p >= thr or bool(matched))
        risk = "high" if matched else Scorer.risk(p, thr)
        ref = str(r[ref_col])[:64] if ref_col and pd.notna(r[ref_col]) else None
        rows.append((source, batch_id, uid, ref, card, float(r["Amount"]), float(r["Time"]),
                     json.dumps(feat), float(p), risk, flagged,
                     json.dumps(matched) if matched else None,
                     "pending" if flagged else "cleared", ts))
        if flagged:
            flagged_rows.append((i, float(p), float(r["Amount"]), ref, card, matched))
    con = D.get_db()
    con.commit()
    con.execute("BEGIN IMMEDIATE")      # lock so the id range below is ours alone
    start = con.execute("SELECT COALESCE(MAX(id), 0) m FROM transactions").fetchone()["m"]
    con.executemany(
        "INSERT INTO transactions(source,batch_id,user_id,reference,card_id,amount,time,features,"
        "probability,risk,flagged,rules,status,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    for name, n in hits.items():
        con.execute("UPDATE rules SET hits = hits + ? WHERE name = ?", (n, name))
    con.commit()
    ids = list(range(start + 1, start + 1 + len(rows)))
    base = request.host_url if request else "/"
    if notify_each:
        for i, p, amt, ref, card, matched in flagged_rows[:20]:
            notify.alert(ids[i], p, amt, ref, card, matched, base)
    return ids


def card_for(i: int) -> str:
    """Demo card ids: 60 cards, so each card gets a history."""
    return f"CARD-{1001 + (i * 7) % 60}"


def need_model(app):
    if app.scorer is None:
        abort(503, description="Model not trained yet. Run `python main.py`, then restart the app.")


# ====================================================================
def register_routes(app):

    # ---------------- auth ----------------
    @app.route("/")
    def index():
        return redirect(url_for("dashboard" if g.user else "login"))

    @app.route("/setup", methods=["GET", "POST"])
    def setup():
        """First run: create the administrator account."""
        if D.query("SELECT COUNT(*) c FROM users", one=True)["c"] > 0:
            return redirect(url_for("login"))
        error = None
        if request.method == "POST":
            name = request.form.get("username", "").strip()
            full = request.form.get("full_name", "").strip()
            pw, pw2 = request.form.get("password", ""), request.form.get("confirm", "")
            error = username_problem(name) or password_problem(pw) or \
                (pw != pw2 and "Passwords do not match.") or None
            if not error:
                uid = D.execute("INSERT INTO users(username,full_name,password_hash,role,created_at) "
                                "VALUES (?,?,?,?,?)", (name, full, hash_password(pw), "admin", D.now()))
                audit("setup_admin", name, user_id=uid)
                start_session(D.query("SELECT * FROM users WHERE id=?", (uid,), one=True))
                flash("Administrator account created. Welcome to Fraud Sentinel.", "ok")
                return redirect(url_for("dashboard"))
        return render_template("auth.html", mode="setup", error=error)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if D.query("SELECT COUNT(*) c FROM users", one=True)["c"] == 0:
            return redirect(url_for("setup"))
        if g.user:
            return redirect(url_for("dashboard"))
        error = None
        if request.method == "POST":
            user, error = attempt_login(request.form.get("username", "").strip(),
                                        request.form.get("password", ""))
            if user:
                nxt = request.args.get("next", "")
                nxt = nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("dashboard")
                if user["totp_secret"]:             # second step: authenticator code
                    session.clear()
                    session.update(pending_2fa=user["id"], pending_at=datetime.now(timezone.utc).timestamp(),
                                   pending_next=nxt, pending_tries=0)
                    return redirect(url_for("login_2fa"))
                start_session(user)
                g.user = user
                audit("login")
                return redirect(nxt)
        return render_template("auth.html", mode="login", error=error)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        """Self sign-up creates an inactive analyst account an admin must approve."""
        error = None
        if request.method == "POST":
            name = request.form.get("username", "").strip()
            full = request.form.get("full_name", "").strip()
            pw, pw2 = request.form.get("password", ""), request.form.get("confirm", "")
            error = username_problem(name) or password_problem(pw) or \
                (pw != pw2 and "Passwords do not match.") or None
            if not error and D.query("SELECT 1 FROM users WHERE username=?", (name,), one=True):
                error = "That username is taken."
            if not error:
                uid = D.execute("INSERT INTO users(username,full_name,password_hash,role,active,created_at) "
                                "VALUES (?,?,?,?,0,?)", (name, full, hash_password(pw), "analyst", D.now()))
                audit("register", name, user_id=uid)
                flash("Account requested. An administrator must approve it before you can sign in.", "ok")
                return redirect(url_for("login"))
        return render_template("auth.html", mode="register", error=error)

    @app.route("/logout", methods=["POST"])
    def logout():
        if g.user:
            audit("logout")
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("login"))

    # ---------------- dashboard ----------------
    @app.route("/dashboard")
    @login_required
    def dashboard():
        s = D.query("""SELECT COUNT(*) total, COALESCE(SUM(flagged),0) flagged,
                       COALESCE(SUM(status='pending'),0) pending,
                       COALESCE(SUM(status='confirmed'),0) confirmed,
                       COALESCE(SUM(status='false_alarm'),0) false_alarm,
                       COALESCE(SUM(CASE WHEN status='confirmed' THEN amount END),0) fraud_amount
                       FROM transactions""", one=True)
        days = []
        today = datetime.now(timezone.utc).date()
        counts = {r["d"]: r for r in D.query(
            "SELECT substr(created_at,1,10) d, COUNT(*) n, SUM(flagged) f FROM transactions "
            "WHERE created_at >= ? GROUP BY d", ((today - timedelta(days=13)).isoformat(),))}
        for k in range(13, -1, -1):
            d = (today - timedelta(days=k)).isoformat()
            r = counts.get(d)
            days.append({"d": d[5:], "n": r["n"] if r else 0, "f": (r["f"] or 0) if r else 0})
        recent = D.query("SELECT t.*, u.username FROM transactions t JOIN users u ON u.id=t.user_id "
                         "WHERE flagged=1 ORDER BY t.id DESC LIMIT 6")
        reviewed = s["confirmed"] + s["false_alarm"]
        return render_template("dashboard.html", s=s, days=days, recent=recent,
                               max_n=max([x["n"] for x in days] + [1]),
                               hit_rate=(s["confirmed"] / reviewed) if reviewed else None,
                               thr=threshold(app) if app.scorer else None)

    # ---------------- single check ----------------
    @app.route("/check", methods=["GET", "POST"])
    @login_required
    def check():
        need_model(app)
        feats = app.scorer.features
        values, error = {f: "" for f in feats}, None
        kind = request.args.get("sample")
        if kind in ("legit", "fraud"):
            # Demo buttons: a known fraud the model catches / a normal one it clears
            if "_p" not in app.samples:
                app.samples["_p"], _ = app.scorer.score(app.samples)
            thr = threshold(app)
            s = app.samples
            pool = s[(s.Class == 1) & (s._p >= thr)] if kind == "fraud" else s[(s.Class == 0) & (s._p < thr / 2)]
            if pool.empty:
                pool = s[s.Class == (1 if kind == "fraud" else 0)]
            row = pool.sample(1).iloc[0]
            values = {f: round(float(row[f]), 4) for f in feats}
        if request.method == "POST":
            values = {f: request.form.get(f, "").strip() for f in feats}
            ref = request.form.get("reference", "").strip()
            card = request.form.get("card_id", "").strip()
            try:
                df = pd.DataFrame([values])
                df["reference"] = ref or None
                df["card_id"] = card or None
                tid = store(app, df, "manual", ref_col="reference" if ref else None,
                            card_col="card_id" if card else None)[0]
                audit("score_manual", f"tx {tid}")
                return redirect(url_for("transaction", tid=tid))
            except ValueError as e:
                error = str(e)
        return render_template("check.html", feats=feats, values=values, error=error)

    @app.route("/transactions/<int:tid>")
    @login_required
    def transaction(tid):
        t = D.query("""SELECT t.*, u.username, r.username reviewer FROM transactions t
                       JOIN users u ON u.id=t.user_id LEFT JOIN users r ON r.id=t.reviewed_by
                       WHERE t.id=?""", (tid,), one=True)
        if t is None:
            abort(404)
        reasons = []
        if app.scorer:
            raw = json.loads(t["features"])
            df = pd.DataFrame([raw])
            _, Xs = app.scorer.score(df)
            reasons = app.scorer.explain(Xs[0])
        return render_template("transaction.html", t=t, reasons=reasons,
                               thr=threshold(app) if app.scorer else None)

    @app.route("/transactions/<int:tid>/review", methods=["POST"])
    @login_required
    def review(tid):
        t = D.query("SELECT * FROM transactions WHERE id=?", (tid,), one=True)
        if t is None:
            abort(404)
        decision = request.form.get("decision")
        if decision not in ("confirmed", "false_alarm", "pending", "missed"):
            abort(400, description="Choose a valid review decision.")
        if decision == "missed":                # a cleared transaction that turned out to be fraud
            if t["flagged"]:
                abort(400, description="Only cleared transactions can be reported as missed fraud.")
            status = "confirmed"
        elif decision == "pending":
            status = "pending" if t["flagged"] else "cleared"
        else:
            if not t["flagged"]:
                abort(400, description="Use 'Report missed fraud' for transactions the model cleared.")
            status = decision
        note = request.form.get("note", "").strip()[:500]
        reviewing = status in ("confirmed", "false_alarm")
        D.execute("UPDATE transactions SET status=?, note=?, reviewed_by=?, reviewed_at=? WHERE id=?",
                  (status, note or None, g.user["id"] if reviewing else None,
                   D.now() if reviewing else None, tid))
        audit("review", f"tx {tid} -> {decision}")
        if decision == "missed":
            notify.create("missed", f"Transaction #{tid} reported as missed fraud by {g.user['username']}.",
                          "alert", tid)
        label = {"confirmed": "confirmed as fraud", "false_alarm": "marked as a false alarm",
                 "pending": "reopened", "missed": "reported as missed fraud"}[decision]
        flash(f"Transaction #{tid} {label}.", "ok")
        nxt = request.form.get("next", "")
        return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("transaction", tid=tid))

    # ---------------- alerts ----------------
    @app.route("/alerts")
    @login_required
    def alerts():
        status = request.args.get("status", "pending")
        risk = request.args.get("risk", "")
        q = request.args.get("q", "").strip()
        where, args = ["flagged=1"], []
        if status in ("pending", "confirmed", "false_alarm"):
            where.append("status=?"); args.append(status)
        if risk in ("high", "medium"):
            where.append("risk=?"); args.append(risk)
        if q:
            where.append("(reference LIKE ? OR CAST(t.id AS TEXT)=?)"); args += [f"%{q}%", q.lstrip("#")]
        page = max(int(request.args.get("page", 1) or 1), 1)
        per = 25
        total = D.query(f"SELECT COUNT(*) c FROM transactions t WHERE {' AND '.join(where)}", args, one=True)["c"]
        rows = D.query(f"""SELECT t.*, u.username FROM transactions t JOIN users u ON u.id=t.user_id
                           WHERE {' AND '.join(where)} ORDER BY probability DESC, t.id DESC
                           LIMIT ? OFFSET ?""", args + [per, (page - 1) * per])
        counts = {r["status"]: r["c"] for r in D.query(
            "SELECT status, COUNT(*) c FROM transactions WHERE flagged=1 GROUP BY status")}
        return render_template("alerts.html", rows=rows, status=status, risk=risk, q=q,
                               page=page, pages=max((total + per - 1) // per, 1), total=total, counts=counts)

    @app.route("/transactions")
    @login_required
    def transactions():
        page = max(int(request.args.get("page", 1) or 1), 1)
        per = 50
        total = D.query("SELECT COUNT(*) c FROM transactions", one=True)["c"]
        rows = D.query("SELECT t.*, u.username FROM transactions t JOIN users u ON u.id=t.user_id "
                       "ORDER BY t.id DESC LIMIT ? OFFSET ?", (per, (page - 1) * per))
        return render_template("transactions.html", rows=rows, page=page,
                               pages=max((total + per - 1) // per, 1), total=total)

    # ---------------- batch ----------------
    @app.route("/batch", methods=["GET", "POST"])
    @login_required
    def batch():
        need_model(app)
        error = None
        if request.method == "POST":
            f = request.files.get("file")
            if not f or not f.filename:
                error = "Choose a CSV file to upload."
            elif not f.filename.lower().endswith(".csv"):
                error = "Only .csv files are supported."
            else:
                try:
                    df = pd.read_csv(f)
                    if df.empty:
                        raise ValueError("The file has no rows.")
                    if len(df) > MAX_BATCH_ROWS:
                        raise ValueError(f"Limit is {MAX_BATCH_ROWS:,} rows per upload; this file has {len(df):,}.")
                    app.scorer.validate(df)
                    bid = D.execute("INSERT INTO batches(user_id,filename,rows,flagged,created_at) VALUES (?,?,?,?,?)",
                                    (g.user["id"], Path(f.filename).name[:120], len(df), 0, D.now()))
                    store(app, df, "batch", batch_id=bid, ref_col=find_ref_col(df),
                          card_col=find_card_col(df), notify_each=False)
                    n_flag = D.query("SELECT COUNT(*) c FROM transactions WHERE batch_id=? AND flagged=1",
                                     (bid,), one=True)["c"]
                    D.execute("UPDATE batches SET flagged=? WHERE id=?", (n_flag, bid))
                    if n_flag:
                        notify.create("batch", f"Batch #{bid} ({Path(f.filename).name[:60]}): {n_flag:,} of "
                                      f"{len(df):,} transactions flagged.", "alert")
                        notify.send_email(f"[Fraud Sentinel] Batch #{bid}: {n_flag} flagged",
                                          f"{n_flag} of {len(df)} transactions in {f.filename} were flagged.\n"
                                          f"Review: {request.host_url}batch/{bid}\n")
                    audit("batch_upload", f"batch {bid}: {len(df)} rows, {n_flag} flagged")
                    flash(f"Scored {len(df):,} transactions. {n_flag:,} flagged for review.", "ok")
                    return redirect(url_for("batch_detail", bid=bid))
                except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as e:
                    error = f"Could not process file: {e}"
        batches = D.query("SELECT b.*, u.username FROM batches b JOIN users u ON u.id=b.user_id "
                          "ORDER BY b.id DESC LIMIT 20")
        return render_template("batch.html", batches=batches, error=error,
                               feats=app.scorer.features, max_rows=MAX_BATCH_ROWS)

    @app.route("/batch/<int:bid>")
    @login_required
    def batch_detail(bid):
        b = D.query("SELECT b.*, u.username FROM batches b JOIN users u ON u.id=b.user_id WHERE b.id=?",
                    (bid,), one=True)
        if b is None:
            abort(404)
        rows = D.query("SELECT * FROM transactions WHERE batch_id=? AND flagged=1 "
                       "ORDER BY probability DESC LIMIT 100", (bid,))
        dist = D.query("SELECT risk, COUNT(*) c FROM transactions WHERE batch_id=? GROUP BY risk", (bid,))
        return render_template("batch_detail.html", b=b, rows=rows, dist={r["risk"]: r["c"] for r in dist})

    @app.route("/batch/<int:bid>/download")
    @login_required
    def batch_download(bid):
        if D.query("SELECT 1 FROM batches WHERE id=?", (bid,), one=True) is None:
            abort(404)
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["transaction_id", "reference", "card_id", "amount", "time", "fraud_probability",
                    "risk", "flagged", "rules", "status"])
        for r in D.query("SELECT * FROM transactions WHERE batch_id=? ORDER BY id", (bid,)):
            w.writerow([r["id"], r["reference"] or "", r["card_id"] or "", r["amount"], r["time"],
                        round(r["probability"], 5), r["risk"], r["flagged"],
                        "; ".join(json.loads(r["rules"])) if r["rules"] else "", r["status"]])
        audit("batch_download", f"batch {bid}")
        return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=scored_batch_{bid}.csv"})

    @app.route("/sample.csv")
    @login_required
    def sample_csv():
        df = app.samples.sample(500, random_state=1).drop(columns=["Class", "_p"], errors="ignore").reset_index(drop=True)
        df.insert(0, "reference", [f"TXN-{100000 + i}" for i in range(len(df))])
        df.insert(1, "card_id", [card_for(i) for i in range(len(df))])
        return Response(df.to_csv(index=False), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=sample_transactions.csv"})

    # ---------------- model ----------------
    @app.route("/model")
    @login_required
    def model():
        mpath = Path(app.config["OUTPUT_DIR"]) / "metrics.json"
        metrics = json.loads(mpath.read_text()) if mpath.exists() else None
        runs = D.query("""SELECT r.*, u.username FROM model_runs r LEFT JOIN users u ON u.id=r.user_id
                          ORDER BY r.id DESC LIMIT 10""")
        running = any(r["status"] == "running" for r in runs)
        labels = app.labels_summary() if hasattr(app, "labels_summary") else {"fraud": 0, "legit": 0, "missed": 0}
        has_prev = Path(app.config["MODEL_PATH"]).with_name("previous_model.joblib").exists()
        return render_template("model.html", metrics=metrics, scorer=app.scorer,
                               thr=threshold(app) if app.scorer else None, runs=runs, running=running,
                               labels=labels, has_prev=has_prev)

    @app.route("/model/threshold", methods=["POST"])
    @admin_required
    def set_threshold():
        need_model(app)
        try:
            v = float(request.form.get("threshold", ""))
            if not 0.001 <= v <= 0.999:
                raise ValueError
        except ValueError:
            flash("Threshold must be a number between 0.001 and 0.999.", "error")
            return redirect(url_for("model"))
        if request.form.get("reset"):
            v = app.scorer.default_threshold
        old = threshold(app)
        D.set_setting("threshold", round(v, 4))
        audit("threshold_change", f"{old:.4f} -> {v:.4f}")
        flash(f"Alert threshold set to {v:.3f}. Applies to newly scored transactions.", "ok")
        return redirect(url_for("model"))

    # ---------------- users / profile ----------------
    @app.route("/users", methods=["GET", "POST"])
    @admin_required
    def users():
        error = None
        if request.method == "POST":
            action, uid = request.form.get("action"), request.form.get("user_id", type=int)
            target = D.query("SELECT * FROM users WHERE id=?", (uid,), one=True) if uid else None
            if action == "create":
                name = request.form.get("username", "").strip()
                pw = request.form.get("password", "")
                role = request.form.get("role", "analyst")
                error = username_problem(name) or password_problem(pw) or \
                    (role not in ("admin", "analyst") and "Invalid role.") or None
                if not error and D.query("SELECT 1 FROM users WHERE username=?", (name,), one=True):
                    error = "That username is taken."
                if not error:
                    D.execute("INSERT INTO users(username,full_name,password_hash,role,created_at) VALUES (?,?,?,?,?)",
                              (name, request.form.get("full_name", "").strip(), hash_password(pw), role, D.now()))
                    audit("user_create", f"{name} ({role})")
                    flash(f"User {name} created.", "ok")
                    return redirect(url_for("users"))
            elif target is None:
                abort(404)
            elif target["id"] == g.user["id"] and action in ("toggle", "role"):
                flash("You cannot deactivate or change the role of your own account.", "error")
                return redirect(url_for("users"))
            elif action == "toggle":
                D.execute("UPDATE users SET active = 1 - active, failed_attempts=0, locked_until=NULL WHERE id=?", (uid,))
                audit("user_toggle", f"{target['username']} -> {'inactive' if target['active'] else 'active'}")
                flash(f"{target['username']} {'deactivated' if target['active'] else 'activated'}.", "ok")
                return redirect(url_for("users"))
            elif action == "role":
                new = "analyst" if target["role"] == "admin" else "admin"
                D.execute("UPDATE users SET role=? WHERE id=?", (new, uid))
                audit("user_role", f"{target['username']} -> {new}")
                flash(f"{target['username']} is now {new}.", "ok")
                return redirect(url_for("users"))
            elif action == "reset_2fa":
                D.execute("UPDATE users SET totp_secret=NULL WHERE id=?", (uid,))
                audit("user_reset_2fa", target["username"])
                flash(f"Two-factor sign-in turned off for {target['username']}. They can set it up again.", "ok")
                return redirect(url_for("users"))
            elif action == "reset":
                temp = "Temp" + secrets.token_hex(3) + "9"
                D.execute("UPDATE users SET password_hash=?, failed_attempts=0, locked_until=NULL WHERE id=?",
                          (hash_password(temp), uid))
                audit("user_reset_password", target["username"])
                flash(f"Temporary password for {target['username']}: {temp} (share it securely; they should change it).", "ok")
                return redirect(url_for("users"))
        rows = D.query("SELECT * FROM users ORDER BY active ASC, id ASC")
        return render_template("users.html", rows=rows, error=error)

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        from werkzeug.security import check_password_hash
        error = None
        if request.method == "POST":
            action = request.form.get("action")
            if action == "password":
                cur, pw, pw2 = (request.form.get(k, "") for k in ("current", "password", "confirm"))
                if not check_password_hash(g.user["password_hash"], cur):
                    error = "Current password is incorrect."
                else:
                    error = password_problem(pw) or (pw != pw2 and "New passwords do not match.") or None
                if not error:
                    D.execute("UPDATE users SET password_hash=? WHERE id=?", (hash_password(pw), g.user["id"]))
                    audit("password_change")
                    flash("Password updated.", "ok")
                    return redirect(url_for("profile"))
            elif action == "2fa_start":
                session["totp_setup"] = totp.new_secret()
                return redirect(url_for("profile") + "#twofa")
            elif action == "2fa_confirm":
                secret = session.get("totp_setup")
                if not secret:
                    error = "Start the setup again."
                elif not totp.verify(secret, request.form.get("code", "")):
                    error = "That code didn't match. Check the time on your phone and try the newest code."
                else:
                    D.execute("UPDATE users SET totp_secret=? WHERE id=?", (secret, g.user["id"]))
                    session.pop("totp_setup", None)
                    audit("2fa_enable")
                    flash("Two-factor sign-in is on. You'll be asked for a code each time you sign in.", "ok")
                    return redirect(url_for("profile"))
            elif action == "2fa_cancel":
                session.pop("totp_setup", None)
                return redirect(url_for("profile"))
            elif action == "2fa_disable":
                if not check_password_hash(g.user["password_hash"], request.form.get("current", "")):
                    error = "Enter your current password to turn off two-factor sign-in."
                else:
                    D.execute("UPDATE users SET totp_secret=NULL WHERE id=?", (g.user["id"],))
                    audit("2fa_disable")
                    flash("Two-factor sign-in is off.", "ok")
                    return redirect(url_for("profile"))
            elif action == "api_key":
                D.execute("UPDATE users SET api_key=? WHERE id=?", (new_api_key(), g.user["id"]))
                audit("api_key_generate")
                flash("New API key generated. The old key no longer works.", "ok")
                return redirect(url_for("profile"))
            elif action == "revoke":
                D.execute("UPDATE users SET api_key=NULL WHERE id=?", (g.user["id"],))
                audit("api_key_revoke")
                flash("API key revoked.", "ok")
                return redirect(url_for("profile"))
        setup = session.get("totp_setup")
        return render_template("profile.html", error=error, feats=app.scorer.features if app.scorer else [],
                               totp_setup=setup, totp_pretty=totp.pretty(setup) if setup else None,
                               totp_uri=totp.uri(setup, g.user["username"]) if setup else None)

    @app.route("/audit")
    @admin_required
    def audit_log():
        rows = D.query("SELECT a.*, u.username FROM audit a LEFT JOIN users u ON u.id=a.user_id "
                       "ORDER BY a.id DESC LIMIT 200")
        return render_template("audit.html", rows=rows)

    # ---------------- REST API ----------------
    @app.route("/api/v1/health")
    def api_health():
        return jsonify(status="ok", model_loaded=app.scorer is not None)

    @app.route("/api/v1/predict", methods=["POST"])
    def api_predict():
        user = user_from_api_key(request.headers.get("X-API-Key", ""))
        if user is None:
            return jsonify(error="Missing or invalid X-API-Key header."), 401
        if app.scorer is None:
            return jsonify(error="Model not trained."), 503
        g.user = user
        body = request.get_json(silent=True)
        if body is None:
            return jsonify(error="Body must be JSON."), 400
        items = body.get("transactions", [body]) if isinstance(body, dict) else body
        if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
            return jsonify(error="Send one transaction object or {\"transactions\": [...]}."), 400
        if len(items) > MAX_API_ROWS:
            return jsonify(error=f"At most {MAX_API_ROWS} transactions per request."), 413
        df = pd.DataFrame(items)
        try:
            ids = store(app, df, "api", ref_col=find_ref_col(df), card_col=find_card_col(df))
        except ValueError as e:
            return jsonify(error=str(e)), 422
        out = D.query(f"SELECT id, reference, probability, risk, flagged FROM transactions "
                      f"WHERE id IN ({','.join('?' * len(ids))}) ORDER BY id", ids)
        audit("api_predict", f"{len(ids)} tx")
        return jsonify(threshold=threshold(app), results=[
            {"transaction_id": r["id"], "reference": r["reference"],
             "fraud_probability": round(r["probability"], 5), "risk": r["risk"],
             "flagged": bool(r["flagged"])} for r in out])
