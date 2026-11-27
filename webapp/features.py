"""Feature routes: live feed, what-if explorer, monitoring, reports, cards, rules,
notifications, email settings, retraining and two-factor sign-in."""
import csv
import io
import json
import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from flask import (Response, abort, flash, g, jsonify, redirect, render_template,
                   request, session, url_for)

from . import db as D
from . import notify, totp
from . import rules as R
from .app import ROOT, card_for, load_model, need_model, store, threshold
from .scoring import Scorer
from .security import admin_required, audit, login_required, start_session

MIN_LABELS = 5


def _day(s, default):
    try:
        return date.fromisoformat(s)
    except (TypeError, ValueError):
        return default


def _sample_row(app, kind):
    """A demo transaction: 'fraud' = a known fraud the model catches, 'legit' = a normal one."""
    s = app.samples
    if "_p" not in s:
        s["_p"], _ = app.scorer.score(s)
    thr = threshold(app)
    pool = s[(s.Class == 1) & (s._p >= thr)] if kind == "fraud" else s[(s.Class == 0) & (s._p < thr / 2)]
    if pool.empty:
        pool = s[s.Class == (1 if kind == "fraud" else 0)]
    return pool.sample(1).iloc[0]


def register_feature_routes(app):
    retrain_lock = threading.Lock()
    with app.app_context():                     # runs interrupted by a restart
        con = sqlite3.connect(app.config["DATABASE"])
        con.execute("UPDATE model_runs SET status='failed', message='Interrupted by an app restart.', "
                    "finished_at=? WHERE status='running'", (D.now(),))
        con.commit(); con.close()

    # ================================================================ 2FA login
    @app.route("/login/2fa", methods=["GET", "POST"])
    def login_2fa():
        uid = session.get("pending_2fa")
        started = session.get("pending_at", 0)
        if not uid or datetime.now(timezone.utc).timestamp() - started > 300:
            session.clear()
            flash("Sign in again to continue.", "info")
            return redirect(url_for("login"))
        error = None
        if request.method == "POST":
            user = D.query("SELECT * FROM users WHERE id=? AND active=1", (uid,), one=True)
            if user and totp.verify(user["totp_secret"], request.form.get("code", "")):
                nxt = session.get("pending_next") or url_for("dashboard")
                start_session(user)
                g.user = user
                audit("login", "with two-factor code")
                return redirect(nxt)
            session["pending_tries"] = session.get("pending_tries", 0) + 1
            audit("login_2fa_failed", "", user_id=uid)
            if session["pending_tries"] >= 5:
                session.clear()
                flash("Too many wrong codes. Sign in again.", "error")
                return redirect(url_for("login"))
            error = "That code isn't right. Use the newest 6-digit code from your authenticator app."
        return render_template("auth.html", mode="2fa", error=error)

    # ================================================================ live feed
    @app.route("/live")
    @login_required
    def live():
        need_model(app)
        recent = D.query("SELECT * FROM transactions WHERE source='stream' ORDER BY id DESC LIMIT 12")
        return render_template("live.html", recent=recent, thr=threshold(app))

    @app.route("/live/tick", methods=["POST"])
    @login_required
    def live_tick():
        need_model(app)
        rng = np.random.default_rng()
        s = app.samples
        pool = s[s.Class == 1] if rng.random() < 0.06 else s[s.Class == 0]
        row = pool.sample(1).drop(columns=["Class", "_p"], errors="ignore").reset_index(drop=True)
        n = int(rng.integers(0, 1_000_000))
        row["reference"] = f"LIVE-{n:06d}"
        row["card_id"] = card_for(n)
        tid = store(app, row, "stream", ref_col="reference", card_col="card_id")[0]
        t = D.query("SELECT * FROM transactions WHERE id=?", (tid,), one=True)
        st = D.query("SELECT COUNT(*) n, COALESCE(SUM(flagged),0) f FROM transactions "
                     "WHERE source='stream' AND created_at >= ?", (D.now()[:10],), one=True)
        pending = D.query("SELECT COUNT(*) c FROM transactions WHERE status='pending'", one=True)["c"]
        return jsonify(id=t["id"], reference=t["reference"], card_id=t["card_id"], amount=t["amount"],
                       probability=round(t["probability"], 4), risk=t["risk"], flagged=bool(t["flagged"]),
                       rules=json.loads(t["rules"]) if t["rules"] else [], hour=R.hour_of(t["time"]),
                       url=url_for("transaction", tid=t["id"]), today=st["n"], today_flagged=st["f"],
                       pending=pending)

    # ================================================================ what-if
    @app.route("/whatif")
    @login_required
    def whatif():
        need_model(app)
        feats = app.scorer.features
        base_label = "a known fraud the model catches"
        tid = request.args.get("tx", type=int)
        if tid:
            t = D.query("SELECT * FROM transactions WHERE id=?", (tid,), one=True)
            if t is None:
                abort(404)
            base = json.loads(t["features"])
            base_label = f"transaction #{tid}"
        else:
            kind = request.args.get("sample", "fraud")
            row = _sample_row(app, "legit" if kind == "legit" else "fraud")
            base = {f: float(row[f]) for f in feats}
            if kind == "legit":
                base_label = "a normal transaction"
        order = np.argsort(app.scorer.importance)[::-1]
        top = [feats[i] for i in order if feats[i] not in ("Amount", "Time")][:8]
        sliders = [{"f": f, "v": round(base[f], 3),
                    "lo": round(min(-12.0, base[f] - 2), 1), "hi": round(max(12.0, base[f] + 2), 1)} for f in top]
        return render_template("whatif.html", base=base, base_json=json.dumps(base), sliders=sliders,
                               base_label=base_label, hour=R.hour_of(base["Time"]),
                               amount_max=max(5000, round(base["Amount"] * 1.5)), thr=threshold(app))

    @app.route("/whatif/score", methods=["POST"])
    @login_required
    def whatif_score():
        need_model(app)
        body = request.get_json(silent=True) or {}
        vals = body.get("values", {})
        try:
            df = pd.DataFrame([{f: float(vals[f]) for f in app.scorer.features}])
        except (KeyError, TypeError, ValueError):
            return jsonify(error="Send a value for every feature."), 400
        p, Xs = app.scorer.score(df)
        p = float(p[0])
        thr = threshold(app)
        matched = R.evaluate(R.load_active(D.query), df.iloc[0].to_dict())
        return jsonify(probability=round(p, 4), threshold=thr, flagged=bool(p >= thr or matched),
                       risk="high" if matched else Scorer.risk(p, thr), rules=matched,
                       reasons=app.scorer.explain(Xs[0]))

    # ================================================================ monitoring
    @app.route("/monitoring")
    @login_required
    def monitoring():
        tot = D.query("""SELECT COUNT(*) n, COALESCE(SUM(flagged),0) flagged,
            COALESCE(SUM(flagged=1 AND status='confirmed'),0) tp,
            COALESCE(SUM(flagged=1 AND status='false_alarm'),0) fp,
            COALESCE(SUM(flagged=0 AND status='confirmed'),0) fn,
            COALESCE(SUM(status='pending'),0) pending FROM transactions""", one=True)
        precision = tot["tp"] / (tot["tp"] + tot["fp"]) if tot["tp"] + tot["fp"] else None
        recall = tot["tp"] / (tot["tp"] + tot["fn"]) if tot["tp"] + tot["fn"] else None

        today = datetime.now(timezone.utc).date()
        since = (today - timedelta(days=13)).isoformat()
        rows = {r["d"]: r for r in D.query("""SELECT substr(created_at,1,10) d, COUNT(*) n, SUM(flagged) f,
            SUM(flagged=1 AND status='confirmed') tp, SUM(flagged=1 AND status='false_alarm') fp,
            SUM(flagged=0 AND status='confirmed') fn FROM transactions WHERE created_at >= ? GROUP BY d""", (since,))}
        days = []
        for k in range(13, -1, -1):
            d = (today - timedelta(days=k)).isoformat()
            r = rows.get(d)
            tp, fp = (r["tp"] or 0, r["fp"] or 0) if r else (0, 0)
            days.append({"d": d[5:], "n": r["n"] if r else 0, "f": (r["f"] or 0) if r else 0, "tp": tp, "fp": fp,
                         "fn": (r["fn"] or 0) if r else 0, "prec": tp / (tp + fp) if tp + fp else None})

        cut = (today - timedelta(days=6)).isoformat()
        edges = np.linspace(0, 1, 11)
        recent = np.array([r["probability"] for r in D.query(
            "SELECT probability FROM transactions WHERE created_at >= ?", (cut,))])
        older = np.array([r["probability"] for r in D.query(
            "SELECT probability FROM transactions WHERE created_at < ?", (cut,))])
        def hist(a):
            if not len(a):
                return [0] * 10
            h, _ = np.histogram(a, bins=edges)
            return (h / len(a) * 100).round(1).tolist()
        rate_recent = float((recent >= threshold(app)).mean()) if len(recent) and app.scorer else None
        rate_older = float((older >= threshold(app)).mean()) if len(older) and app.scorer else None

        mpath = Path(app.config["MODEL_PATH"])
        age = (datetime.now() - datetime.fromtimestamp(mpath.stat().st_mtime)).days if mpath.exists() else None
        checks = [
            ("Alert precision", "≥ 30% of reviewed alerts are real fraud",
             None if precision is None else precision >= 0.30, f"{precision:.0%}" if precision is not None else "no reviews yet"),
            ("Estimated recall", "≥ 80% of known fraud was caught",
             None if recall is None else recall >= 0.80, f"{recall:.0%}" if recall is not None else "no labels yet"),
            ("Flag rate stable", "last 7 days within 2× of earlier traffic",
             None if rate_recent is None or not rate_older else (0.5 <= rate_recent / rate_older <= 2),
             f"{rate_recent:.2%} vs {rate_older:.2%}" if rate_recent is not None and rate_older else "not enough history"),
            ("Review queue", "fewer than 50 alerts waiting", tot["pending"] < 50, f"{tot['pending']} pending"),
            ("Model age", "retrained within 30 days", None if age is None else age <= 30,
             f"{age} days" if age is not None else "no model"),
        ]
        rule_perf = []
        for r in D.query("SELECT * FROM rules ORDER BY hits DESC"):
            like = f'%"{r["name"]}"%'
            c = D.query("SELECT COALESCE(SUM(status='confirmed'),0) tp, COALESCE(SUM(status='false_alarm'),0) fp "
                        "FROM transactions WHERE rules LIKE ?", (like,), one=True)
            rule_perf.append({"name": r["name"], "hits": r["hits"], "tp": c["tp"], "fp": c["fp"], "active": r["active"]})
        return render_template("monitoring.html", tot=tot, precision=precision, recall=recall, days=days,
                               hist_recent=hist(recent), hist_older=hist(older), n_recent=len(recent),
                               n_older=len(older), checks=checks, rule_perf=rule_perf,
                               max_n=max([d["n"] for d in days] + [1]))

    # ================================================================ reports
    def _range():
        today = datetime.now(timezone.utc).date()
        end = _day(request.args.get("end"), today)
        start = _day(request.args.get("start"), end - timedelta(days=29))
        if start > end:
            start, end = end, start
        return start, end, start.isoformat(), (end + timedelta(days=1)).isoformat()

    @app.route("/reports")
    @login_required
    def reports():
        start, end, a, b = _range()
        w = "created_at >= ? AND created_at < ?"
        s = D.query(f"""SELECT COUNT(*) n, COALESCE(SUM(flagged),0) flagged,
            COALESCE(SUM(flagged=1 AND status='confirmed'),0) tp, COALESCE(SUM(status='false_alarm'),0) fp,
            COALESCE(SUM(flagged=0 AND status='confirmed'),0) fn, COALESCE(SUM(status='pending'),0) pending,
            COALESCE(SUM(CASE WHEN status='confirmed' THEN amount END),0) fraud_amount,
            COALESCE(SUM(amount),0) volume FROM transactions WHERE {w}""", (a, b), one=True)
        daily = D.query(f"""SELECT substr(created_at,1,10) d, COUNT(*) n, SUM(flagged) f,
            SUM(status='confirmed') c, SUM(status='false_alarm') fa FROM transactions WHERE {w}
            GROUP BY d ORDER BY d""", (a, b))
        by_source = D.query(f"SELECT source, COUNT(*) n, SUM(flagged) f FROM transactions WHERE {w} "
                            "GROUP BY source ORDER BY n DESC", (a, b))
        frauds = D.query(f"SELECT * FROM transactions WHERE {w} AND status='confirmed' "
                         "ORDER BY amount DESC LIMIT 20", (a, b))
        cards = D.query(f"""SELECT card_id, COUNT(*) n, SUM(flagged) f, SUM(status='confirmed') c,
            SUM(amount) amt FROM transactions WHERE {w} AND card_id IS NOT NULL GROUP BY card_id
            HAVING f > 0 ORDER BY c DESC, f DESC LIMIT 10""", (a, b))
        prec = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else None
        return render_template("reports.html", s=s, daily=daily, by_source=by_source, frauds=frauds,
                               cards=cards, start=start, end=end, prec=prec,
                               generated=datetime.now().strftime("%d %b %Y, %H:%M"))

    @app.route("/reports/export.csv")
    @login_required
    def report_export():
        start, end, a, b = _range()
        only = request.args.get("kind") == "alerts"
        out = io.StringIO()
        wr = csv.writer(out)
        wr.writerow(["transaction_id", "created_utc", "source", "reference", "card_id", "amount",
                     "fraud_probability", "risk", "flagged", "rules", "status", "reviewed_utc", "note"])
        sql = "SELECT * FROM transactions WHERE created_at >= ? AND created_at < ?" + \
              (" AND (flagged=1 OR status='confirmed')" if only else "") + " ORDER BY id"
        for r in D.query(sql, (a, b)):
            wr.writerow([r["id"], r["created_at"], r["source"], r["reference"] or "", r["card_id"] or "",
                         r["amount"], round(r["probability"], 5), r["risk"], r["flagged"],
                         "; ".join(json.loads(r["rules"])) if r["rules"] else "", r["status"],
                         r["reviewed_at"] or "", r["note"] or ""])
        audit("report_export", f"{start}..{end} {'alerts' if only else 'all'}")
        name = f"fraud_{'alerts' if only else 'transactions'}_{start}_{end}.csv"
        return Response("﻿" + out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename={name}"})

    # ================================================================ cards
    @app.route("/cards")
    @login_required
    def cards():
        q = request.args.get("q", "").strip()
        where, args = "card_id IS NOT NULL", []
        if q:
            where += " AND card_id LIKE ?"; args.append(f"%{q}%")
        rows = D.query(f"""SELECT card_id, COUNT(*) n, SUM(flagged) f, SUM(status='confirmed') c,
            SUM(amount) amt, MAX(probability) maxp, MAX(created_at) last FROM transactions
            WHERE {where} GROUP BY card_id ORDER BY c DESC, f DESC, n DESC LIMIT 200""", args)
        blocked = {r["card_id"] for r in D.query("SELECT card_id FROM blocked_cards")}
        return render_template("cards.html", rows=rows, q=q, blocked=blocked)

    @app.route("/cards/<card_id>")
    @login_required
    def card_detail(card_id):
        txs = D.query("SELECT * FROM transactions WHERE card_id=? ORDER BY id DESC LIMIT 200", (card_id,))
        if not txs:
            abort(404)
        amounts = np.array([t["amount"] for t in txs])
        med = float(np.median(amounts))
        probs = [t["probability"] for t in reversed(txs)][-40:]
        w, h = 300, 60
        pts = " ".join(f"{(i / max(len(probs) - 1, 1)) * w:.1f},{h - p * h:.1f}" for i, p in enumerate(probs))
        thr = threshold(app) if app.scorer else 0.5
        block = D.query("SELECT b.*, u.username FROM blocked_cards b LEFT JOIN users u ON u.id=b.blocked_by "
                        "WHERE card_id=?", (card_id,), one=True)
        stats = {"n": len(txs), "flagged": sum(t["flagged"] for t in txs),
                 "confirmed": sum(t["status"] == "confirmed" for t in txs),
                 "total": float(amounts.sum()), "median": med, "max": float(amounts.max())}
        return render_template("card.html", card_id=card_id, txs=txs, stats=stats, spark=pts, spark_w=w,
                               spark_h=h, thr_y=h - thr * h, block=block, unusual=3 * med)

    @app.route("/cards/<card_id>/block", methods=["POST"])
    @login_required
    def card_block(card_id):
        if request.form.get("action") == "unblock":
            D.execute("DELETE FROM blocked_cards WHERE card_id=?", (card_id,))
            audit("card_unblock", card_id)
            flash(f"{card_id} unblocked.", "ok")
        else:
            reason = request.form.get("reason", "").strip()[:200] or "Suspected fraud"
            D.execute("INSERT OR REPLACE INTO blocked_cards(card_id, reason, blocked_by, blocked_at) VALUES (?,?,?,?)",
                      (card_id, reason, g.user["id"], D.now()))
            audit("card_block", f"{card_id}: {reason}")
            notify.create("card", f"{card_id} blocked by {g.user['username']}: {reason}", "alert")
            flash(f"{card_id} blocked. Every new transaction on it will be flagged.", "ok")
        return redirect(url_for("card_detail", card_id=card_id))

    # ================================================================ rules
    @app.route("/rules", methods=["GET", "POST"])
    @login_required
    def rules_page():
        feats = app.scorer.features if app.scorer else ["Amount", "Time"]
        error, form = None, {}
        if request.method == "POST":
            if g.user["role"] != "admin":
                abort(403)
            action = request.form.get("action")
            rid = request.form.get("rule_id", type=int)
            if action == "create":
                form = request.form
                name = request.form.get("name", "").strip()[:60]
                conds, error = R.parse_conditions(request.form, feats)
                if not name:
                    error = "Give the rule a name."
                elif D.query("SELECT 1 FROM rules WHERE name=?", (name,), one=True):
                    error = "A rule with that name already exists."
                if not error:
                    D.execute("INSERT INTO rules(name, conditions, created_by, created_at) VALUES (?,?,?,?)",
                              (name, json.dumps(conds), g.user["id"], D.now()))
                    audit("rule_create", f"{name}: {R.describe(conds)}")
                    flash(f"Rule “{name}” created. It applies to newly scored transactions.", "ok")
                    return redirect(url_for("rules_page"))
            elif action == "toggle" and rid:
                D.execute("UPDATE rules SET active = 1 - active WHERE id=?", (rid,))
                audit("rule_toggle", str(rid))
                return redirect(url_for("rules_page"))
            elif action == "delete" and rid:
                r = D.query("SELECT name FROM rules WHERE id=?", (rid,), one=True)
                D.execute("DELETE FROM rules WHERE id=?", (rid,))
                audit("rule_delete", r["name"] if r else str(rid))
                flash("Rule deleted.", "ok")
                return redirect(url_for("rules_page"))
        rows = D.query("SELECT r.*, u.username FROM rules r LEFT JOIN users u ON u.id=r.created_by ORDER BY r.id")
        return render_template("rules.html", rows=rows, fields=R.fields(feats), ops=list(R.OPS),
                               error=error, form=form)

    # ================================================================ notifications
    @app.route("/notifications")
    @login_required
    def notifications():
        rows = D.query("SELECT * FROM notifications ORDER BY id DESC LIMIT 100")
        seen = g.user["notif_seen"]
        if rows:
            D.execute("UPDATE users SET notif_seen=? WHERE id=?", (rows[0]["id"], g.user["id"]))
        return render_template("notifications.html", rows=rows, seen=seen)

    # ================================================================ settings (email)
    @app.route("/settings", methods=["GET", "POST"])
    @admin_required
    def settings():
        if request.method == "POST":
            action = request.form.get("action")
            if action == "save":
                for k in ["smtp_host", "smtp_port", "smtp_user", "smtp_from", "smtp_to", "email_min_prob"]:
                    D.set_setting(k, request.form.get(k, "").strip())
                if request.form.get("smtp_password"):
                    D.set_setting("smtp_password", request.form["smtp_password"])
                D.set_setting("email_enabled", "1" if request.form.get("email_enabled") else "0")
                D.set_setting("smtp_tls", "1" if request.form.get("smtp_tls") else "0")
                audit("settings_email")
                flash("Email settings saved.", "ok")
            elif action == "test":
                cfg = notify.email_config()
                if not cfg["smtp_host"] or not cfg["smtp_to"]:
                    flash("Fill in the SMTP server and the recipient first.", "error")
                else:
                    notify.send_email("[Fraud Sentinel] Test email",
                                      "Email alerts are working. You'll get messages like this for high-risk transactions.",
                                      force=True)
                    flash("Test email is being sent. The result appears under Notifications in a few seconds.", "info")
            return redirect(url_for("settings"))
        cfg = notify.email_config()
        return render_template("settings.html", cfg=cfg, has_password=bool(D.get_setting("smtp_password")))

    # ================================================================ retrain / roll back
    def _labels():
        rows = D.query("SELECT features, status, flagged FROM transactions WHERE status IN ('confirmed','false_alarm')")
        if not rows:
            return None, {"fraud": 0, "legit": 0, "missed": 0}
        recs = []
        for r in rows:
            f = json.loads(r["features"])
            f["Class"] = 1 if r["status"] == "confirmed" else 0
            recs.append(f)
        df = pd.DataFrame(recs)
        return df, {"fraud": int(df.Class.sum()), "legit": int((df.Class == 0).sum()),
                    "missed": sum(1 for r in rows if r["status"] == "confirmed" and not r["flagged"])}

    app.labels_summary = lambda: _labels()[1]

    def _job(run_id, extra, fast):
        lines = []
        dbp = app.config["DATABASE"]
        try:
            from main import run_pipeline
            rep = run_pipeline(extra=extra, model_path=Path(app.config["MODEL_PATH"]),
                               out_dir=Path(app.config["OUTPUT_DIR"]), fast=fast, log=lambda m: lines.append(str(m)))
            best = next(r for r in rep["results"] if r["model"] == rep["best_model"])
            with sqlite3.connect(dbp, timeout=15) as con:
                con.execute("""UPDATE model_runs SET status='done', best_model=?, recall=?, precision_=?, pr_auc=?,
                    roc_auc=?, log=?, finished_at=? WHERE id=?""",
                            (rep["best_model"], best["recall"], best["precision"], best["pr_auc"], best["roc_auc"],
                             "\n".join(lines)[-6000:], D.now(), run_id))
                con.execute("DELETE FROM settings WHERE key='threshold'")
                con.execute("INSERT INTO notifications(kind, level, message, created_at) VALUES (?,?,?,?)",
                            ("model", "info", f"Retraining finished: {rep['best_model']}, recall {best['recall']:.1%}, "
                             f"PR-AUC {best['pr_auc']:.3f}. The new model is live.", D.now()))
            load_model(app)
            if "_p" in app.samples:
                del app.samples["_p"]
        except Exception as e:
            with sqlite3.connect(dbp, timeout=15) as con:
                con.execute("UPDATE model_runs SET status='failed', message=?, log=?, finished_at=? WHERE id=?",
                            (f"{type(e).__name__}: {e}"[:300], "\n".join(lines)[-6000:], D.now(), run_id))
                con.execute("INSERT INTO notifications(kind, level, message, created_at) VALUES (?,?,?,?)",
                            ("model", "error", f"Retraining failed: {e}"[:300], D.now()))
        finally:
            retrain_lock.release()

    @app.route("/model/retrain", methods=["POST"])
    @admin_required
    def retrain():
        extra, counts = _labels()
        total = counts["fraud"] + counts["legit"]
        if total < MIN_LABELS:
            flash(f"Review at least {MIN_LABELS} transactions first (confirm fraud or mark false alarms). "
                  f"You have {total}.", "error")
            return redirect(url_for("model"))
        if not retrain_lock.acquire(blocking=False):
            flash("A retraining run is already in progress.", "info")
            return redirect(url_for("model"))
        run_id = D.execute("INSERT INTO model_runs(user_id, kind, status, labels, started_at) VALUES (?,?,?,?,?)",
                           (g.user["id"], "retrain", "running", total, D.now()))
        audit("model_retrain", f"run {run_id} with {total} labels")
        fast = bool(app.config.get("RETRAIN_FAST"))
        if app.config.get("RETRAIN_SYNC"):
            _job(run_id, extra, fast)
        else:
            threading.Thread(target=_job, args=(run_id, extra, fast), daemon=True).start()
        flash(f"Retraining started with {total} analyst labels. This page refreshes until it finishes.", "info")
        return redirect(url_for("model"))

    @app.route("/model/rollback", methods=["POST"])
    @admin_required
    def rollback():
        cur = Path(app.config["MODEL_PATH"])
        prev = cur.with_name("previous_model.joblib")
        if not prev.exists():
            flash("There is no previous model to go back to.", "error")
            return redirect(url_for("model"))
        out = Path(app.config["OUTPUT_DIR"])
        tmp = cur.with_name("swap.tmp")
        cur.replace(tmp); prev.replace(cur); tmp.replace(prev)
        m, pm = out / "metrics.json", out / "previous_metrics.json"
        if m.exists() and pm.exists():
            t2 = out / "swap.tmp"
            m.replace(t2); pm.replace(m); t2.replace(pm)
        D.del_setting("threshold")
        load_model(app)
        D.execute("INSERT INTO model_runs(user_id, kind, status, started_at, finished_at, message) VALUES (?,?,?,?,?,?)",
                  (g.user["id"], "rollback", "done", D.now(), D.now(), "Switched to the previous model."))
        audit("model_rollback")
        notify.create("model", f"{g.user['username']} switched back to the previous model.", "info")
        flash("Switched back to the previous model.", "ok")
        return redirect(url_for("model"))
