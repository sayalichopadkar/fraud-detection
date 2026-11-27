# Fraud Sentinel: Credit Card Fraud Detection

An end-to-end fraud detection system: a model trained with SMOTE + Random Forest / XGBoost, and a secure web app where analysts sign in, score transactions, and review alerts.

## Screenshots

| | |
|---|---|
| ![Login](docs/screenshots/00-login.png) **Secure login** | ![Dashboard](docs/screenshots/dashboard.png) **Dashboard** |
| ![Check transaction](docs/screenshots/check.png) **Transaction scored, with "why this score"** | ![Alerts](docs/screenshots/alerts.png) **Alert queue** |
| ![Live feed](docs/screenshots/live.png) **Live feed** | ![What-if](docs/screenshots/whatif.png) **What-if explorer** |
| ![Rules](docs/screenshots/rules.png) **Rules engine** | ![Monitoring](docs/screenshots/monitoring.png) **Monitoring** |
| ![Model](docs/screenshots/model.png) **Model metrics and threshold** | |

### Model evaluation
![Curves](outputs/figures/curves.png)
![Feature importance](outputs/figures/feature_importance.png)

## Easiest start on Windows
Double-click **`start.bat`**. It checks Python, installs what's missing, trains the model if needed, starts the app with demo data and opens the browser.

## Quick start (3 commands)
```bash
python -m pip install -r requirements.txt
python main.py            # 1. train the model (≈1 min on the numpy backend, up to ~8 min with scikit-learn)
python run.py --demo      # 2. start the web app with demo accounts + sample data
```
Open **http://127.0.0.1:5000** and sign in with `admin / Admin@123` or `analyst / Analyst@123`.
Without `--demo`, the first visit asks you to create the administrator account.

## Web app features
| Area | What it does |
|---|---|
| **Login & security** | Hashed passwords (PBKDF2, 600k rounds), CSRF tokens on every form, lockout after 5 failed attempts (10 min), session-fixation protection, 8-hour sessions, HttpOnly cookies, security headers, safe redirects |
| **Roles** | *Admin*: users, threshold, audit log. *Analyst*: scoring and review. Self sign-ups wait for admin approval |
| **Dashboard** | KPIs (scored, flagged, pending, confirmed fraud, hit rate) and a 14-day chart |
| **Check transaction** | Score one transaction; sample buttons; risk gauge and "why this score" reasons |
| **Batch upload** | Score a CSV of up to 50,000 rows, download the scored CSV |
| **Alert queue** | Filter by status/risk, search by reference, one-click Fraud / Not fraud review with notes |
| **Model** | Metrics of all models; admins tune the alert threshold with a slider |
| **REST API** | `POST /api/v1/predict` with an `X-API-Key` header (key generated on the Profile page) |
| **Audit log** | Every login, failed login, review, upload and setting change, with user and IP |
| **Live feed** | A simulated real-time stream: transactions arrive every second, get scored and drop into the queue when flagged |
| **What-if explorer** | Sliders for Amount, hour and the most influential features; the fraud gauge and reasons update instantly |
| **Rules engine** | Admins add hard rules (e.g. `Amount >= 3000 AND Hour <= 4`) that flag regardless of the model score; hit counts and precision per rule |
| **Cards** | Per-card profile: history, score sparkline, unusual amounts (3× median); block a card so every new transaction on it is flagged |
| **Missed fraud** | Report a cleared transaction as fraud later (chargeback); it feeds measured recall and retraining |
| **Monitoring** | Live precision and estimated recall from reviews, score-drift histogram, daily outcomes and 5 automatic health checks |
| **Reports** | Pick a date range, print or save as PDF, export alerts or all transactions as CSV |
| **Retrain from feedback** | One click retrains on the original data + analyst labels (weighted 3×), puts the best model live without a restart; roll back any time |
| **Notifications** | In-app feed for high-risk alerts, batches, blocked cards, missed fraud and model updates |
| **Email alerts** | Optional SMTP (e.g. Gmail app password) for very high-risk transactions and batch results |
| **Two-factor sign-in** | TOTP codes from Google/Microsoft Authenticator or Authy; admins can reset a user's 2FA |

Run the tests: `python -m pytest -q` (41 end-to-end tests: auth, lockout, CSRF, roles, scoring, batch, API, live feed, what-if, rules, blocked cards, missed fraud, reports, 2FA, email errors, database migration, retrain and rollback).

**Docker:** `docker compose up --build`, then open http://localhost:5000 (data is kept in a volume).

For production: set `FRAUD_SECRET_KEY` and `FRAUD_SECURE_COOKIES=1` (HTTPS), and run behind a WSGI server, e.g. `waitress-serve --call webapp.app:create_app`.

Detects fraudulent credit card transactions in highly imbalanced data (~0.17% fraud).

**Stack:** Python · Pandas · Scikit-learn · SMOTE (imbalanced-learn) · XGBoost

## Procedure
1. **Load & explore:** class balance, missing values, amount profile; robust scaling; stratified 80/20 split into development and an untouched test set.
2. **Balance with SMOTE:** oversample frauds on the **training split only** (fraud:legit = 1:2) so nothing leaks into evaluation.
3. **Train:** Logistic Regression (baseline), Random Forest, XGBoost.
4. **Evaluate:** the alert threshold is chosen with 4-fold cross-validation (SMOTE inside each fold) to reach ≥85% recall at the best possible precision; precision, recall, F1, ROC-AUC and PR-AUC are reported on the untouched test set.

## Results (reference runs, synthetic data with the Kaggle schema)

| Backend | Best model | Recall | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| scikit-learn | Random Forest | 90.2% | 55.4% | 0.996 | 0.888 |
| numpy-only | Logistic Regression | 86.3% | 55.7% | 0.979 | 0.869 |

## Computers that block scipy (Windows Smart App Control / Application Control)
If you see `DLL load failed ... An Application Control policy has blocked this file`, nothing needs fixing:
the project detects it and switches to a **numpy-only backend** (`src/npml.py`) with its own SMOTE,
logistic regression, neural network and metrics. XGBoost is used too if it loads.
Force this mode anywhere with `set FRAUD_NUMPY_ONLY=1` (Windows) or `FRAUD_NUMPY_ONLY=1` (macOS/Linux).

## Run
```bash
pip install -r requirements.txt
# Real data (recommended): download creditcard.csv from
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud into data/
python main.py               # trains, evaluates, saves model + outputs/metrics.json
python build_dashboard.py    # builds dashboard.html from the metrics
python predict.py new.csv    # scores new transactions with the saved model
```
Without `data/creditcard.csv`, a synthetic dataset with the same columns is generated automatically.
If `imbalanced-learn` / `xgboost` are missing, the code falls back to a built-in SMOTE and scikit-learn's gradient boosting.

## Why not accuracy?
A model that labels everything "legit" is 99.8% accurate and catches zero fraud. Recall (frauds caught) and PR-AUC (ranking quality on the rare class) are the metrics that matter.

## Structure
```
main.py  predict.py  build_dashboard.py  dashboard_template.html  run.py
webapp/ app.py  features.py  security.py  db.py  scoring.py  rules.py  notify.py  totp.py  templates/  static/
tests/ test_app.py  test_features.py
start.bat  Dockerfile  docker-compose.yml
src/ data_loader.py  balancing.py  models.py  evaluate.py
outputs/ metrics.json  figures/  ·  models/ best_model.joblib
```
