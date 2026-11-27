"""Rules engine: simple IF-conditions that flag a transaction regardless of the model score.

A rule is a list of conditions joined with AND, e.g.
    [{"field": "Amount", "op": ">=", "value": 1000}, {"field": "Hour", "op": "<=", "value": 4}]
"Hour" is derived from Time (seconds since the first transaction).
"""
import json
import operator

OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le, "=": operator.eq}
BASE_FIELDS = ["Amount", "Hour", "Time"]


def fields(features):
    return BASE_FIELDS + [f for f in features if f not in BASE_FIELDS]


def hour_of(time_seconds: float) -> int:
    return int(float(time_seconds) // 3600) % 24


def parse_conditions(form, features, max_rows=3):
    """Read field_i/op_i/value_i from a form. Returns (conditions, error)."""
    allowed = set(fields(features))
    conds = []
    for i in range(max_rows):
        f, op, v = form.get(f"field_{i}", ""), form.get(f"op_{i}", ""), form.get(f"value_{i}", "").strip()
        if not f and not v:
            continue
        if f not in allowed or op not in OPS:
            return None, f"Condition {i + 1}: choose a field and an operator."
        try:
            v = float(v)
        except ValueError:
            return None, f"Condition {i + 1}: value must be a number."
        conds.append({"field": f, "op": op, "value": v})
    if not conds:
        return None, "Add at least one condition."
    return conds, None


def describe(conds) -> str:
    if isinstance(conds, str):
        conds = json.loads(conds)
    return " AND ".join(f"{c['field']} {c['op']} {c['value']:g}" for c in conds)


def matches(conds, row: dict) -> bool:
    for c in conds:
        f = c["field"]
        v = hour_of(row["Time"]) if f == "Hour" else row.get(f)
        if v is None or not OPS[c["op"]](float(v), c["value"]):
            return False
    return True


def evaluate(rules, row: dict) -> list[str]:
    """Names of the active rules a transaction matches."""
    return [r["name"] for r in rules if matches(r["conds"], row)]


def load_active(query):
    return [{"id": r["id"], "name": r["name"], "conds": json.loads(r["conditions"])}
            for r in query("SELECT * FROM rules WHERE active=1")]
