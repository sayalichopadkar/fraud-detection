"""Build dashboard.html from outputs/metrics.json (run after main.py)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
data = json.loads((root / "outputs" / "metrics.json").read_text())
html = (root / "dashboard_template.html").read_text().replace("__DATA__", json.dumps(data))
(root / "dashboard.html").write_text(html)
print("dashboard.html written")
