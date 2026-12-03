"""Replay held-out decisions and count tradeoffs using only the standard library."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with (ROOT / "heldout.csv").open(encoding="utf8") as f:
    rows = list(csv.DictReader(f))
threshold = 0.6545461506664472
base = -0.5494777782002699
for row in rows:
    assert math.isclose(float(row["score"]), base+float(row["positive_sum"])+float(row["negative_sum"]), abs_tol=1e-10)
positives = sum(int(r["actual"]) for r in rows)
def report(label, selected):
    tp = sum(int(r["actual"]) for r in selected)
    print(label, "n", len(selected), "TP", tp, "FP", len(selected)-tp,
          "F1", round(2*tp/(positives+len(selected)), 4))
    return tp
report("seed", rows)
accepted = [r for r in rows if float(r["score"]) >= threshold]
assert report("model", accepted) == 572 and len(accepted) == 720
caution = [r for r in accepted if float(r["negative_sum"]) < 0]
report("any negative contribution: review", caution)
report("no negative contribution: normal", [r for r in accepted if float(r["negative_sum"]) == 0])
print("test cycles", len({r["cycle"] for r in rows}))
