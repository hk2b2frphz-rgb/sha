"""Refit the previously selected setting from the chronological BIOFOS cache or CSV."""
import argparse
import csv
import json
import math
import pickle
from pathlib import Path

import numpy as np
from training import encode, grow, predict, sigmoid

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--cache", type=Path)
source.add_argument("--csv", type=Path)
args = parser.parse_args()
if args.csv:
    from source_rows import load
    names, tasks = load(args.csv, include_event_timing=True, include_state_history=True)
else:
    with args.cache.open("rb") as handle:
        names, tasks = pickle.load(handle)
rows = tasks["tank1_aeration_end"]
cycles = sorted({r[0] for r in rows})
a, b = (cycles[int(len(cycles)*p)] for p in (.6, .8))
elapsed = names.index("elapsed_minutes")
nh4 = names.index("BIOLOGY.LINE 3 TANK 1.NH4")
train = [r for r in rows if r[0] < a and r[0]+r[2][elapsed]+r[3] < a]
limit = np.nanmedian([r[2][nh4] for r in train])
train = [r for r in train if r[2][nh4] <= limit]
test = [r for r in rows if r[0] >= b and r[2][nh4] <= limit]
x, _, _, xt = encode(names, [train, train, train, test], "BIOLOGY.LINE 3 TANK 1.PROCESSPHASE")
start = len(train)//2
x = x[start:]
y = np.array([r[1] for r in train[start:]], dtype=int)
w = np.where(y == 1, 2., 1.)
base = math.log((y.sum()+1)/(len(y)-y.sum()+1))
fit = np.full(len(y), base)
increments = []
for i in range(15):
    p = sigmoid(fit)
    tree = grow(x, (y-p)*w, p*(1-p)*w, np.arange(len(y)), 4)
    fit += .12 * predict(tree, x)
    increments.append(.12 * predict(tree, xt))
with (here / "heldout.csv").open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["cycle", "actual", "score", "positive_sum", "negative_sum"])
    for r, terms in zip(test, np.array(increments).T):
        writer.writerow([r[0], int(r[1]), base+sum(terms), sum(terms[terms>0]), sum(terms[terms<0])])
print("baseline logit", base, "training NH4 median", limit, "test rows", len(test))
