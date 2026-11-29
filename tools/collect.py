"""Collect the finished runs of the final experiments (results/final/<env>/<variant>/s<seed>) into JSON files
{rows, meta} for the dashboard.

  python -I tools/collect.py RESULTS_DIR OUT_DIR

runs.json  : one row per run (auc = mean evaluation return over training, late = mean of the last 20%, ...)
evals.json : one row per evaluation (eval / teacher = greedy returns in original reward; tq / sq = max_a Q(s0, a) of
             teacher / student; tdisc / sdisc = discounted training return the same policy obtains)
refits.json: one row per teacher run (ym = largest |target| of the last backup before clipping, b = largest |clip
             bound|, o = share of targets outside the clip bounds, ab = 1 if a backup was not fitted)
"""
import csv
import glob
import json
import math
import os
import sys
from datetime import datetime, timezone

RES, OUT = sys.argv[1], sys.argv[2]
CODE = open(__file__).read()


def num(v, digits=None):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return float(f"{x:.{digits}g}") if digits else x


runs, evals, refits = [], [], []
for sp in sorted(glob.glob(os.path.join(RES, "final", "*", "*", "s*", "summary.json"))):
    d = os.path.dirname(sp)
    env, variant, s = d.split(os.sep)[-3:]
    seed, sm = int(s[1:]), json.load(open(sp))
    with open(os.path.join(d, "evals.csv"), newline="") as f:
        ev = list(csv.DictReader(f))
    steps = sm.get("steps") or 0
    late = [x for x in (num(r["eval_mean"]) for r in ev if float(r["step"]) > 0.8 * steps) if x is not None]
    runs.append({"env": env, "variant": variant, "seed": seed, "auc": num(sm.get("auc_eval")),
                 "final": num(sm.get("final_eval")), "late": sum(late) / len(late) if late else None, "steps": steps,
                 "steps_to_target": sm.get("steps_to_target"), "teacher_off_step": sm.get("teacher_off_step"),
                 "hours": round(sm.get("wall_time_s", 0) / 3600, 2),
                 "finished_at": datetime.fromtimestamp(os.path.getmtime(sp), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    for r in ev:
        evals.append({"env": env, "variant": variant, "seed": seed, "step": int(float(r["step"])),
                      "eval": num(r["eval_mean"]), "teacher": num(r["teacher_eval"]),
                      "tq": num(r["teacher_v0"], 5), "tdisc": num(r["teacher_disc"], 5),
                      "sq": num(r["student_v0"], 5), "sdisc": num(r["student_disc"], 5)})
    rp = os.path.join(d, "refits.csv")
    if os.path.exists(rp):
        with open(rp, newline="") as f:
            for r in csv.DictReader(f):
                refits.append({"env": env, "variant": variant, "seed": seed, "step": int(r["step"]),
                               "ym": num(max(abs(float(r["y_min"])), abs(float(r["y_max"]))), 4),
                               "b": num(max(abs(float(r["lo"])), abs(float(r["hi"]))), 4),
                               "o": num(r["out_frac"], 3), "ab": int(float(r["aborted"]))})

now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
os.makedirs(OUT, exist_ok=True)
for name, rows, inp in (("runs", runs, "summary.json"), ("evals", evals, "evals.csv"), ("refits", refits, "refits.csv")):
    meta = [{"label": "collect.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": f"results/final/<env>/<variant>/s<seed>/{inp}"},
            {"label": "Collected at (UTC)", "value": now}, {"label": "Rows", "value": str(len(rows))}]
    path = os.path.join(OUT, f"{name}.json")
    with open(path, "w") as f:
        json.dump({"rows": rows, "meta": meta}, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    print(path, len(rows), os.path.getsize(path))
