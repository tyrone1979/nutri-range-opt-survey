#!/usr/bin/env python3
"""Match pre-registered ever_hit / final_hit names against case_check CSV."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

PREREG = Path(os.environ.get("CASE_PREREG", "results/prereg/case_predictions.json"))
RAW = Path(os.environ.get("CASE_OUT", "results/raw/case_check.csv"))


def _rate(df: pd.DataFrame, alg: str, col: str) -> float:
    sub = df[df["algorithm"] == alg]
    if sub.empty:
        return float("nan")
    return float(sub[col].mean())


def main():
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    raw = pd.read_csv(RAW)
    rows = []
    for inst in prereg["instances"]:
        name = inst["name"]
        pred = inst.get("predict") or {}
        cell = raw[raw["cell"] == name]
        if cell.empty:
            rows.append({"cell": name, "case": inst["case"], "status": "MISSING"})
            continue
        ever_opt = pred.get("ever_hit_opt")
        final_opt = pred.get("final_hit_opt")
        excl = set(pred.get("excluded_from_final") or [])
        observe = set(pred.get("observe_only") or [])
        named = []
        if isinstance(ever_opt, list):
            named.extend(ever_opt)
        if isinstance(final_opt, list):
            named.extend(final_opt)
        named = sorted(set(named) | excl)
        ok = True
        detail = {}
        if ever_opt is None and final_opt is None:
            status = "OBSERVE"
        elif ever_opt == "all_zero":
            for alg in ["NSGA2", "RVEA", "MA", "RandomRepair", "Greedy"]:
                e, f = _rate(cell, alg, "ever_hit"), _rate(cell, alg, "final_hit")
                detail[alg] = {"ever": e, "final": f}
                if e > 0 or f > 0:
                    ok = False
            status = "MATCH" if ok else "MISS"
        else:
            for alg in named:
                e, f = _rate(cell, alg, "ever_hit"), _rate(cell, alg, "final_hit")
                detail[alg] = {"ever": e, "final": f}
                if isinstance(ever_opt, list) and alg in ever_opt and e < 1.0:
                    ok = False
                if isinstance(final_opt, list) and alg in final_opt and f < 1.0:
                    ok = False
                if alg in excl and f > 0.0:
                    ok = False
            for alg in observe:
                e, f = _rate(cell, alg, "ever_hit"), _rate(cell, alg, "final_hit")
                detail[alg] = {"ever": e, "final": f, "observe": True}
            status = "MATCH" if ok else "MISS"
        rows.append({
            "cell": name,
            "case": inst["case"],
            "status": status,
            "n_rows": int(len(cell)),
            "detail": detail,
        })
        print(f"{status:8s} {name:40s} {detail}", flush=True)
    by = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print("summary:", by, flush=True)
    out = Path(os.environ.get("CASE_SUMMARY", str(RAW) + ".summary.json"))
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
