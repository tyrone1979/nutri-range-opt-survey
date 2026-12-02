#!/usr/bin/env python3
"""Same-family eval v2: protocol A on full suite + agreement subset (primary)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fit_family_formula import (  # noqa: E402
    FAMILY_ORDER,
    aggregate_metrics,
    predict_rule_m_band,
)

POOL = ROOT / "results" / "prereg" / "same_family_pool.json"
PROTO = ROOT / "results" / "prereg" / "same_family_protocol.json"
FORMULA = ROOT / "results" / "formula"


def predict_formula(X: pd.DataFrame, keep: list[str], payload: dict) -> np.ndarray:
    mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
    scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
    coef = np.asarray(payload["coef"], dtype=np.float64)
    intercept = np.asarray(payload["intercept"], dtype=np.float64)
    classes = np.asarray(payload["classes"])
    Z = (X[keep].to_numpy(dtype=np.float64) - mean) / scale
    logits = Z @ coef.T + intercept
    return classes[np.argmax(logits, axis=1)]


def lex_best_algos(sub: pd.DataFrame, algo_to_family: dict) -> list[str]:
    scored = []
    for _, r in sub.iterrows():
        algo = r["algorithm"]
        ever = float(r["ever_hit"])
        final = float(r["final_hit"])
        if "final_fsc_ratio" in r.index and np.isfinite(r["final_fsc_ratio"]):
            ratio = float(r["final_fsc_ratio"])
        else:
            ratio = float(r["final_fsc"]) / 500.0 if np.isfinite(r["final_fsc"]) else 0.0
        scored.append((algo, algo_to_family[algo], ever, final, ratio))
    best = max(scored, key=lambda t: (t[2], t[3], t[4]))
    tied = [t for t in scored if (t[2], t[3], t[4]) == (best[2], best[3], best[4])]
    fams = {t[1] for t in tied}
    if len(fams) > 1:
        if "C_feasibility" in fams:
            tied = [t for t in tied if t[1] == "C_feasibility"]
        else:
            for fam in FAMILY_ORDER:
                hit = [t for t in tied if t[1] == fam]
                if hit:
                    tied = hit
                    break
    return [t[0] for t in tied]


def family_of_best(best_algos: list[str], algo_to_family: dict) -> str:
    fams = {algo_to_family[a] for a in best_algos}
    if "C_feasibility" in fams and len(fams) > 1:
        return "C_feasibility"
    for fam in FAMILY_ORDER:
        if fam in fams:
            return fam
    return next(iter(fams))


def best_member_score(sub: pd.DataFrame, fam: str, algo_to_family: dict):
    best = None
    for _, r in sub.iterrows():
        if algo_to_family[r["algorithm"]] != fam:
            continue
        ever = float(r["ever_hit"])
        final = float(r["final_hit"])
        if "final_fsc_ratio" in r.index and np.isfinite(r["final_fsc_ratio"]):
            ratio = float(r["final_fsc_ratio"])
        else:
            ratio = float(r["final_fsc"]) / 500.0 if np.isfinite(r["final_fsc"]) else 0.0
        tup = (ever, final, ratio)
        if best is None or tup > best:
            best = tup
    return best


def pairwise_win_rate(sub: pd.DataFrame, pred_fam: str, algo_to_family: dict) -> float:
    mine = best_member_score(sub, pred_fam, algo_to_family)
    if mine is None:
        return 0.0
    others = [f for f in FAMILY_ORDER if f != pred_fam]
    wins = 0
    n = 0
    for fam in others:
        theirs = best_member_score(sub, fam, algo_to_family)
        if theirs is None:
            continue
        n += 1
        if mine >= theirs:
            wins += 1
    return float(wins / n) if n else 0.0


def boot_acc(ok: np.ndarray, seed=42, n_boot=2000):
    rng = np.random.default_rng(seed)
    if len(ok) == 0:
        return 0.0, 0.0, 0.0, 0.0
    accs = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(ok), len(ok))
        accs.append(float(ok[ix].mean()))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(ok.mean()), float(np.mean(accs)), float(lo), float(hi)


def eval_block(name, preds, mask, data, algo_to_family, agg_by_tid):
    idxs = np.where(mask)[0]
    ok = []
    for i in idxs:
        pref = str(preds[i])
        best_algos = str(data.iloc[i]["best_algos"]).split("|")
        best_fams = {algo_to_family[a] for a in best_algos}
        ok.append(pref in best_fams)
    ok = np.asarray(ok, dtype=bool)
    acc, boot, lo, hi = boot_acc(ok)
    return {
        "model": name,
        "acc": acc,
        "boot_mean": boot,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "n": int(len(ok)),
        "n_success": int(ok.sum()) if len(ok) else 0,
    }


def main():
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    proto = json.loads(PROTO.read_text(encoding="utf-8"))
    algo_to_family = pool["algo_to_family"]
    raw_path = ROOT / pool.get("out_csv", "results/raw/family_labels_same_family.csv")
    if not raw_path.exists():
        # fallback v1
        raw_path = ROOT / "results/raw/family_labels_same_family.csv"
    df = pd.read_csv(raw_path)
    agg = aggregate_metrics(df)
    hold_rep = pd.read_csv(FORMULA / "holdout_eval_labeled.csv")[
        ["target_idx", "best_family"]
    ].rename(columns={"best_family": "F_rep"})

    rows = []
    agg_by_tid = {}
    for tid, sub in agg.groupby("target_idx"):
        agg_by_tid[int(tid)] = sub
        best_algos = lex_best_algos(sub, algo_to_family)
        f_tr = family_of_best(best_algos, algo_to_family)
        rows.append(
            {
                "target_idx": int(tid),
                "best_algos": "|".join(best_algos),
                "F_tr": f_tr,
            }
        )
    inst = pd.DataFrame(rows).merge(hold_rep, on="target_idx", how="left")
    inst["agree"] = inst["F_rep"] == inst["F_tr"]

    feats = pd.read_csv(FORMULA / "instance_features.csv")
    data = inst.merge(feats, on="target_idx", how="inner")
    payload = json.loads((FORMULA / "formula_mnlogit.json").read_text(encoding="utf-8"))
    keep = payload["features"]
    base = json.loads((FORMULA / "baselines_fit.json").read_text(encoding="utf-8"))

    pred_f = predict_formula(data, keep, payload)
    preds = {
        "formula_mnlogit": pred_f,
        "majority": np.full(len(data), base["majority"]),
        "best_rep": np.full(len(data), base["best_rep"]),
        "rule_m_band": predict_rule_m_band(data, base["rule_m_band"]),
    }

    agree_mask = data["agree"].to_numpy()
    full_mask = np.ones(len(data), dtype=bool)

    results = {"full_suite": [], "agreement_subset": []}
    for split, mask in [("full_suite", full_mask), ("agreement_subset", agree_mask)]:
        print(f"=== {split} n={mask.sum()} ===", flush=True)
        for name, pred in preds.items():
            row = eval_block(name, pred, mask, data, algo_to_family, agg_by_tid)
            results[split].append(row)
            print(
                f"  {name}: Acc={row['acc']:.3f} ({row['n_success']}/{row['n']}) "
                f"CI=[{row['ci95_lo']:.3f},{row['ci95_hi']:.3f}]",
                flush=True,
            )

    # pairwise on full suite for formula
    pair = []
    for i in range(len(data)):
        tid = int(data.iloc[i]["target_idx"])
        pair.append(pairwise_win_rate(agg_by_tid[tid], str(pred_f[i]), algo_to_family))
    pair = np.asarray(pair, dtype=np.float64)

    pred_tbl = data[["target_idx", "F_rep", "F_tr", "agree", "best_algos"]].copy()
    pred_tbl["pred_formula"] = pred_f
    pred_tbl["pairwise_formula"] = pair
    for name, pred in preds.items():
        pred_tbl[f"pred_{name}"] = pred
    pred_tbl.to_csv(FORMULA / "same_family_predictions.csv", index=False)
    data.to_csv(FORMULA / "same_family_labeled.csv", index=False)

    summary = {
        "version": 2,
        "protocol": proto.get("claim"),
        "primary": "agreement_subset / protocolA",
        "n_full": int(len(data)),
        "n_agree": int(agree_mask.sum()),
        "agreement_rate": float(agree_mask.mean()),
        "F_rep_counts": data["F_rep"].value_counts().to_dict(),
        "F_tr_counts": data["F_tr"].value_counts().to_dict(),
        "metrics_full_suite": results["full_suite"],
        "metrics_agreement_subset": results["agreement_subset"],
        "formula_pairwise_win_rate_mean": float(pair.mean()),
        "lex": pool.get("lex"),
        "raw": str(raw_path),
    }
    (FORMULA / "same_family_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    # flat CSV for primary
    rows_csv = []
    for row in results["agreement_subset"]:
        rows_csv.append({**row, "split": "agreement_subset"})
    for row in results["full_suite"]:
        rows_csv.append({**row, "split": "full_suite"})
    pd.DataFrame(rows_csv).to_csv(FORMULA / "same_family_metrics.csv", index=False)
    print(json.dumps(summary, indent=2)[:2200], flush=True)


if __name__ == "__main__":
    main()
