#!/usr/bin/env python3
"""Fit interpretable multinomial formula on train_fit; score holdout vs baselines.

Uses only train_fit for CV / coefficient fit. Holdout is scored once.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "results" / "prereg"
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "formula"

ALGO_TO_FAMILY = {
    # v2 train representatives
    "SMSEMOA": "A_dominance",
    "MOEAD": "B_reference",
    "CTAEA": "C_feasibility",
    "Greedy": "D_constructive",
    # v1 / transfer members (kept for same-family aggregation)
    "NSGA2": "A_dominance",
    "SPEA2": "A_dominance",
    "RVEA": "B_reference",
    "MA": "C_feasibility",
    "RandomRepair": "D_constructive",
}
TRAIN_REPS = ["SMSEMOA", "MOEAD", "CTAEA", "Greedy"]
FAMILY_ORDER = ["A_dominance", "B_reference", "C_feasibility", "D_constructive"]
FEATURE_NAMES = [
    "m",
    "band_mean",
    "band_min",
    "rel_lo_mean",
    "rel_hi_mean",
    "rel_band_mean",
    "log_box_vol_proxy",
    "log_N",
    "k_width",
    "has_meal",
    "sigma_p50",
    "sigma_p10",
    "frac_zero_lo",
]
EPS = 1e-12


def aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"].copy() if "status" in df.columns else df.copy()
    ffg_col = "FFG_evals" if "FFG_evals" in ok.columns else "ffg_evals"
    agg_kw = dict(
        ever_hit=("ever_hit", "mean"),
        final_hit=("final_hit", "mean"),
        final_fsc=("final_fsc", "mean"),
        m=("m", "first"),
        n_reps=("rep", "count"),
    )
    if "final_fsc_ratio" in ok.columns:
        agg_kw["final_fsc_ratio"] = ("final_fsc_ratio", "mean")
    if ffg_col in ok.columns:
        agg_kw["FFG_evals"] = (ffg_col, "mean")
    g = ok.groupby(["target_idx", "algorithm"], as_index=False).agg(**agg_kw)
    if "final_fsc_ratio" not in g.columns:
        # fallback: assume pop_size 500 for population solvers; RR/Greedy ratio may already be set in raw
        g["final_fsc_ratio"] = g["final_fsc"] / 500.0
    if "FFG_evals" not in g.columns:
        g["FFG_evals"] = np.nan
    return g


def lex_label(per_algo: pd.DataFrame) -> str:
    """Maximize (ever, final, fsc_ratio). Residual tie: prefer C else FAMILY_ORDER."""
    rows = []
    for algo, fam in ALGO_TO_FAMILY.items():
        sub = per_algo[per_algo["algorithm"] == algo]
        if sub.empty:
            rows.append((fam, -1.0, -1.0, -1.0))
            continue
        r = sub.iloc[0]
        ratio = float(r["final_fsc_ratio"]) if "final_fsc_ratio" in r.index else float(r["final_fsc"]) / 500.0
        if not np.isfinite(ratio):
            ratio = 0.0
        rows.append((fam, float(r["ever_hit"]), float(r["final_hit"]), ratio))
    best = max(rows, key=lambda t: (t[1], t[2], t[3]))
    tied = [t[0] for t in rows if (t[1], t[2], t[3]) == (best[1], best[2], best[3])]
    if "C_feasibility" in tied:
        return "C_feasibility"
    for fam in FAMILY_ORDER:
        if fam in tied:
            return fam
    return best[0]


def labels_from_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    agg = aggregate_metrics(df)
    rows = []
    for tid, sub in agg.groupby("target_idx"):
        lab = lex_label(sub)
        rec = {"target_idx": int(tid), "best_family": lab}
        for algo, fam in ALGO_TO_FAMILY.items():
            s = sub[sub["algorithm"] == algo]
            if s.empty:
                rec[f"{fam}_ever"] = 0.0
                rec[f"{fam}_final"] = 0.0
                rec[f"{fam}_fsc"] = 0.0
                rec[f"{fam}_fsc_ratio"] = 0.0
                rec[f"{fam}_ffg"] = float("nan")
            else:
                r = s.iloc[0]
                rec[f"{fam}_ever"] = float(r["ever_hit"])
                rec[f"{fam}_final"] = float(r["final_hit"])
                rec[f"{fam}_fsc"] = float(r["final_fsc"])
                rec[f"{fam}_fsc_ratio"] = float(r["final_fsc_ratio"])
                rec[f"{fam}_ffg"] = float(r["FFG_evals"]) if "FFG_evals" in r.index else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def scale_band(mat, lo, hi, means):
    band = np.maximum(hi - lo, 0.0)
    scale = np.maximum(band, np.where(means > 0, means, 1.0))
    scale = np.where(scale > 0, scale, 1.0)
    return mat / scale, lo / scale, hi / scale


def sigma_of(total, lo, hi) -> float:
    return float(np.maximum(0.0, lo - total).sum() + np.maximum(0.0, total - hi).sum())


def probe_sigma_pct(mat_sub, lo, hi, means, n_samples, seed, kmin, kmax):
    Xs, los, his = scale_band(mat_sub, lo, hi, means)
    rng = np.random.default_rng(seed)
    n = Xs.shape[0]
    sigs = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        k = int(rng.integers(kmin, kmax + 1))
        idx = rng.choice(n, size=k, replace=False)
        sigs[i] = sigma_of(Xs[idx].sum(axis=0), los, his)
    return float(np.percentile(sigs, 10)), float(np.percentile(sigs, 50))


def compute_features_for_targets(
    target_idxs: list[int],
    matrix: np.ndarray,
    nutrients: list[str],
    all_targets: list[dict],
    has_meal: int = 0,
    kmin: int = 5,
    kmax: int = 30,
    n_sigma: int = 200,
    sigma_seed: int = 42,
) -> pd.DataFrame:
    by_idx = {int(t["idx"]): t for t in all_targets}
    mu_full = matrix.mean(axis=0)
    log_N = float(np.log(matrix.shape[0]))
    k_width = float(kmax - kmin)
    rows = []
    t0 = time.time()
    for i, tid in enumerate(target_idxs):
        t = by_idx[int(tid)]
        box = t["target_array"].astype(np.float64)
        lo, hi = box[:, 0], box[:, 1]
        col = np.asarray(t["col_idx"], dtype=np.int32)
        mat = matrix[:, col].astype(np.float64)
        mu = mu_full[col]
        band = np.maximum(hi - lo, 0.0)
        m = int(len(col))
        p10, p50 = probe_sigma_pct(
            mat, lo, hi, mu, n_sigma, sigma_seed + int(tid) * 10007, kmin, kmax
        )
        rows.append(
            {
                "target_idx": int(tid),
                "m": float(m),
                "band_mean": float(band.mean()),
                "band_min": float(band.min() if m else 0.0),
                "rel_lo_mean": float(np.mean(lo / np.maximum(mu, EPS))),
                "rel_hi_mean": float(np.mean(hi / np.maximum(mu, EPS))),
                "rel_band_mean": float(np.mean(band / np.maximum(mu, EPS))),
                "log_box_vol_proxy": float(
                    np.sum(np.log(np.maximum(band, EPS) / np.maximum(mu, EPS)))
                ),
                "log_N": log_N,
                "k_width": k_width,
                "has_meal": float(has_meal),
                "sigma_p50": p50,
                "sigma_p10": p10,
                "frac_zero_lo": float(np.mean(lo <= 0.0)),
            }
        )
        if (i + 1) % 50 == 0 or i + 1 == len(target_idxs):
            print(
                f"  features {i+1}/{len(target_idxs)} in {time.time()-t0:.1f}s",
                flush=True,
            )
    return pd.DataFrame(rows)


def accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def fit_rule_m_band(X: pd.DataFrame, y: np.ndarray, seed: int = 42):
    """Train-only CV search for m_star, t_star, u_star."""
    m_vals = sorted(set(int(v) for v in X["m"].unique()) | {6, 9, 12, 16})
    rb = X["rel_band_mean"].to_numpy()
    qs = np.unique(np.quantile(rb, np.linspace(0.1, 0.9, 9)))
    best = None
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    y = np.asarray(y)
    for m_star in m_vals:
        for t_star in qs:
            for u_star in qs:
                if u_star < t_star:
                    continue
                scores = []
                for tr, va in skf.split(X, y):
                    pred = []
                    for i in va:
                        mi = float(X.iloc[i]["m"])
                        rbi = float(X.iloc[i]["rel_band_mean"])
                        if mi >= m_star:
                            pred.append("A_dominance")
                        elif rbi <= t_star:
                            pred.append("C_feasibility")
                        elif rbi >= u_star:
                            pred.append("D_constructive")
                        else:
                            pred.append("B_reference")
                    scores.append(accuracy(y[va], pred))
                mean_s = float(np.mean(scores))
                if best is None or mean_s > best[0]:
                    best = (mean_s, m_star, float(t_star), float(u_star))
    return {
        "cv_acc": best[0],
        "m_star": best[1],
        "t_star": best[2],
        "u_star": best[3],
    }


def predict_rule_m_band(X: pd.DataFrame, params: dict) -> np.ndarray:
    out = []
    for _, r in X.iterrows():
        if float(r["m"]) >= params["m_star"]:
            out.append("A_dominance")
        elif float(r["rel_band_mean"]) <= params["t_star"]:
            out.append("C_feasibility")
        elif float(r["rel_band_mean"]) >= params["u_star"]:
            out.append("D_constructive")
        else:
            out.append("B_reference")
    return np.asarray(out)


def bootstrap_ci(y_true, y_pred, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    accs = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        accs.append(accuracy(y_true[ix], y_pred[ix]))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(np.mean(accs)), float(lo), float(hi)


def main():
    from common import load_data

    OUT.mkdir(parents=True, exist_ok=True)
    feat_meta = json.loads((PREREG / "features.json").read_text(encoding="utf-8"))
    sigma_cfg = feat_meta["sigma_probe"]

    print("Loading labels...", flush=True)
    train_lab = labels_from_raw(RAW / "family_labels_train_fit.csv")
    hold_lab = labels_from_raw(RAW / "family_labels_holdout_eval.csv")
    print("train label counts:", train_lab["best_family"].value_counts().to_dict(), flush=True)
    print("holdout label counts:", hold_lab["best_family"].value_counts().to_dict(), flush=True)

    print("Loading food/target data...", flush=True)
    matrix, meal_tags, nutrients, all_targets = load_data(
        str(ROOT / "data" / "nhanes.csv"),
        str(ROOT / "data" / "food_type.csv"),
        str(ROOT / "data" / "target.csv"),
    )

    all_idxs = sorted(set(train_lab["target_idx"]) | set(hold_lab["target_idx"]))
    print(f"Computing features for {len(all_idxs)} targets...", flush=True)
    feats = compute_features_for_targets(
        all_idxs,
        matrix,
        nutrients,
        all_targets,
        has_meal=0,
        kmin=int(sigma_cfg["kmin"]),
        kmax=int(sigma_cfg["kmax"]),
        n_sigma=int(sigma_cfg["n_samples"]),
        sigma_seed=int(sigma_cfg["seed"]),
    )
    feats.to_csv(OUT / "instance_features.csv", index=False)

    train = train_lab.merge(feats, on="target_idx", how="inner")
    hold = hold_lab.merge(feats, on="target_idx", how="inner")
    train.to_csv(OUT / "train_fit_labeled.csv", index=False)
    hold.to_csv(OUT / "holdout_eval_labeled.csv", index=False)

    Xtr = train[FEATURE_NAMES]
    ytr = train["best_family"].to_numpy()
    Xho = hold[FEATURE_NAMES]
    yho = hold["best_family"].to_numpy()

    # Drop constant / near-constant columns on train
    keep = [c for c in FEATURE_NAMES if Xtr[c].std(ddof=0) > 1e-12]
    dropped = [c for c in FEATURE_NAMES if c not in keep]
    print("active features:", keep, "dropped:", dropped, flush=True)

    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr[keep])
    Zho = scaler.transform(Xho[keep])

    # Classes present in train (B may be absent)
    classes = sorted(set(ytr.tolist()), key=lambda c: FAMILY_ORDER.index(c))
    print("train classes:", classes, flush=True)

    # CV select C for L2 multinomial logistic
    C_grid = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []
    best_C, best_cv = None, -1.0
    for C in C_grid:
        folds = []
        for tr_i, va_i in skf.split(Ztr, ytr):
            clf = LogisticRegression(
                multi_class="multinomial",
                solver="lbfgs",
                max_iter=2000,
                C=C,
                random_state=42,
            )
            clf.fit(Ztr[tr_i], ytr[tr_i])
            pred = clf.predict(Ztr[va_i])
            folds.append(accuracy(ytr[va_i], pred))
        mean_cv = float(np.mean(folds))
        cv_rows.append({"C": C, "cv_acc": mean_cv, "cv_std": float(np.std(folds))})
        print(f"  C={C}: CV={mean_cv:.3f}±{np.std(folds):.3f}", flush=True)
        if mean_cv > best_cv:
            best_cv, best_C = mean_cv, C

    clf = LogisticRegression(
        multi_class="multinomial",
        solver="lbfgs",
        max_iter=2000,
        C=best_C,
        random_state=42,
    )
    clf.fit(Ztr, ytr)
    formula_pred_tr = clf.predict(Ztr)
    formula_pred_ho = clf.predict(Zho)

    # Coefficients in original standardized space; also raw feature names
    coef_payload = {
        "C": best_C,
        "cv_acc": best_cv,
        "classes": list(clf.classes_),
        "features": keep,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "intercept": clf.intercept_.tolist(),
        "coef": clf.coef_.tolist(),  # shape (n_classes, n_features) for multinomial
        "note": "P(class)=softmax(intercept + coef·z), z=(x-mean)/scale",
    }
    (OUT / "formula_mnlogit.json").write_text(
        json.dumps(coef_payload, indent=2), encoding="utf-8"
    )
    pd.DataFrame(cv_rows).to_csv(OUT / "formula_cv_C.csv", index=False)

    # Readable coefficient table
    coef_df = pd.DataFrame(clf.coef_, index=list(clf.classes_), columns=keep)
    coef_df.insert(0, "intercept", clf.intercept_)
    coef_df.to_csv(OUT / "formula_coefficients.csv")

    # Baselines (train only)
    majority = train["best_family"].value_counts().idxmax()
    # best_rep: family with highest mean ever then final then fsc across instances
    fam_means = []
    for fam in FAMILY_ORDER:
        fam_means.append(
            (
                fam,
                float(train[f"{fam}_ever"].mean()),
                float(train[f"{fam}_final"].mean()),
                float(train[f"{fam}_fsc"].mean()),
            )
        )
    best_rep = max(fam_means, key=lambda t: (t[1], t[2], t[3]))[0]
    rule = fit_rule_m_band(Xtr, ytr, seed=42)
    print("majority=", majority, "best_rep=", best_rep, "rule=", rule, flush=True)

    baselines = {
        "majority": majority,
        "best_rep": best_rep,
        "rule_m_band": rule,
        "fam_means": [
            {"family": a, "ever": b, "final": c, "fsc": d} for a, b, c, d in fam_means
        ],
    }
    (OUT / "baselines_fit.json").write_text(
        json.dumps(baselines, indent=2), encoding="utf-8"
    )

    pred_majority_ho = np.full(len(yho), majority)
    pred_bestrep_ho = np.full(len(yho), best_rep)
    pred_rule_ho = predict_rule_m_band(Xho, rule)

    results = []
    for name, pred in [
        ("formula_mnlogit", formula_pred_ho),
        ("majority", pred_majority_ho),
        ("best_rep", pred_bestrep_ho),
        ("rule_m_band", pred_rule_ho),
    ]:
        acc = accuracy(yho, pred)
        boot_mean, lo, hi = bootstrap_ci(yho, pred)
        results.append(
            {
                "model": name,
                "holdout_acc": acc,
                "boot_mean": boot_mean,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "n": int(len(yho)),
            }
        )
        print(
            f"holdout {name}: acc={acc:.3f} CI95=[{lo:.3f},{hi:.3f}]",
            flush=True,
        )

    # Train acc for reference
    results.append(
        {
            "model": "formula_mnlogit_train",
            "holdout_acc": accuracy(ytr, formula_pred_tr),
            "boot_mean": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "n": int(len(ytr)),
        }
    )
    pd.DataFrame(results).to_csv(OUT / "holdout_metrics.csv", index=False)

    pred_tbl = hold[["target_idx", "best_family"]].copy()
    pred_tbl["pred_formula"] = formula_pred_ho
    pred_tbl["pred_majority"] = pred_majority_ho
    pred_tbl["pred_best_rep"] = pred_bestrep_ho
    pred_tbl["pred_rule_m_band"] = pred_rule_ho
    pred_tbl.to_csv(OUT / "holdout_predictions.csv", index=False)

    summary = {
        "train_n": int(len(train)),
        "holdout_n": int(len(hold)),
        "train_label_counts": train["best_family"].value_counts().to_dict(),
        "holdout_label_counts": hold["best_family"].value_counts().to_dict(),
        "dropped_features": dropped,
        "active_features": keep,
        "best_C": best_C,
        "cv_acc": best_cv,
        "holdout_metrics": results,
        "baselines": baselines,
        "unfavorable_note": (
            "B_reference has zero train_fit wins"
            if "B_reference" not in classes
            else None
        ),
    }
    (OUT / "fit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("wrote", OUT, flush=True)
    print(json.dumps(summary, indent=2)[:2000], flush=True)


if __name__ == "__main__":
    main()
