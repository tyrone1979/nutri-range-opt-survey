#!/usr/bin/env python3
"""GBDT + SHAP on train_fit features; compare to formula coefficients.

SHAP is explanatory only — does not retune the formula.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "formula"
FAMILY_ORDER = ["A_dominance", "B_reference", "C_feasibility", "D_constructive"]


def main():
    train = pd.read_csv(OUT / "train_fit_labeled.csv")
    coef = pd.read_csv(OUT / "formula_coefficients.csv", index_col=0)
    summary = json.loads((OUT / "fit_summary.json").read_text(encoding="utf-8"))
    feats = summary["active_features"]
    X = train[feats]
    y = train["best_family"].to_numpy()

    # Multiclass TreeSHAP needs XGBoost (sklearn GBDT TreeExplainer is binary-only).
    from xgboost import XGBClassifier

    label_set = sorted(set(y.tolist()), key=lambda c: FAMILY_ORDER.index(c))
    y_code = np.array([label_set.index(v) for v in y], dtype=np.int32)

    def make_xgb():
        return XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=len(label_set),
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=4,
        )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv = []
    for tr, va in skf.split(X, y_code):
        clf_f = make_xgb()
        clf_f.fit(X.iloc[tr], y_code[tr])
        pred = np.array(label_set)[clf_f.predict(X.iloc[va])]
        cv.append(float((pred == y[va]).mean()))
    print(f"XGB CV acc={np.mean(cv):.3f}±{np.std(cv):.3f}", flush=True)

    clf = make_xgb()
    clf.fit(X, y_code)
    train_acc = float((np.array(label_set)[clf.predict(X)] == y).mean())
    print(f"XGB train acc={train_acc:.3f}", flush=True)

    # Also fit sklearn GBDT for permutation importance backup narrative
    gbdt = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
    )
    gbdt.fit(X, y)

    pi = permutation_importance(clf, X, y_code, n_repeats=20, random_state=42, n_jobs=4)
    pi_df = pd.DataFrame(
        {
            "feature": feats,
            "perm_importance_mean": pi.importances_mean,
            "perm_importance_std": pi.importances_std,
            "xgb_feature_importance": clf.feature_importances_,
            "gbdt_feature_importance": gbdt.feature_importances_,
        }
    ).sort_values("perm_importance_mean", ascending=False)
    pi_df.to_csv(OUT / "shap_perm_importance.csv", index=False)

    shap_ok = False
    shap_err = None
    try:
        import shap

        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            mean_abs = {
                str(label_set[i]): np.abs(sv[i]).mean(axis=0).tolist()
                for i in range(len(label_set))
            }
            global_abs = np.mean([np.abs(s) for s in sv], axis=0).mean(axis=0)
            sv_maj = sv[label_set.index(pd.Series(y).value_counts().idxmax())]
        else:
            arr = np.asarray(sv)
            # xgboost often returns (n, p, c)
            if arr.ndim == 3 and arr.shape[1] == len(feats):
                mean_abs = {
                    str(label_set[i]): np.abs(arr[:, :, i]).mean(axis=0).tolist()
                    for i in range(len(label_set))
                }
                global_abs = np.abs(arr).mean(axis=(0, 2))
                maj_i = label_set.index(pd.Series(y).value_counts().idxmax())
                sv_maj = arr[:, :, maj_i]
            elif arr.ndim == 3:
                mean_abs = {
                    str(label_set[i]): np.abs(arr[:, i, :]).mean(axis=0).tolist()
                    for i in range(len(label_set))
                }
                global_abs = np.abs(arr).mean(axis=(0, 1))
                maj_i = label_set.index(pd.Series(y).value_counts().idxmax())
                sv_maj = arr[:, maj_i, :]
            else:
                mean_abs = {"all": np.abs(arr).mean(axis=0).tolist()}
                global_abs = np.abs(arr).mean(axis=0)
                sv_maj = arr

        shap_tbl = pd.DataFrame({"feature": feats, "mean_abs_shap": global_abs})
        for cls, vals in mean_abs.items():
            shap_tbl[f"mean_abs_shap_{cls}"] = vals
        shap_tbl = shap_tbl.sort_values("mean_abs_shap", ascending=False)
        shap_tbl.to_csv(OUT / "shap_mean_abs.csv", index=False)

        top_f = str(shap_tbl.iloc[0]["feature"])
        maj = pd.Series(y).value_counts().idxmax()
        dep = pd.DataFrame(
            {
                "target_idx": train["target_idx"],
                "feature_value": X[top_f],
                "shap_value": sv_maj[:, feats.index(top_f)],
                "class": maj,
                "feature": top_f,
            }
        )
        dep.to_csv(OUT / "shap_dependence_top.csv", index=False)
        shap_ok = True
        print("SHAP mean |phi| top:", shap_tbl.head(5).to_dict("records"), flush=True)
    except Exception as e:  # noqa: BLE001
        shap_err = str(e)
        print("SHAP unavailable:", shap_err, flush=True)

    # Compare formula |coef| (mean over classes) vs SHAP/perm ranks
    # coef rows are classes; drop intercept col already separate
    coef_feats = [c for c in coef.columns if c != "intercept" and c in feats]
    mean_abs_coef = coef[coef_feats].abs().mean(axis=0)
    cmp = pd.DataFrame(
        {
            "feature": feats,
            "formula_mean_abs_coef": [float(mean_abs_coef.get(f, 0.0)) for f in feats],
            "xgb_importance": clf.feature_importances_,
            "gbdt_importance": gbdt.feature_importances_,
            "perm_importance": pi.importances_mean,
        }
    )
    if shap_ok:
        sa = pd.read_csv(OUT / "shap_mean_abs.csv")
        cmp = cmp.merge(sa[["feature", "mean_abs_shap"]], on="feature", how="left")
    for col in ["formula_mean_abs_coef", "xgb_importance", "gbdt_importance", "perm_importance"] + (
        ["mean_abs_shap"] if shap_ok else []
    ):
        if col in cmp.columns:
            cmp[f"rank_{col}"] = cmp[col].rank(ascending=False)
    cmp.to_csv(OUT / "formula_vs_shap_compare.csv", index=False)

    payload = {
        "model": "xgboost_multiclass",
        "label_set": label_set,
        "xgb_cv_acc": float(np.mean(cv)),
        "xgb_cv_std": float(np.std(cv)),
        "xgb_train_acc": train_acc,
        "shap_ok": shap_ok,
        "shap_error": shap_err,
        "top_perm": pi_df.head(8).to_dict("records"),
        "note": "SHAP/XGB explanatory only; formula coefficients unchanged.",
    }
    (OUT / "shap_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2)[:1500], flush=True)


if __name__ == "__main__":
    main()
