#!/usr/bin/env python3
"""Try 1D-CNN selectors on diet boxes / tabular features (train-CV, holdout once).

Inputs:
  A) tabular: active formula features as length-P sequence
  B) box: per-nutrient (L,U,band,rel_lo,rel_hi) padded to m_max=16
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "formula"
FAMILY_ORDER = ["A_dominance", "B_reference", "C_feasibility", "D_constructive"]
EPS = 1e-12
M_MAX = 16
SEED = 42


def set_seed(s=SEED):
    np.random.seed(s)
    torch.manual_seed(s)


class ConvTab(nn.Module):
    def __init__(self, n_feat: int, n_cls: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(32, n_cls)

    def forward(self, x):  # (B, P)
        h = self.net(x.unsqueeze(1))  # (B, 32, 1)
        return self.fc(h.squeeze(-1))


class ConvBox(nn.Module):
    def __init__(self, n_ch: int, n_cls: int, n_global: int = 0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_ch, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64 + n_global, n_cls)

    def forward(self, box, glob=None):  # box (B, C, M)
        h = self.conv(box).squeeze(-1)
        if glob is not None:
            h = torch.cat([h, glob], dim=1)
        return self.fc(h)


def bootstrap_ci(y_true, y_pred, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    accs = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        accs.append((y_true[ix] == y_pred[ix]).mean())
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(np.mean(accs)), float(lo), float(hi)


def train_epoch(model, opt, loss_fn, loader, device, kind):
    model.train()
    total = 0.0
    for batch in loader:
        opt.zero_grad()
        if kind == "tab":
            x, y = batch
            logits = model(x.to(device))
            y = y.to(device)
        else:
            box, glob, y = batch
            logits = model(box.to(device), glob.to(device))
            y = y.to(device)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        total += float(loss.item()) * len(y)
    return total


@torch.no_grad()
def predict(model, X_or_pack, device, kind, batch=256):
    model.eval()
    preds = []
    if kind == "tab":
        X = torch.tensor(X_or_pack, dtype=torch.float32)
        for i in range(0, len(X), batch):
            logits = model(X[i : i + batch].to(device))
            preds.append(logits.argmax(1).cpu().numpy())
    else:
        box, glob = X_or_pack
        box_t = torch.tensor(box, dtype=torch.float32)
        glob_t = torch.tensor(glob, dtype=torch.float32)
        for i in range(0, len(box_t), batch):
            logits = model(box_t[i : i + batch].to(device), glob_t[i : i + batch].to(device))
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def fit_predict_cv_hold(
    kind,
    train_pack,
    hold_pack,
    ytr,
    yho,
    labels,
    device,
    epochs=80,
    lr=1e-3,
    wd=1e-4,
    patience=12,
):
    n_cls = len(labels)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_scores = []

    def make_model():
        if kind == "tab":
            return ConvTab(train_pack.shape[1], n_cls)
        return ConvBox(train_pack[0].shape[1], n_cls, n_global=train_pack[1].shape[1])

    def make_loader(idx):
        y = torch.tensor(ytr[idx], dtype=torch.long)
        if kind == "tab":
            x = torch.tensor(train_pack[idx], dtype=torch.float32)
            ds = torch.utils.data.TensorDataset(x, y)
        else:
            box = torch.tensor(train_pack[0][idx], dtype=torch.float32)
            glob = torch.tensor(train_pack[1][idx], dtype=torch.float32)
            ds = torch.utils.data.TensorDataset(box, glob, y)
        return torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)

    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(ytr)), ytr)):
        set_seed(SEED + fold)
        model = make_model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        loss_fn = nn.CrossEntropyLoss()
        best_state, best_acc, bad = None, -1.0, 0
        for ep in range(epochs):
            train_epoch(model, opt, loss_fn, make_loader(tr), device, kind)
            if kind == "tab":
                pred = predict(model, train_pack[va], device, kind)
            else:
                pred = predict(
                    model, (train_pack[0][va], train_pack[1][va]), device, kind
                )
            acc = accuracy_score(ytr[va], pred)
            if acc > best_acc:
                best_acc, bad = acc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        cv_scores.append(best_acc)
        print(f"  {kind} fold{fold}: {best_acc:.3f}", flush=True)

    # refit on full train
    set_seed(SEED)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    idx_all = np.arange(len(ytr))
    best_state, best_acc, bad = None, -1.0, 0
    # small internal hold from train for early stop only
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(ytr))
    n_va = max(40, len(ytr) // 10)
    va_i, tr_i = perm[:n_va], perm[n_va:]
    for ep in range(epochs):
        train_epoch(model, opt, loss_fn, make_loader(tr_i), device, kind)
        if kind == "tab":
            pred = predict(model, train_pack[va_i], device, kind)
        else:
            pred = predict(model, (train_pack[0][va_i], train_pack[1][va_i]), device, kind)
        acc = accuracy_score(ytr[va_i], pred)
        if acc > best_acc:
            best_acc, bad = acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    if kind == "tab":
        pred_ho = predict(model, hold_pack, device, kind)
        pred_tr = predict(model, train_pack, device, kind)
    else:
        pred_ho = predict(model, hold_pack, device, kind)
        pred_tr = predict(model, train_pack, device, kind)

    return {
        "cv_acc": float(np.mean(cv_scores)),
        "cv_std": float(np.std(cv_scores)),
        "train_acc": float(accuracy_score(ytr, pred_tr)),
        "holdout_acc": float(accuracy_score(yho, pred_ho)),
        "holdout_balanced_acc": float(balanced_accuracy_score(yho, pred_ho)),
        "holdout_macro_f1": float(f1_score(yho, pred_ho, average="macro", zero_division=0)),
        "pred_hold": pred_ho,
        "model": model,
    }


def build_box_tensors(target_idxs, all_targets, matrix, nutrients):
    by_idx = {int(t["idx"]): t for t in all_targets}
    mu_full = matrix.mean(axis=0)
    boxes = np.zeros((len(target_idxs), 5, M_MAX), dtype=np.float64)
    for i, tid in enumerate(target_idxs):
        t = by_idx[int(tid)]
        box = t["target_array"].astype(np.float64)
        lo, hi = box[:, 0], box[:, 1]
        col = np.asarray(t["col_idx"], dtype=np.int32)
        mu = mu_full[col]
        band = np.maximum(hi - lo, 0.0)
        m = min(len(col), M_MAX)
        boxes[i, 0, :m] = lo[:m]
        boxes[i, 1, :m] = hi[:m]
        boxes[i, 2, :m] = band[:m]
        boxes[i, 3, :m] = lo[:m] / np.maximum(mu[:m], EPS)
        boxes[i, 4, :m] = hi[:m] / np.maximum(mu[:m], EPS)
    # log1p abs for raw scales
    boxes[:, 0:3, :] = np.log1p(np.abs(boxes[:, 0:3, :]))
    boxes[:, 3:5, :] = np.log1p(np.abs(boxes[:, 3:5, :]))
    return boxes


def main():
    from common import load_data

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)

    summary = json.loads((OUT / "fit_summary.json").read_text(encoding="utf-8"))
    feats = summary["active_features"]
    train = pd.read_csv(OUT / "train_fit_labeled.csv")
    hold = pd.read_csv(OUT / "holdout_eval_labeled.csv")
    labels = sorted(set(train["best_family"]), key=lambda c: FAMILY_ORDER.index(c))
    lab_to_i = {c: i for i, c in enumerate(labels)}
    ytr = np.array([lab_to_i[v] for v in train["best_family"]], dtype=np.int64)
    yho = np.array([lab_to_i[v] for v in hold["best_family"]], dtype=np.int64)
    ytr_name = train["best_family"].to_numpy()
    yho_name = hold["best_family"].to_numpy()

    # --- A: tabular CNN ---
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(train[feats].to_numpy())
    Xho = scaler.transform(hold[feats].to_numpy())
    print("=== ConvTab on formula features ===", flush=True)
    tab = fit_predict_cv_hold("tab", Xtr, Xho, ytr, yho, labels, device)

    # --- B: box CNN ---
    print("Loading boxes...", flush=True)
    matrix, meal_tags, nutrients, all_targets = load_data(
        str(ROOT / "data" / "nhanes.csv"),
        str(ROOT / "data" / "food_type.csv"),
        str(ROOT / "data" / "target.csv"),
    )
    box_tr = build_box_tensors(train["target_idx"].tolist(), all_targets, matrix, nutrients)
    box_ho = build_box_tensors(hold["target_idx"].tolist(), all_targets, matrix, nutrients)
    # standardize channels jointly on train
    b_mean = box_tr.mean(axis=(0, 2), keepdims=True)
    b_std = box_tr.std(axis=(0, 2), keepdims=True) + 1e-8
    box_tr = (box_tr - b_mean) / b_std
    box_ho = (box_ho - b_mean) / b_std
    glob_feats = ["m", "sigma_p10", "sigma_p50", "log_box_vol_proxy", "frac_zero_lo"]
    g_scaler = StandardScaler()
    Gtr = g_scaler.fit_transform(train[glob_feats].to_numpy())
    Gho = g_scaler.transform(hold[glob_feats].to_numpy())
    print("=== ConvBox on nutrient box + globals ===", flush=True)
    box = fit_predict_cv_hold(
        "box", (box_tr, Gtr), (box_ho, Gho), ytr, yho, labels, device
    )

    rows = []
    for name, res in [("cnn_tabular", tab), ("cnn_box", box)]:
        pred_name = np.array(labels)[res["pred_hold"]]
        boot, lo, hi = bootstrap_ci(yho_name, pred_name)
        row = {
            "model": name,
            "cv_acc": res["cv_acc"],
            "cv_std": res["cv_std"],
            "train_acc": res["train_acc"],
            "holdout_acc": res["holdout_acc"],
            "holdout_balanced_acc": res["holdout_balanced_acc"],
            "holdout_macro_f1": res["holdout_macro_f1"],
            "boot_mean": boot,
            "ci95_lo": lo,
            "ci95_hi": hi,
        }
        rows.append(row)
        print(
            f"{name}: CV={res['cv_acc']:.3f} hold={res['holdout_acc']:.3f} "
            f"bal={res['holdout_balanced_acc']:.3f} CI=[{lo:.3f},{hi:.3f}]",
            flush=True,
        )
        print(pd.crosstab(yho_name, pred_name, rownames=["true"], colnames=["pred"]), flush=True)

    # reference rows from previous refit if present
    ref_path = OUT / "holdout_metrics_refit.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        for _, r in ref.iterrows():
            if r["model"] in ("mnlogit_C1", "xgb_n200_d3_lr0.05", "majority"):
                rows.append(
                    {
                        "model": f"ref_{r['model']}",
                        "cv_acc": None,
                        "cv_std": None,
                        "train_acc": None,
                        "holdout_acc": float(r["holdout_acc"]),
                        "holdout_balanced_acc": float(r["holdout_balanced_acc"]),
                        "holdout_macro_f1": float(r["holdout_macro_f1"]),
                        "boot_mean": float(r["boot_mean"]),
                        "ci95_lo": float(r["ci95_lo"]),
                        "ci95_hi": float(r["ci95_hi"]),
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "holdout_metrics_cnn.csv", index=False)
    (OUT / "cnn_summary.json").write_text(
        json.dumps({"device": str(device), "labels": labels, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print("wrote", OUT / "holdout_metrics_cnn.csv", flush=True)


if __name__ == "__main__":
    main()
