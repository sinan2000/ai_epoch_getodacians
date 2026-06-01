"""
pilot_experiment.py — Quick feasibility test for the Bachelor proposal.

Trains two minimal models on per-track (RCS_μ, RCS_σ) inputs:
  1. A deterministic MLP (baseline)
  2. A 5-member Ensembles MLP (the paper's strongest method)

Evaluates two questions:
  RQ1-pilot: Does ensemble entropy rise with within-track σ?
             → bin test tracks by σ, compare mean entropy per bin.
  RQ2-pilot: Does entropy flag wrong predictions?
             → AUROC of entropy as a wrong-prediction detector.

Designed to run in <60 s on CPU. No GPU required.

Inputs:
  --train-csv     Path to AI Cup train_data.csv (raw, with trajectory column)
  --ewkb-module   Path to the directory containing your ewkb.py
                  (so this script can import parse_ewkb_trajectory)

Usage:
  python pilot_experiment.py \\
      --train-csv data/raw/train_data.csv \\
      --ewkb-module src/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from scipy.stats import spearmanr

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────
# Model: minimal two-input MLP from the paper (Fig. 4), adapted to
# 9-class output. Two parallel input branches (one for μ, one for σ),
# concatenate, then two hidden layers, then classification head.
# ─────────────────────────────────────────────────────────────────────
class TwoInputMLP(nn.Module):
    """MLP with separate μ and σ input branches that concatenate."""

    def __init__(self, d_in: int, n_classes: int, h: int = 16):
        super().__init__()
        # Parallel input branches — each sees one of (μ, σ)
        self.branch_mu = nn.Linear(d_in, h)
        self.branch_sigma = nn.Linear(d_in, h)
        # After concat: 2h → 2h → n_classes
        self.fc1 = nn.Linear(2 * h, 2 * h)
        self.fc2 = nn.Linear(2 * h, n_classes)

    def forward(self, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        a = F.relu(self.branch_mu(mu))
        b = F.relu(self.branch_sigma(sigma))
        x = torch.cat([a, b], dim=-1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)  # raw logits


def train_one(
    X_mu: np.ndarray,
    X_sigma: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    seed: int,
    n_epochs: int = 300,
    lr: float = 1e-3,
) -> TwoInputMLP:
    """Train a single TwoInputMLP from scratch with given seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TwoInputMLP(d_in=X_mu.shape[1], n_classes=n_classes, h=16)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    Xm = torch.tensor(X_mu, dtype=torch.float32)
    Xs = torch.tensor(X_sigma, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)

    # Full-batch training is fine for ~2k samples × 2D input
    for ep in range(n_epochs):
        model.train()
        opt.zero_grad()
        logits = model(Xm, Xs)
        loss = F.cross_entropy(logits, yt)
        loss.backward()
        opt.step()
    return model


def predict_proba(model: nn.Module, X_mu: np.ndarray, X_sigma: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        Xm = torch.tensor(X_mu, dtype=torch.float32)
        Xs = torch.tensor(X_sigma, dtype=torch.float32)
        logits = model(Xm, Xs)
        return F.softmax(logits, dim=-1).numpy()


def predict_proba_ensemble(
    models: list[nn.Module], X_mu: np.ndarray, X_sigma: np.ndarray
) -> np.ndarray:
    """Average softmax outputs over ensemble members."""
    probs = [predict_proba(m, X_mu, X_sigma) for m in models]
    return np.mean(probs, axis=0)


def entropy(probs: np.ndarray) -> np.ndarray:
    """Per-row Shannon entropy in nats, normalized to [0, 1] by log(n_classes)."""
    p = np.clip(probs, 1e-12, 1.0)
    H = -np.sum(p * np.log(p), axis=1) / np.log(probs.shape[1])
    return H


# ─────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────
def build_mu_sigma_dataset(train_csv: Path, parse_fn) -> pd.DataFrame:
    """Decode every track's RCS trajectory into (μ_rcs, σ_rcs)."""
    print(f"[data] loading {train_csv}")
    df = pd.read_csv(train_csv)
    print(f"[data] {len(df):,} rows; computing per-track RCS (μ, σ)...")

    rows = []
    for _, r in df.iterrows():
        try:
            pts = parse_fn(r["trajectory"])
        except Exception:
            continue
        if len(pts) < 3:
            continue
        rcs = np.array([p[3] for p in pts], dtype=float)  # 4th element is RCS
        rows.append({
            "track_id":  r["track_id"],
            "bird_group": r["bird_group"],
            "rcs_mu":    float(np.mean(rcs)),
            "rcs_sigma": float(np.std(rcs)),
            "n_points":  len(rcs),
        })
    out = pd.DataFrame(rows)
    print(f"[data] parsed {len(out):,} tracks")
    return out


# ─────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────
def sigma_stratified_entropy(
    sigmas: np.ndarray, ents: np.ndarray, label: str, n_bins: int = 5
) -> None:
    """Bin tracks by σ, report mean entropy per bin + Spearman."""
    # Use quantile bins so each bin has comparable n
    bins = np.quantile(sigmas, np.linspace(0, 1, n_bins + 1))
    bin_idx = np.clip(np.digitize(sigmas, bins[1:-1]), 0, n_bins - 1)
    print(f"\n[{label}] σ-stratified entropy:")
    print(f"  {'bin':>4}  {'σ range':>16}  {'n':>5}  {'mean H':>8}")
    for b in range(n_bins):
        mask = bin_idx == b
        s_lo, s_hi = bins[b], bins[b + 1]
        print(f"  {b+1:>4}  {s_lo:6.2f} – {s_hi:6.2f}  "
              f"{mask.sum():>5d}  {ents[mask].mean():>8.3f}")
    rho, p = spearmanr(sigmas, ents)
    flag = " *** trending +" if rho > 0 and p < 0.05 else (
        " ** flat/negative" if abs(rho) < 0.05 or rho < 0 else ""
    )
    print(f"  Spearman ρ(σ, entropy) = {rho:+.3f}  (p={p:.4f}){flag}")


def wrong_prediction_auroc(
    probs: np.ndarray, y_true: np.ndarray, label: str
) -> None:
    """AUROC of entropy as a wrong-prediction detector."""
    ents = entropy(probs)
    y_pred = np.argmax(probs, axis=1)
    is_wrong = (y_pred != y_true).astype(int)
    acc = accuracy_score(y_true, y_pred)
    if is_wrong.sum() == 0 or is_wrong.sum() == len(is_wrong):
        print(f"\n[{label}] degenerate: all preds correct or all wrong; "
              f"AUROC undefined")
        return
    auroc = roc_auc_score(is_wrong, ents)
    flag = (" *** strong"   if auroc > 0.70 else
            " ** moderate"  if auroc > 0.60 else
            " * weak"       if auroc > 0.55 else
            " ✗ near chance")
    print(f"\n[{label}] accuracy = {acc:.3f}")
    print(f"[{label}] AUROC(entropy → wrong-prediction) = {auroc:.3f}{flag}")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True, type=Path)
    ap.add_argument(
        "--ewkb-module", required=True, type=Path,
        help="Directory containing ewkb.py with parse_ewkb_trajectory",
    )
    ap.add_argument("--cache", type=Path, default=Path("pilot_cache.parquet"),
                    help="Cache parsed (μ, σ) to avoid reparsing")
    ap.add_argument("--n-ensemble", type=int, default=5)
    ap.add_argument("--n-epochs", type=int, default=300)
    args = ap.parse_args()

    # ── Import ewkb parser ─────────────────────────────────────────
    sys.path.insert(0, str(args.ewkb_module.resolve()))
    try:
        from ewkb import parse_ewkb_trajectory
    except ImportError as e:
        sys.exit(f"Could not import ewkb.parse_ewkb_trajectory: {e}")

    # ── Build / load dataset ──────────────────────────────────────
    if args.cache.exists():
        print(f"[data] loading cached parquet from {args.cache}")
        ds = pd.read_parquet(args.cache)
    else:
        ds = build_mu_sigma_dataset(args.train_csv, parse_ewkb_trajectory)
        ds.to_parquet(args.cache)
        print(f"[data] cached to {args.cache}")

    # ── Encode labels, scale features ─────────────────────────────
    le = LabelEncoder()
    y = le.fit_transform(ds["bird_group"].values)
    n_classes = len(le.classes_)

    # Two-input setup: branch 1 sees μ, branch 2 sees σ.
    # For d=1 (RCS only) we'd have shape (n, 1) but networks generalize
    # better with d≥2, so we duplicate σ into a (σ, log(1+n_points))
    # feature — no information from anywhere else, just a stabilizer.
    # The PURE-RCS variant uses only (μ_rcs) and (σ_rcs) as 1D each.
    Xmu = ds[["rcs_mu"]].values
    Xsi = ds[["rcs_sigma"]].values

    scaler_mu = StandardScaler().fit(Xmu)
    scaler_si = StandardScaler().fit(Xsi)
    Xmu = scaler_mu.transform(Xmu)
    Xsi = scaler_si.transform(Xsi)

    # Within-distribution split, stratified by class
    idx_tr, idx_te = train_test_split(
        np.arange(len(ds)), test_size=0.25, stratify=y, random_state=0
    )
    Xmu_tr, Xmu_te = Xmu[idx_tr], Xmu[idx_te]
    Xsi_tr, Xsi_te = Xsi[idx_tr], Xsi[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]

    print(f"\n[setup] train={len(idx_tr)}  test={len(idx_te)}  "
          f"n_classes={n_classes}  d_in=1 (RCS only)")
    print(f"[setup] classes: {list(le.classes_)}")

    # ── Train deterministic ───────────────────────────────────────
    print(f"\n[deterministic] training 1 model ...")
    det = train_one(Xmu_tr, Xsi_tr, y_tr, n_classes, seed=0,
                    n_epochs=args.n_epochs)
    det_probs = predict_proba(det, Xmu_te, Xsi_te)

    # ── Train ensemble ────────────────────────────────────────────
    print(f"\n[ensemble] training {args.n_ensemble} models ...")
    ensemble = []
    for k in range(args.n_ensemble):
        print(f"  member {k+1}/{args.n_ensemble} ...", end="", flush=True)
        m = train_one(Xmu_tr, Xsi_tr, y_tr, n_classes, seed=k + 1,
                      n_epochs=args.n_epochs)
        ensemble.append(m)
        print(" done")
    ens_probs = predict_proba_ensemble(ensemble, Xmu_te, Xsi_te)

    # ── RQ1-pilot: σ-stratified entropy ───────────────────────────
    print("\n" + "═" * 70)
    print("RQ1-pilot: does output entropy rise with input σ?")
    print("═" * 70)
    sigma_test_raw = ds["rcs_sigma"].values[idx_te]  # un-scaled σ for binning
    sigma_stratified_entropy(sigma_test_raw, entropy(det_probs),
                             label="deterministic")
    sigma_stratified_entropy(sigma_test_raw, entropy(ens_probs),
                             label="ensemble")

    # ── RQ2-pilot: wrong-prediction AUROC ─────────────────────────
    print("\n" + "═" * 70)
    print("RQ2-pilot: does entropy flag wrong predictions?")
    print("═" * 70)
    wrong_prediction_auroc(det_probs, y_te, label="deterministic")
    wrong_prediction_auroc(ens_probs, y_te, label="ensemble")

    # ── Quick verdict ─────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("Verdict")
    print("═" * 70)
    ens_rho = spearmanr(sigma_test_raw, entropy(ens_probs))[0]
    ens_auroc = roc_auc_score(
        (np.argmax(ens_probs, axis=1) != y_te).astype(int),
        entropy(ens_probs),
    )
    print(f"  Ensemble Spearman ρ(σ, H)      = {ens_rho:+.3f}")
    print(f"  Ensemble AUROC(H → wrong)      = {ens_auroc:.3f}")
    if ens_rho > 0.10 and ens_auroc > 0.60:
        print("  → GREEN: both signals present. Project assumptions hold.")
    elif ens_rho > 0.05 or ens_auroc > 0.55:
        print("  → YELLOW: weak signal. Worth checking with 6D inputs / Flipout.")
    else:
        print("  → RED: no signal on (RCS μ, σ) alone. Try multi-channel before"
              " worrying — RCS alone may have too narrow a σ range.")


if __name__ == "__main__":
    main()
