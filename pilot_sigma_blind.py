"""
pilot_sigma_blind.py — Followup to pilot_experiment.py.

Two diagnostic tests for whether σ is actually doing work in the two-input MLP:

  Test 1 — σ-BLIND BASELINE
    Train a deterministic MLP that sees ONLY μ_RCS (the σ branch is gone).
    If this model matches the two-input model's AUROC on wrong-prediction
    detection, σ is redundant: μ alone explains entropy behavior. If
    σ-blind AUROC drops meaningfully, σ is contributing.

  Test 2 — WITHIN-CLASS ENTROPY-σ CORRELATION
    For the two-input ensemble, compute per-class Spearman ρ between σ and
    entropy. If within-class ρ is near zero across classes, σ acts only as
    a class proxy in the network. If within-class ρ is positive, σ carries
    real uncertainty information on top of class identity.

Uses the cached parquet from pilot_experiment.py — no re-parsing needed.
Total runtime: ~30 s on CPU.

Usage:
  python pilot_sigma_blind.py --cache pilot_cache.parquet
"""
from __future__ import annotations

import argparse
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
# Models
# ─────────────────────────────────────────────────────────────────────
class TwoInputMLP(nn.Module):
    """Same architecture as pilot_experiment.py."""

    def __init__(self, d_in: int, n_classes: int, h: int = 16):
        super().__init__()
        self.branch_mu = nn.Linear(d_in, h)
        self.branch_sigma = nn.Linear(d_in, h)
        self.fc1 = nn.Linear(2 * h, 2 * h)
        self.fc2 = nn.Linear(2 * h, n_classes)

    def forward(self, mu, sigma):
        a = F.relu(self.branch_mu(mu))
        b = F.relu(self.branch_sigma(sigma))
        x = torch.cat([a, b], dim=-1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class SigmaBlindMLP(nn.Module):
    """Single-input MLP. Same total parameter count as TwoInputMLP for fair
    comparison: branch removed → first layer goes 1→2h directly."""

    def __init__(self, d_in: int, n_classes: int, h: int = 16):
        super().__init__()
        self.fc0 = nn.Linear(d_in, 2 * h)
        self.fc1 = nn.Linear(2 * h, 2 * h)
        self.fc2 = nn.Linear(2 * h, n_classes)

    def forward(self, mu):
        x = F.relu(self.fc0(mu))
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def train_two_input(X_mu, X_sigma, y, n_classes, seed, n_epochs=300, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TwoInputMLP(d_in=X_mu.shape[1], n_classes=n_classes, h=16)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xm = torch.tensor(X_mu, dtype=torch.float32)
    Xs = torch.tensor(X_sigma, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    for _ in range(n_epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(Xm, Xs), yt)
        loss.backward()
        opt.step()
    return model


def train_sigma_blind(X_mu, y, n_classes, seed, n_epochs=300, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SigmaBlindMLP(d_in=X_mu.shape[1], n_classes=n_classes, h=16)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xm = torch.tensor(X_mu, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    for _ in range(n_epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(Xm), yt)
        loss.backward()
        opt.step()
    return model


def predict_proba_two_input(model, X_mu, X_sigma):
    model.eval()
    with torch.no_grad():
        Xm = torch.tensor(X_mu, dtype=torch.float32)
        Xs = torch.tensor(X_sigma, dtype=torch.float32)
        return F.softmax(model(Xm, Xs), dim=-1).numpy()


def predict_proba_sigma_blind(model, X_mu):
    model.eval()
    with torch.no_grad():
        Xm = torch.tensor(X_mu, dtype=torch.float32)
        return F.softmax(model(Xm), dim=-1).numpy()


def entropy(probs):
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1) / np.log(probs.shape[1])


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("pilot_cache.parquet"))
    ap.add_argument("--n-ensemble", type=int, default=5)
    ap.add_argument("--n-epochs", type=int, default=300)
    args = ap.parse_args()

    if not args.cache.exists():
        raise SystemExit(
            f"Cache not found: {args.cache}\n"
            "Run pilot_experiment.py first to generate it."
        )

    ds = pd.read_parquet(args.cache)
    print(f"[data] loaded {len(ds):,} cached tracks")

    le = LabelEncoder()
    y = le.fit_transform(ds["bird_group"].values)
    n_classes = len(le.classes_)
    classes = list(le.classes_)

    Xmu_raw = ds[["rcs_mu"]].values
    Xsi_raw = ds[["rcs_sigma"]].values
    Xmu = StandardScaler().fit_transform(Xmu_raw)
    Xsi = StandardScaler().fit_transform(Xsi_raw)

    # Same split as pilot_experiment.py (seed=0)
    idx_tr, idx_te = train_test_split(
        np.arange(len(ds)), test_size=0.25, stratify=y, random_state=0
    )

    Xmu_tr, Xmu_te = Xmu[idx_tr], Xmu[idx_te]
    Xsi_tr, Xsi_te = Xsi[idx_tr], Xsi[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]
    sigma_te_raw = ds["rcs_sigma"].values[idx_te]
    pred_class_names_te = ds["bird_group"].values[idx_te]

    # ═══════════════════════════════════════════════════════════════
    # TEST 1: σ-BLIND BASELINE
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "═" * 70)
    print("TEST 1: σ-blind deterministic baseline")
    print("(uses only μ_RCS; if AUROC matches two-input model, σ is redundant)")
    print("═" * 70)

    print(f"\n[σ-blind det] training 1 model ...")
    blind = train_sigma_blind(Xmu_tr, y_tr, n_classes, seed=0,
                              n_epochs=args.n_epochs)
    blind_probs = predict_proba_sigma_blind(blind, Xmu_te)
    blind_pred = np.argmax(blind_probs, axis=1)
    blind_wrong = (blind_pred != y_te).astype(int)
    blind_acc = accuracy_score(y_te, blind_pred)
    blind_ent = entropy(blind_probs)

    if blind_wrong.sum() > 0 and blind_wrong.sum() < len(blind_wrong):
        blind_auroc = roc_auc_score(blind_wrong, blind_ent)
    else:
        blind_auroc = float("nan")

    blind_rho, blind_p = spearmanr(sigma_te_raw, blind_ent)

    print(f"\n[σ-blind det]  accuracy = {blind_acc:.3f}")
    print(f"[σ-blind det]  AUROC(H → wrong)   = {blind_auroc:.3f}")
    print(f"[σ-blind det]  ρ(σ, H)           = {blind_rho:+.3f}  (p={blind_p:.4f})")
    print(f"               [note: ρ may still be positive even σ-blind,")
    print(f"                because μ and σ are themselves correlated in the data]")

    # ═══════════════════════════════════════════════════════════════
    # TEST 2: Two-input ensemble — WITHIN-CLASS ρ(σ, H)
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "═" * 70)
    print("TEST 2: Within-class entropy-σ correlation")
    print("(if ρ ≈ 0 within each class, σ acts only as a class proxy)")
    print("═" * 70)

    print(f"\n[two-input ens] training {args.n_ensemble} models ...")
    ensemble = []
    for k in range(args.n_ensemble):
        print(f"  member {k+1}/{args.n_ensemble} ...", end="", flush=True)
        m = train_two_input(Xmu_tr, Xsi_tr, y_tr, n_classes, seed=k + 1,
                            n_epochs=args.n_epochs)
        ensemble.append(m)
        print(" done")

    ens_probs = np.mean(
        [predict_proba_two_input(m, Xmu_te, Xsi_te) for m in ensemble], axis=0
    )
    ens_pred = np.argmax(ens_probs, axis=1)
    ens_ent = entropy(ens_probs)
    ens_wrong = (ens_pred != y_te).astype(int)
    ens_auroc = (
        roc_auc_score(ens_wrong, ens_ent)
        if 0 < ens_wrong.sum() < len(ens_wrong)
        else float("nan")
    )
    ens_acc = accuracy_score(y_te, ens_pred)

    print(f"\n[two-input ens]  accuracy = {ens_acc:.3f}")
    print(f"[two-input ens]  AUROC(H → wrong) = {ens_auroc:.3f}")

    # Per-class ρ using PREDICTED class (so the analysis is symmetric to
    # how Section 2.6 of the notebook computed it on TabPFN outputs)
    print(f"\n  Within-predicted-class Spearman ρ(σ, H):")
    print(f"  {'Predicted class':<18}  {'n':>5}  {'ρ(σ, H)':>10}  {'p-value':>10}")
    print(f"  {'-'*18}  {'-'*5}  {'-'*10}  {'-'*10}")
    for cls_idx, cls_name in enumerate(classes):
        mask = ens_pred == cls_idx
        n = int(mask.sum())
        if n < 10:
            print(f"  {cls_name:<18}  {n:>5}  {'(n<10)':>10}  {'-':>10}")
            continue
        s = sigma_te_raw[mask]
        e = ens_ent[mask]
        if np.std(s) < 1e-9 or np.std(e) < 1e-9:
            print(f"  {cls_name:<18}  {n:>5}  {'(degen.)':>10}  {'-':>10}")
            continue
        rho, p = spearmanr(s, e)
        star = "*" if p < 0.05 else " "
        print(f"  {cls_name:<18}  {n:>5}  {rho:>+9.3f}{star}  {p:>10.4f}")
    print(f"\n  * = significant at p < 0.05")

    # ═══════════════════════════════════════════════════════════════
    # COMPARISON
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "═" * 70)
    print("Comparison summary")
    print("═" * 70)
    delta_auroc = ens_auroc - blind_auroc
    print(f"  σ-blind det  AUROC(H → wrong) = {blind_auroc:.3f}")
    print(f"  two-input ens AUROC(H → wrong) = {ens_auroc:.3f}")
    print(f"  Δ AUROC (two-input − σ-blind) = {delta_auroc:+.3f}")
    print()
    if delta_auroc > 0.05:
        verdict = ("GREEN: σ contributes meaningfully. Adding σ improves "
                   "the model's ability to flag its own errors.")
    elif delta_auroc > 0.02:
        verdict = ("YELLOW: σ adds a small amount. Worth keeping but the "
                   "effect may be limited to certain classes.")
    elif abs(delta_auroc) <= 0.02:
        verdict = ("RED: σ is essentially redundant with μ. The deterministic "
                   "MLP gets the same self-knowledge from μ alone. The pilot's "
                   "AUROC = 0.71 is driven by μ_RCS, not by the (μ, σ) "
                   "two-input structure.")
    else:
        verdict = ("UNEXPECTED: σ-blind beats two-input. This shouldn't "
                   "happen and probably indicates training instability.")
    print(f"  → {verdict}")


if __name__ == "__main__":
    main()
