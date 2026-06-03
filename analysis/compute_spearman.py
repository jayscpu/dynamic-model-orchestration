#!/usr/bin/env python3
"""Compute per-fold cross-split Spearman correlations for the native-1fps LOO runs.

Reads:  LOO_CV/native_fold_*/predictions_best_seed{45,46,47}.csv ($ECHO_LOO_DIR),
        native_1fps_results.csv
Writes: LOO_CV/spearman_results.tsv, plus a Pearson-vs-Spearman report to stdout
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
LOO = Path(os.environ.get("ECHO_LOO_DIR", HERE / "LOO_CV"))
SEEDS = [45, 46, 47]
TARGETS = [("nano", "pred_nano", "true_nano"),
           ("recovery_ns", "pred_recovery_ns", "true_recovery_ns"),
           ("recovery_sm", "pred_recovery_sm", "true_recovery_sm")]
FOLDS = [
    ("native_fold_Bellevue_116th_NE12th", "116th_NE12th"),
    ("native_fold_Bellevue_150th_Eastgate", "150th_Eastgate"),
    ("native_fold_Bellevue_150th_Newport", "150th_Newport"),
    ("native_fold_Bellevue_150th_SE38th", "150th_SE38th"),
    ("native_fold_Bellevue_Bellevue_NE8th", "NE8th"),
]


def fold_seed_spearman(fold_dir):
    """Return array of shape (n_seeds, 3 targets) of cross Spearman r."""
    out = []
    for seed in SEEDS:
        df = pd.read_csv(LOO / fold_dir / f"predictions_best_seed{seed}.csv")
        df = df[df["split"] == "cross"]
        row = [spearmanr(df[pcol].values, df[tcol].values).statistic
               for _, pcol, tcol in TARGETS]
        out.append(row)
    return np.array(out)


# ── compute per-fold ──
per_fold_mean = {}
fold_rows = []
for fold_dir, short in FOLDS:
    arr = fold_seed_spearman(fold_dir)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=1)
    per_fold_mean[short] = mean
    fold_rows.append((short, mean, std))

# ── 5-fold aggregate ──
fold_means = np.array([m for _, m, _ in fold_rows])
agg_mean = fold_means.mean(axis=0)
agg_std = fold_means.std(axis=0, ddof=0)

# ── print per-fold report ──
print("Spearman (cross split, 3 seeds) — mean +/- std(ddof=1) per fold")
print(f"{'fold':16s} {'nano':>18s} {'recovery_ns':>18s} {'recovery_sm':>18s}")
for short, mean, std in fold_rows:
    cells = "  ".join(f"{mean[i]:+.4f}+/-{std[i]:.4f}" for i in range(3))
    print(f"{short:16s} {cells}")
print(f"{'5-fold mean':16s} " +
      "  ".join(f"{agg_mean[i]:+.4f}+/-{agg_std[i]:.4f}" for i in range(3)) +
      "   (std ddof=0 across folds)")

# ── save TSV ──
tsv = LOO / "spearman_results.tsv"
cols = ["fold",
        "sp_nano_mean", "sp_nano_std",
        "sp_recovery_ns_mean", "sp_recovery_ns_std",
        "sp_recovery_sm_mean", "sp_recovery_sm_std"]
with open(tsv, "w") as fh:
    fh.write("\t".join(cols) + "\n")
    for short, mean, std in fold_rows:
        fh.write("\t".join([short] + [f"{v:.6f}" for v in
                 (mean[0], std[0], mean[1], std[1], mean[2], std[2])]) + "\n")
    fh.write("\t".join(["5fold_mean"] + [f"{v:.6f}" for v in
             (agg_mean[0], agg_std[0], agg_mean[1], agg_std[1],
              agg_mean[2], agg_std[2])]) + "\n")
print(f"\nSaved: {tsv}")

# ── Pearson vs Spearman comparison ──
pear = pd.read_csv(LOO / "native_1fps_results.csv").set_index("fold")
pcol = {"nano": "cr_nano", "recovery_ns": "cr_ns", "recovery_sm": "cr_sm"}
print("\nPearson (P, from native_1fps_results.csv) vs Spearman (S) — mean cross r")
print(f"{'fold':16s} "
      f"{'nano P/S':>17s} {'recov_ns P/S':>17s} {'recov_sm P/S':>17s}")
tnames = ["nano", "recovery_ns", "recovery_sm"]
P_all, S_all = [], []
for short, mean, _ in fold_rows:
    P = [pear.loc[short, pcol[t]] for t in tnames]
    S = list(mean)
    P_all.append(P); S_all.append(S)
    cells = "  ".join(f"{P[i]:+.3f}/{S[i]:+.3f}" for i in range(3))
    print(f"{short:16s} {cells}")
P_mean = np.array(P_all).mean(axis=0)
S_mean = np.array(S_all).mean(axis=0)
cells = "  ".join(f"{P_mean[i]:+.3f}/{S_mean[i]:+.3f}" for i in range(3))
print(f"{'5-fold mean':16s} {cells}")
