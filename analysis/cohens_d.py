#!/usr/bin/env python3
"""Compute per-feature Cohen's d (within-eval vs train) on the 1fps-decimated stream.

Reads:  pod_features_merged_95.csv ($ECHO_FEATURES_CSV), deployed_29_features.txt
Writes: per-feature d table and |d|>0.5 summary to stdout
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = Path(os.environ.get("ECHO_FEATURES_CSV", HERE / "pod_features_merged_95.csv"))
WARMUP = 400
TRAIN_FRAC, ES_FRAC = 0.50, 0.60
ALL = ["Bellevue_116th_NE12th", "Bellevue_150th_Eastgate",
       "Bellevue_150th_Newport", "Bellevue_150th_SE38th",
       "Bellevue_Bellevue_NE8th"]
FEATS = [l.strip() for l in open(
    HERE.parent / "pipeline" / "deployed_29_features.txt")
    if l.strip() and not l.startswith("#")]


def decimate(slice_df):
    """Per (seq,video): sort frame_id, drop warmup, keep every 2nd row (1fps)."""
    out = []
    for _, g in slice_df.groupby(["sequence", "video"]):
        g = g.sort_values("frame_id").iloc[WARMUP:].iloc[::2]
        if len(g):
            out.append(g[FEATS])
    return out


DF = pd.read_csv(CSV, usecols=["sequence", "video", "frame_id"] + FEATS)

train_parts, within_parts = [], []
for name in ALL:
    sub = DF[DF["sequence"] == name].sort_values("frame_id")
    n = len(sub)
    t_end, e_end = int(n * TRAIN_FRAC), int(n * ES_FRAC)
    train_parts += decimate(sub.iloc[:t_end])
    within_parts += decimate(sub.iloc[e_end:])

A = pd.concat(train_parts, ignore_index=True)
B = pd.concat(within_parts, ignore_index=True)
nA, nB = len(A), len(B)
print(f"pooled rows: train(A)={nA:,}  within-eval(B)={nB:,}  (1fps-decimated)")

rows = []
for f in FEATS:
    a, b = A[f].values.astype(float), B[f].values.astype(float)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    psd = np.sqrt(((nA - 1) * va + (nB - 1) * vb) / (nA + nB - 2))
    d = (mb - ma) / psd if psd > 0 else 0.0
    rows.append((f, d))

rows.sort(key=lambda r: -abs(r[1]))
print(f"\n{'feature':32s} {'cohen_d':>9s}  |d|>0.5")
for f, d in rows:
    print(f"{f:32s} {d:+9.4f}  {'*' if abs(d) > 0.5 else ''}")

big = [d for _, d in rows if abs(d) > 0.5]
print("\n" + "=" * 50)
print(f"features with |d| > 0.5 : {len(big)} / 29")
print(f"  of those, positive (within>train) : {sum(1 for d in big if d > 0)}")
print(f"  of those, negative (within<train) : {sum(1 for d in big if d < 0)}")
