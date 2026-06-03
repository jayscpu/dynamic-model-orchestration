#!/usr/bin/env python3
"""Fresh-process check that the NE12th Jetson bundle reproduces on-record predictions.

Reads:  bundle deploy_NE12th/{lstm.pt, scaler.pkl, target_stats.npz,
        feature_order.json, config.json}, augmented.parquet ($ECHO_AUG_PATH),
        LOO_CV predictions ($ECHO_LOO_DIR)
Writes: nothing; prints diffs and exits non-zero if outputs do not match.
"""
import os, sys, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "deploy_NE12th"
AUG = Path(os.environ.get("ECHO_AUG_PATH", HERE.parent / "pipeline" / "preds_2fps" / "augmented.parquet"))
STORED = (Path(os.environ.get("ECHO_LOO_DIR", HERE.parent / "pipeline" / "LOO_CV"))
          / "native_fold_Bellevue_116th_NE12th" / "predictions_best_seed45.csv")
HELD = "Bellevue_116th_NE12th"
WARMUP, STRIDE = 400, 30
TARGETS = ["miss_rate_nano", "recovery_nano_to_small", "recovery_small_to_medium"]
TOL = 1e-4


class MultiOutputLSTM(nn.Module):
    def __init__(self, input_size, n_steps=5, n_targets=3, hidden=128, n_layers=2, dropout=0.4):
        super().__init__()
        self.n_steps, self.n_targets = n_steps, n_targets
        self.encoder = nn.LSTM(input_size, hidden, n_layers, batch_first=True,
                               dropout=dropout if n_layers > 1 else 0.0)
        self.decoder = nn.LSTMCell(n_targets, hidden)
        self.step_head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(),
                                       nn.Dropout(dropout), nn.Linear(64, n_targets))

    def forward(self, x):
        _, (h, c) = self.encoder(x)
        hd, cd = h[-1], c[-1]
        outs, di = [], torch.zeros(x.size(0), self.n_targets, device=x.device)
        for _ in range(self.n_steps):
            hd, cd = self.decoder(di, (hd, cd))
            p = self.step_head(hd); outs.append(p); di = p.detach()
        return torch.stack(outs, dim=1)


def main():
    cfg = json.loads((BUNDLE / "config.json").read_text())
    feat_order = json.loads((BUNDLE / "feature_order.json").read_text())
    with open(BUNDLE / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    stats = np.load(BUNDLE / "target_stats.npz")
    t_mean, t_std = stats["mean"], stats["std"]
    W = cfg["arch"]["window"]; n_steps = cfg["n_steps"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiOutputLSTM(input_size=len(feat_order), n_steps=n_steps)
    model.load_state_dict(torch.load(BUNDLE / "lstm.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    print(f"[fresh] device={device}  loaded bundle: input_size={len(feat_order)} "
          f"n_steps={n_steps} window={W}  scaler mean[0]={scaler.mean_[0]:.4f}  "
          f"t_mean={t_mean}", flush=True)

    df = pd.read_parquet(AUG)
    cross = df[df["sequence"] == HELD].copy()
    total = W + 30
    preds = []
    gc = ["sequence", "video"] if "video" in cross.columns else ["sequence"]
    for _, sdf in cross.groupby(gc):
        sdf = sdf.sort_values("frame_id").reset_index(drop=True)
        sdf = sdf.iloc[WARMUP:].reset_index(drop=True).iloc[::2].reset_index(drop=True)
        if len(sdf) < total:
            continue
        fv = scaler.transform(sdf[feat_order].values).astype(np.float32)
        for t in range(0, len(sdf) - total + 1, STRIDE):
            x = torch.from_numpy(fv[t:t + W]).unsqueeze(0).to(device)
            with torch.no_grad():
                raw = model(x).cpu().numpy()[0]
            preds.append(raw.mean(axis=0) * t_std + t_mean)
    preds = np.array(preds)

    stored = pd.read_csv(STORED)
    sc = stored[stored.split == "cross"].sort_values("frame_idx").reset_index(drop=True)
    n = min(len(preds), len(sc))
    cols = ["pred_nano", "pred_recovery_ns", "pred_recovery_sm"]
    stored_arr = sc[cols].values[:n]
    diff = np.abs(preds[:n] - stored_arr)

    print(f"\n[fresh] rebuilt {len(preds)} windows; stored cross rows {len(sc)}; comparing {n}")
    print("  row |   pred_nano (fresh / stored) | pred_ns (fresh / stored) | pred_sm (fresh / stored)")
    for i in [0, 1, 2, n // 2, n - 1]:
        print(f"  {i:4d} | {preds[i,0]:+.5f} / {stored_arr[i,0]:+.5f}"
              f"  | {preds[i,1]:+.5f} / {stored_arr[i,1]:+.5f}"
              f"  | {preds[i,2]:+.5f} / {stored_arr[i,2]:+.5f}")
    print(f"\n[fresh] max|Δ|={diff.max():.3e}  mean|Δ|={diff.mean():.3e}  (tol={TOL})")

    if len(preds) != len(sc):
        print(f"STOP: window count mismatch ({len(preds)} fresh vs {len(sc)} stored)")
        sys.exit(2)
    if diff.max() > TOL:
        print("STOP: outputs DO NOT match stored predictions — scaler/model/denorm chain inconsistent.")
        sys.exit(1)
    print("\n[fresh] PASS — bundle reproduces on-record NE12th predictions end-to-end.")


if __name__ == "__main__":
    main()
