#!/usr/bin/env python3
"""Run the clip_both recovery-clipping ablation: select features, train the LSTM, then evaluate the controller.

Reads:  pod_features_merged_95.csv ($ECHO_FEATURES_CSV), box_results/*.pkl ($ECHO_BOX_DIR)
Writes: augmented.parquet, perm_importance_3seed.tsv, subset_sweep.tsv,
        predictions_best_seed{45,46,47}.csv, sweep_train_test_{within,cross}.csv
"""
import argparse
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── Config ──
CFG = {
    "targets": ["miss_rate_nano", "recovery_nano_to_small", "recovery_small_to_medium"],
    "window": 30, "horizon": 30, "sub_window": 6,
    "train_stride": 15, "eval_stride": 30, "warmup_frames": 400,
    "train_intersections": [
        "Bellevue_150th_Eastgate", "Bellevue_150th_Newport",
        "Bellevue_Bellevue_NE8th", "Bellevue_116th_NE12th",
    ],
    "test_intersection": "Bellevue_150th_SE38th",
    "train_fraction": 0.50, "earlystop_fraction": 0.60,
    "hidden_size": 128, "n_layers": 2, "dropout": 0.4,
    "lr": 1e-3, "weight_decay": 1e-5,
    "batch_size": 256, "max_epochs": 300, "patience": 40, "grad_clip": 1.0,
}
N_TARGETS = 3
N_SHUFFLES = 5
PERM_SEEDS = [42, 43, 44]
REPORT_SEEDS = [45, 46, 47]

SPATIAL_95 = [
    "fft_high_freq_energy_ratio", "fft_critical_band_ratio",
    "laplacian_variance", "laplacian_mean_abs",
    "edge_density_fine", "edge_density_coarse", "edge_fine_coarse_ratio",
    "fast_keypoints_full", "fast_keypoints_half", "keypoint_loss_ratio",
    "spatial_frequency", "gradient_magnitude_mean", "gradient_magnitude_std",
    "dct_high_freq_ratio", "gabor_nyquist_energy",
    "downsample_ssim", "downsample_info_loss",
    "foreground_pixel_ratio", "shadow_pixel_ratio",
    "foreground_blob_count", "foreground_blob_area_mean",
    "foreground_blob_area_std", "foreground_blob_pa_ratio",
    "foreground_edge_density",
    "temporal_diff_mean", "temporal_diff_std", "motion_pixel_ratio",
    "image_entropy",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_entropy",
    "colorfulness", "mean_brightness", "brightness_std",
    "dark_channel_mean",
    "small_edge_components", "total_edge_components",
    "overall_edge_density", "rms_contrast",
    "saturation_mean", "saturation_std",
    "mscn_mean", "mscn_std", "mscn_kurtosis", "mscn_skewness",
    "mscn_h_pair_mean", "mscn_h_pair_std", "mscn_v_pair_mean", "mscn_v_pair_std",
    "top_laplacian_var", "top_gradient_std", "top_edge_density", "top_high_freq_energy",
    "mid_laplacian_var", "mid_gradient_std", "mid_edge_density", "mid_high_freq_energy",
    "bot_laplacian_var", "bot_gradient_std", "bot_edge_density", "bot_high_freq_energy",
    "ratio_top_bot_edge_density", "ratio_top_bot_gradient_std", "ratio_top_bot_laplacian_var",
    "blob_small_fraction", "blob_large_fraction", "blob_size_cv",
    "blob_compactness_mean", "blob_compactness_std",
    "blob_aspect_ratio_mean", "blob_aspect_ratio_std",
    "blob_nn_dist_mean", "blob_nn_dist_std", "blob_overlap_count",
    "fg_spatial_entropy", "fg_center_of_mass_y", "fg_center_of_mass_x",
    "fg_quadrant_imbalance", "fg_perimeter_ratio",
    "motion_spatial_entropy", "motion_concentration", "motion_vertical_bias",
    "temporal_diff_skewness", "temporal_diff_kurtosis",
    "contour_count", "contour_small_fraction", "contour_large_fraction",
    "contour_closed_ratio", "contour_hierarchy_depth",
    "spectral_centroid", "spectral_rolloff_85",
    "band_energy_fine_over_coarse", "subband_entropy", "feature_congestion",
]
assert len(SPATIAL_95) == 95


# ── Data loading ──

def build_augmented_df(csv_path, box_dir, T=3000.0):
    df = pd.read_csv(csv_path)
    df = df.sort_values(["sequence", "video", "frame_id"]).reset_index(drop=True)
    df["_pos"] = df.groupby(["sequence", "video"]).cumcount()

    rows = []
    for pf in sorted(Path(box_dir).glob("*.pkl")):
        d = pickle.load(open(pf, "rb"))
        for fr in d["frames"]:
            areas = fr["ref_areas"]
            if T is None or T == float("inf"):
                mask = np.ones(len(areas), dtype=bool)
            else:
                mask = areas <= T
            n = int(mask.sum())
            rows.append({
                "sequence":      d["intersection"],
                "video":         d["video"],
                "frame_pos":     fr["frame_idx"],
                "x_count_new":   n,
                "fn_nano_new":   int((mask & ~fr["hit_nano_ca"]).sum())   if n else 0,
                "fn_small_new":  int((mask & ~fr["hit_small_ca"]).sum())  if n else 0,
                "fn_medium_new": int((mask & ~fr["hit_medium_ca"]).sum()) if n else 0,
            })
    bx = pd.DataFrame(rows)
    bx = bx.sort_values(["sequence", "video", "frame_pos"]).reset_index(drop=True)
    bx["_pos"] = bx.groupby(["sequence", "video"]).cumcount()

    df = df.drop(columns=[c for c in ["fn_nano", "fn_small", "fn_medium", "x_count"]
                          if c in df.columns])
    m = df.merge(
        bx[["sequence", "video", "_pos",
            "x_count_new", "fn_nano_new", "fn_small_new", "fn_medium_new"]],
        on=["sequence", "video", "_pos"], how="inner",
    )
    m = m.rename(columns={"x_count_new": "x_count", "fn_nano_new": "fn_nano",
                          "fn_small_new": "fn_small", "fn_medium_new": "fn_medium"})
    m = m.drop(columns=["_pos"])

    m["miss_rate_nano"]   = m["fn_nano"]   / m["x_count"].clip(lower=1)
    m["miss_rate_small"]  = m["fn_small"]  / m["x_count"].clip(lower=1)
    m["miss_rate_medium"] = m["fn_medium"] / m["x_count"].clip(lower=1)
    m["recovery_nano_to_small"]   = (
        m["miss_rate_nano"]  - m["miss_rate_small"]).clip(lower=0)
    m["recovery_small_to_medium"] = (
        m["miss_rate_small"] - m["miss_rate_medium"]).clip(lower=0)
    return m


# ── Training primitives ──

def set_seed(s):
    random.seed(s); np.random.seed(s)
    import torch
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def split_intersection(df, name):
    sub = df[df["sequence"] == name].sort_values("frame_id")
    n = len(sub)
    t_end = int(n * CFG["train_fraction"])
    e_end = int(n * CFG["earlystop_fraction"])
    return sub.iloc[:t_end], sub.iloc[t_end:e_end], sub.iloc[e_end:]


def fit_scaler(train_df, feat_cols):
    from sklearn.preprocessing import StandardScaler
    group_cols = ["sequence", "video"] if "video" in train_df.columns else ["sequence"]
    kept = []
    for _, sdf in train_df.groupby(group_cols):
        sdf = sdf.sort_values("frame_id")
        kept.append(sdf.iloc[CFG["warmup_frames"]:])
    sc = StandardScaler()
    sc.fit(pd.concat(kept, ignore_index=True)[feat_cols].values)
    return sc


def build_windows(df, feat_cols, tgt_cols, stride, scaler):
    W, H, SW = CFG["window"], CFG["horizon"], CFG["sub_window"]
    n_steps = H // SW
    total = W + H
    X_list, y_list, seq_labels = [], [], []
    group_cols = ["sequence", "video"] if "video" in df.columns else ["sequence"]
    warmup = CFG["warmup_frames"]
    for _, sdf in df.groupby(group_cols):
        sdf = sdf.sort_values("frame_id").reset_index(drop=True)
        if warmup > 0:
            sdf = sdf.iloc[warmup:].reset_index(drop=True)
        if len(sdf) < total:
            continue
        seq_name = sdf["sequence"].iloc[0]
        fv = scaler.transform(sdf[feat_cols].values)
        tv = sdf[tgt_cols].values
        for t in range(0, len(sdf) - total + 1, stride):
            X_list.append(fv[t:t + W])
            tg = np.zeros((n_steps, len(tgt_cols)), dtype=np.float32)
            for step in range(n_steps):
                s = t + W + step * SW
                tg[step] = tv[s:s + SW].mean(axis=0)
            y_list.append(tg)
            seq_labels.append(seq_name)
    if not X_list:
        return (np.zeros((0, W, len(feat_cols)), dtype=np.float32),
                np.zeros((0, n_steps, len(tgt_cols)), dtype=np.float32), [])
    return (np.array(X_list, dtype=np.float32),
            np.array(y_list, dtype=np.float32), seq_labels)


def prepare(df, feat_cols):
    tgt_cols = CFG["targets"]
    train_dfs, es_dfs, within_dfs = [], [], []
    for name in CFG["train_intersections"]:
        tr, es, wv = split_intersection(df, name)
        train_dfs.append(tr); es_dfs.append(es); within_dfs.append(wv)
    train_df = pd.concat(train_dfs, ignore_index=True)
    es_df = pd.concat(es_dfs, ignore_index=True)
    within_df = pd.concat(within_dfs, ignore_index=True)
    cross_df = df[df["sequence"] == CFG["test_intersection"]].copy()

    scaler = fit_scaler(train_df, feat_cols)
    X_train, y_train_raw, _ = build_windows(train_df, feat_cols, tgt_cols,
                                             CFG["train_stride"], scaler)
    X_es, y_es_raw, _ = build_windows(es_df, feat_cols, tgt_cols,
                                       CFG["eval_stride"], scaler)
    X_w, y_w_raw, seq_w = build_windows(within_df, feat_cols, tgt_cols,
                                         CFG["eval_stride"], scaler)
    X_c, y_c_raw, seq_c = build_windows(cross_df, feat_cols, tgt_cols,
                                         CFG["eval_stride"], scaler)
    y_flat = y_train_raw.reshape(-1, N_TARGETS)
    t_mean = y_flat.mean(axis=0)
    t_std = y_flat.std(axis=0); t_std[t_std < 1e-8] = 1.0
    return dict(
        X_train=X_train, y_train_norm=(y_train_raw - t_mean) / t_std,
        X_es=X_es, y_es_norm=(y_es_raw - t_mean) / t_std,
        X_w=X_w, y_w_mean=y_w_raw.mean(axis=1), seq_w=seq_w,
        X_c=X_c, y_c_mean=y_c_raw.mean(axis=1), seq_c=seq_c,
        t_mean=t_mean, t_std=t_std,
        n_train=len(y_train_raw), n_es=len(y_es_raw),
    )


def _model_cls():
    import torch.nn as nn

    class MultiOutputLSTM(nn.Module):
        def __init__(self, input_size, n_steps, n_targets, hidden, n_layers, dropout):
            super().__init__()
            self.n_steps, self.n_targets = n_steps, n_targets
            self.encoder = nn.LSTM(input_size=input_size, hidden_size=hidden,
                                   num_layers=n_layers, batch_first=True,
                                   dropout=dropout if n_layers > 1 else 0.0)
            self.decoder = nn.LSTMCell(input_size=n_targets, hidden_size=hidden)
            self.step_head = nn.Sequential(
                nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(64, n_targets))

        def forward(self, x):
            import torch
            _, (h_n, c_n) = self.encoder(x)
            h_dec, c_dec = h_n[-1], c_n[-1]
            preds = []
            dec_input = torch.zeros(x.size(0), self.n_targets, device=x.device)
            for _ in range(self.n_steps):
                h_dec, c_dec = self.decoder(dec_input, (h_dec, c_dec))
                step_pred = self.step_head(h_dec)
                preds.append(step_pred)
                dec_input = step_pred.detach()
            return torch.stack(preds, dim=1)

    return MultiOutputLSTM


def train_model(X_train, y_train, X_val, y_val, n_feat, n_steps, device):
    import torch
    import torch.nn as nn
    from torch.optim import Adam
    from torch.utils.data import DataLoader, TensorDataset

    Model = _model_cls()
    model = Model(n_feat, n_steps, N_TARGETS,
                  CFG["hidden_size"], CFG["n_layers"], CFG["dropout"]).to(device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=CFG["batch_size"], shuffle=True)
    vx = torch.from_numpy(X_val).to(device)
    vy = torch.from_numpy(y_val).to(device)
    opt = Adam(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    mse = nn.MSELoss()
    best, best_state, best_ep, pat = float("inf"), None, 0, 0
    for epoch in range(CFG["max_epochs"]):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = mse(model(xb), yb)
            if torch.isnan(loss):
                continue
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = mse(model(vx), vy).item()
        sched.step(vloss)
        if vloss < best:
            best = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_ep = epoch
            pat = 0
        else:
            pat += 1
        if pat >= CFG["patience"]:
            break
    if best_state:
        model.load_state_dict(best_state)
    model.to(device).eval()
    return model, best_ep


def predict_(model, X, device):
    import torch
    with torch.no_grad():
        out = []
        for s in range(0, len(X), 512):
            xb = torch.from_numpy(X[s:s + 512]).to(device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out, axis=0).mean(axis=1)


def corr3(pred, true, tgt_cols):
    return {name: float(np.corrcoef(pred[:, i], true[:, i])[0, 1])
            for i, name in enumerate(tgt_cols)}


def metrics_with_mse(pred, true, tgt_cols):
    m = {}
    for i, name in enumerate(tgt_cols):
        m[f"r_{name}"] = float(np.corrcoef(pred[:, i], true[:, i])[0, 1])
        m[f"mse_{name}"] = float(np.mean((pred[:, i] - true[:, i]) ** 2))
    return m


# ── Step 1: 3-seed permutation importance ──

def perm_importance_3seed(aug_path, device_str, out_dir):
    import torch
    torch.cuda.set_device(int(device_str.split(":")[-1]))
    device = torch.device(device_str)
    feat_cols = SPATIAL_95
    tgt_cols = CFG["targets"]
    n_steps = CFG["horizon"] // CFG["sub_window"]
    n_feat = len(feat_cols)

    data = prepare(pd.read_parquet(aug_path), feat_cols)
    print(f"  Windows: train={data['n_train']} es={data['n_es']} "
          f"within={len(data['X_w'])} cross={len(data['X_c'])}", flush=True)

    N, W, _ = data["X_w"].shape
    flat = N * W

    accum = {fname: {"ns_drops": [], "sm_drops": []} for fname in feat_cols}

    for seed in PERM_SEEDS:
        print(f"\n  ── Importance seed {seed} ──", flush=True)
        set_seed(seed)
        model, best_ep = train_model(
            data["X_train"], data["y_train_norm"],
            data["X_es"], data["y_es_norm"],
            n_feat, n_steps, device)
        print(f"    Trained: best_ep={best_ep}", flush=True)

        base_w = predict_(model, data["X_w"], device) * data["t_std"] + data["t_mean"]
        base_c = corr3(base_w, data["y_w_mean"], tgt_cols)
        print(f"    Baseline within: r_nano={base_c[tgt_cols[0]]:.4f} "
              f"r_ns={base_c[tgt_cols[1]]:.4f} r_sm={base_c[tgt_cols[2]]:.4f}",
              flush=True)

        rng = np.random.default_rng(seed)
        t0 = time.time()
        for fi, fname in enumerate(feat_cols):
            ns_drops, sm_drops = [], []
            for s in range(N_SHUFFLES):
                Xp = data["X_w"].copy()
                col = Xp[:, :, fi].reshape(flat)
                perm = rng.permutation(flat)
                Xp[:, :, fi] = col[perm].reshape(N, W)
                pp = predict_(model, Xp, device) * data["t_std"] + data["t_mean"]
                pc = corr3(pp, data["y_w_mean"], tgt_cols)
                ns_drops.append(base_c[tgt_cols[1]] - pc[tgt_cols[1]])
                sm_drops.append(base_c[tgt_cols[2]] - pc[tgt_cols[2]])
            accum[fname]["ns_drops"].append(float(np.mean(ns_drops)))
            accum[fname]["sm_drops"].append(float(np.mean(sm_drops)))
            if (fi + 1) % 20 == 0:
                print(f"      {fi+1:3d}/{n_feat} [{time.time()-t0:.0f}s]", flush=True)

        del model
        torch.cuda.empty_cache()

    rows = []
    for fname in feat_cols:
        ns_m = float(np.mean(accum[fname]["ns_drops"]))
        sm_m = float(np.mean(accum[fname]["sm_drops"]))
        ns_std = float(np.std(accum[fname]["ns_drops"]))
        sm_std = float(np.std(accum[fname]["sm_drops"]))
        rows.append({
            "feature": fname,
            "ns_drop_mean": ns_m, "ns_drop_std":  ns_std,
            "sm_drop_mean": sm_m, "sm_drop_std":  sm_std,
            "combined_score": ns_m + sm_m,
        })
    ranked = sorted(rows, key=lambda r: -r["combined_score"])
    for rk, r in enumerate(ranked):
        r["rank"] = rk + 1

    perm_df = pd.DataFrame([{
        "feature":        r["feature"],
        "ns_drop_mean":   round(r["ns_drop_mean"], 6),
        "ns_drop_std":    round(r["ns_drop_std"], 6),
        "sm_drop_mean":   round(r["sm_drop_mean"], 6),
        "sm_drop_std":    round(r["sm_drop_std"], 6),
        "combined_score": round(r["combined_score"], 6),
        "rank":           r["rank"],
    } for r in ranked])
    perm_path = Path(out_dir) / "perm_importance_3seed.tsv"
    perm_df.to_csv(perm_path, sep="\t", index=False)
    print(f"\n  Saved {perm_path}", flush=True)

    print(f"\n  Top 20 (averaged across {len(PERM_SEEDS)} seeds):", flush=True)
    for r in ranked[:20]:
        print(f"    {r['rank']:3d}. {r['feature']:32s} "
              f"ns={r['ns_drop_mean']:+.4f}±{r['ns_drop_std']:.4f} "
              f"sm={r['sm_drop_mean']:+.4f}±{r['sm_drop_std']:.4f} "
              f"combined={r['combined_score']:+.4f}", flush=True)

    return [r["feature"] for r in ranked]


# ── Step 2: subset sweep ──

def sweep_worker(args):
    import torch
    k, gpu_id, aug_path, ranked_feats = args
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    feat_cols = ranked_feats[:k]
    data = prepare(pd.read_parquet(aug_path), feat_cols)
    n_steps = CFG["horizon"] // CFG["sub_window"]

    per_seed_w, per_seed_c, best_epochs = [], [], []
    for seed in PERM_SEEDS:
        set_seed(seed)
        model, best_ep = train_model(
            data["X_train"], data["y_train_norm"],
            data["X_es"], data["y_es_norm"],
            k, n_steps, device)
        pw = predict_(model, data["X_w"], device) * data["t_std"] + data["t_mean"]
        pc = predict_(model, data["X_c"], device) * data["t_std"] + data["t_mean"]
        per_seed_w.append(metrics_with_mse(pw, data["y_w_mean"], CFG["targets"]))
        per_seed_c.append(metrics_with_mse(pc, data["y_c_mean"], CFG["targets"]))
        best_epochs.append(best_ep)
        del model
        torch.cuda.empty_cache()

    row = {"k": k, "best_epoch": int(round(float(np.mean(best_epochs))))}
    for name in CFG["targets"]:
        w_r  = np.mean([m[f"r_{name}"]   for m in per_seed_w])
        w_ms = np.mean([m[f"mse_{name}"] for m in per_seed_w])
        c_r  = np.mean([m[f"r_{name}"]   for m in per_seed_c])
        c_ms = np.mean([m[f"mse_{name}"] for m in per_seed_c])
        row[f"within_r_{name}"]   = round(float(w_r),  6)
        row[f"within_mse_{name}"] = round(float(w_ms), 6)
        row[f"cross_r_{name}"]    = round(float(c_r),  6)
        row[f"cross_mse_{name}"]  = round(float(c_ms), 6)
    return row


# ── Step 3: validation on report seeds ──

def seed_worker(args):
    import torch
    seed, gpu_id, aug_path, best_feats, out_dir = args
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    data = prepare(pd.read_parquet(aug_path), best_feats)
    n_steps = CFG["horizon"] // CFG["sub_window"]
    set_seed(seed)
    t0 = time.time()
    model, best_ep = train_model(
        data["X_train"], data["y_train_norm"],
        data["X_es"], data["y_es_norm"],
        len(best_feats), n_steps, device)
    pw = predict_(model, data["X_w"], device) * data["t_std"] + data["t_mean"]
    pc = predict_(model, data["X_c"], device) * data["t_std"] + data["t_mean"]
    elapsed = time.time() - t0
    wm = metrics_with_mse(pw, data["y_w_mean"], CFG["targets"])
    cm = metrics_with_mse(pc, data["y_c_mean"], CFG["targets"])
    out_dir = Path(out_dir)
    rows = []
    for i in range(len(data["y_w_mean"])):
        rows.append({
            "frame_idx": i, "split": "within",
            "pred_nano": float(pw[i, 0]), "pred_recovery_ns": float(pw[i, 1]),
            "pred_recovery_sm": float(pw[i, 2]),
            "true_nano": float(data["y_w_mean"][i, 0]),
            "true_recovery_ns": float(data["y_w_mean"][i, 1]),
            "true_recovery_sm": float(data["y_w_mean"][i, 2]),
            "intersection": data["seq_w"][i],
        })
    for i in range(len(data["y_c_mean"])):
        rows.append({
            "frame_idx": i, "split": "cross",
            "pred_nano": float(pc[i, 0]), "pred_recovery_ns": float(pc[i, 1]),
            "pred_recovery_sm": float(pc[i, 2]),
            "true_nano": float(data["y_c_mean"][i, 0]),
            "true_recovery_ns": float(data["y_c_mean"][i, 1]),
            "true_recovery_sm": float(data["y_c_mean"][i, 2]),
            "intersection": (data["seq_c"][i] if i < len(data["seq_c"])
                             else CFG["test_intersection"]),
        })
    pd.DataFrame(rows).to_csv(out_dir / f"predictions_best_seed{seed}.csv", index=False)
    result = {"seed": seed, "best_epoch": best_ep, "elapsed_s": round(elapsed, 1)}
    for name in CFG["targets"]:
        result[f"within_r_{name}"]   = round(wm[f"r_{name}"], 6)
        result[f"within_mse_{name}"] = round(wm[f"mse_{name}"], 6)
        result[f"cross_r_{name}"]    = round(cm[f"r_{name}"], 6)
        result[f"cross_mse_{name}"]  = round(cm[f"mse_{name}"], 6)
    del model
    torch.cuda.empty_cache()
    return result


# ── Controller evaluation ──

PER_INFERENCE_MJ = {0: 85.36, 1: 128.65, 2: 248.46}
FRAMES_PER_DECISION = 15
ENERGY_MJ = {k: v * FRAMES_PER_DECISION for k, v in PER_INFERENCE_MJ.items()}

CATASTROPHIC_T = 0.50
GRID = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
QUALITY_WEIGHT = 0.5
TRAIN_FRAC_CTRL = 0.60


def _load_predictions(pred_dir):
    files = sorted(Path(pred_dir).glob("predictions_best_seed*.csv"))
    assert files, f"No predictions_best_seed*.csv in {pred_dir}"
    dfs = [pd.read_csv(p) for p in files]
    for col in ["true_nano", "true_recovery_ns", "true_recovery_sm"]:
        ref = dfs[0][col].values
        for i in range(1, len(dfs)):
            assert np.allclose(ref, dfs[i][col].values, atol=1e-8)
    base = dfs[0][["frame_idx", "split", "intersection",
                   "true_nano", "true_recovery_ns", "true_recovery_sm"]].copy()
    for c in ["pred_nano", "pred_recovery_ns", "pred_recovery_sm"]:
        base[c] = np.mean([df[c].values for df in dfs], axis=0)
    base["true_small"]  = base["true_nano"]  - base["true_recovery_ns"]
    base["true_medium"] = base["true_small"] - base["true_recovery_sm"]
    return base


def _quality(misses):
    return {
        "mean_miss":         float(misses.mean()),
        "p95_miss":          float(np.percentile(misses, 95)),
        "catastrophic_rate": float((misses > CATASTROPHIC_T).mean()),
    }


def _evaluate_min_gain(df, mg_ns, mg_sm):
    pred_ns = df["pred_recovery_ns"].values
    pred_sm = df["pred_recovery_sm"].values
    true_per_tier = np.stack([
        df["true_nano"].values, df["true_small"].values, df["true_medium"].values,
    ])
    n = len(df)
    pick_nano  = pred_ns < mg_ns
    pick_small = (~pick_nano) & (pred_sm < mg_sm)
    pick_medium = ~(pick_nano | pick_small)
    tier_idx = np.where(pick_nano, 0, np.where(pick_small, 1, 2))
    energy_total_mj = (pick_nano.sum() * ENERGY_MJ[0]
                       + pick_small.sum() * ENERGY_MJ[1]
                       + pick_medium.sum() * ENERGY_MJ[2])
    misses = true_per_tier[tier_idx, np.arange(n)]
    return {
        **_quality(misses),
        "energy_total_j": energy_total_mj / 1000,
        "pct_nano":   pick_nano.sum() / n * 100,
        "pct_small":  pick_small.sum() / n * 100,
        "pct_medium": pick_medium.sum() / n * 100,
    }


def _evaluate_baseline(df, tier):
    misses = np.stack([df["true_nano"].values, df["true_small"].values,
                       df["true_medium"].values])[tier]
    n = len(df)
    return {
        **_quality(misses),
        "energy_total_j": n * ENERGY_MJ[tier] / 1000,
        "pct_nano":   100.0 if tier == 0 else 0.0,
        "pct_small":  100.0 if tier == 1 else 0.0,
        "pct_medium": 100.0 if tier == 2 else 0.0,
    }


def _tune(train_df):
    ref = _evaluate_baseline(train_df, tier=2)
    best = None
    for mg_ns in GRID:
        for mg_sm in GRID:
            m = _evaluate_min_gain(train_df, mg_ns, mg_sm)
            quality_gain = 1.0 - m["mean_miss"] / max(ref["mean_miss"], 1e-9)
            energy_gain  = 1.0 - m["energy_total_j"] / max(ref["energy_total_j"], 1e-9)
            score = quality_gain + QUALITY_WEIGHT * energy_gain
            if best is None or score > best["score"]:
                best = {"mg_ns": mg_ns, "mg_sm": mg_sm, "score": score,
                        "train_mean_miss": m["mean_miss"],
                        "train_energy_j":  m["energy_total_j"]}
    return best


def controller_evaluate(pred_dir, split):
    df_all = _load_predictions(pred_dir)
    df = df_all[df_all["split"] == split].reset_index(drop=True)
    intersections = sorted(df["intersection"].unique())

    print(f"\n[controller] Train/test split — {split} portion, "
          f"{len(df)} decisions across {len(intersections)} intersection(s).")
    print(f"[controller] Per-intersection chronological "
          f"{int(TRAIN_FRAC_CTRL*100)}/{int((1-TRAIN_FRAC_CTRL)*100)} split.")
    print(f"[controller] Tuning score = quality_gain + "
          f"{QUALITY_WEIGHT} * energy_gain (vs always_medium)\n")

    rows = []
    header = (f"{'intersection':28s}  n_tr n_te   "
              f"(mg_ns,mg_sm)   TEST mean   p95     catastr   E(J)     mix n/s/m")
    print("=" * 110); print(header); print("=" * 110)

    for inter in intersections:
        sub = df[df["intersection"] == inter].sort_values("frame_idx") \
                                              .reset_index(drop=True)
        n = len(sub)
        cut = int(n * TRAIN_FRAC_CTRL)
        train = sub.iloc[:cut].reset_index(drop=True)
        test  = sub.iloc[cut:].reset_index(drop=True)
        if len(train) == 0 or len(test) == 0:
            print(f"  {inter}: insufficient data, skipping")
            continue
        best = _tune(train)
        echo = _evaluate_min_gain(test, best["mg_ns"], best["mg_sm"])
        bn = _evaluate_baseline(test, 0)
        bs = _evaluate_baseline(test, 1)
        bm = _evaluate_baseline(test, 2)
        print(f"{inter:28s}  {len(train):4d} {len(test):4d}   "
              f"({best['mg_ns']:.3f},{best['mg_sm']:.3f})   "
              f"{echo['mean_miss']:.3f}  {echo['p95_miss']:.3f}  "
              f"{echo['catastrophic_rate']*100:5.1f}%  "
              f"{echo['energy_total_j']:7.1f}  "
              f"({echo['pct_nano']:4.1f}/{echo['pct_small']:4.1f}/{echo['pct_medium']:4.1f})")
        for ctrl, m in [("min_gain_tuned", echo), ("always_nano", bn),
                        ("always_small", bs), ("always_medium", bm)]:
            rows.append({
                "intersection": inter,
                "n_train": len(train), "n_test": len(test),
                "controller": ctrl,
                "tuned_mg_ns": best["mg_ns"] if ctrl == "min_gain_tuned" else None,
                "tuned_mg_sm": best["mg_sm"] if ctrl == "min_gain_tuned" else None,
                **m,
            })

    out = pd.DataFrame(rows)
    out_csv = Path(pred_dir) / f"sweep_train_test_{split}.csv"
    out.to_csv(out_csv, index=False)
    print(f"\n  CSV: {out_csv}")
    return out


# ── Main ──

def main():
    p = argparse.ArgumentParser(
        description="Recovery-clipping ablation (clip_both): both recoveries clipped")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--csv", type=str, default=None)
    p.add_argument("--box-dir", type=str, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ks", type=str, default="20,25,30,35,40,45,50")
    p.add_argument("--seeds", type=str,
                   default=",".join(str(s) for s in REPORT_SEEDS))
    p.add_argument("--T", type=float, default=3000.0)
    args = p.parse_args()

    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent.parent
    if args.csv is None:
        candidates = [repo_root / "pod_features_merged_95.csv",
                      here.parent.parent.parent / "pod_features_merged_95.csv",
                      Path(os.environ.get("ECHO_FEATURES_CSV", here / "pod_features_merged_95.csv"))]
        for c in candidates:
            if c.exists():
                args.csv = str(c); break
        if args.csv is None:
            raise FileNotFoundError(
                "Cannot find pod_features_merged_95.csv. Use --csv.")
    if args.box_dir is None:
        candidates = [repo_root / "box_results",
                      Path(os.environ.get("ECHO_BOX_DIR", here / "box_results"))]
        for c in candidates:
            if c.exists() and list(c.glob("*.pkl")):
                args.box_dir = str(c); break
        if args.box_dir is None:
            raise FileNotFoundError("Cannot find box_results/. Use --box-dir.")
    if args.out_dir is None:
        args.out_dir = here / "clip_both"

    gpu_id = args.gpu
    ks = [int(k) for k in args.ks.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.time()
    print("=" * 70)
    print("  CLIPPING ABLATION — clip_both")
    print(f"  recovery_nano_to_small  : CLIPPED at 0")
    print(f"  recovery_small_to_medium: CLIPPED at 0")
    print(f"  T = {args.T}, class-aware matching")
    print(f"  GPU: cuda:{gpu_id}    Output: {args.out_dir}")
    print("=" * 70)

    print(f"\nBuilding augmented df (T={args.T})...", flush=True)
    t0 = time.time()
    df = build_augmented_df(args.csv, args.box_dir, T=args.T)
    print(f"  rows={len(df):,}  ({time.time()-t0:.0f}s)", flush=True)
    aug_path = args.out_dir / "augmented.parquet"
    df.to_parquet(aug_path)
    del df

    print(f"\nSTEP 1: 3-seed permutation importance", flush=True)
    t0 = time.time()
    ranked_feats = perm_importance_3seed(str(aug_path), f"cuda:{gpu_id}",
                                         args.out_dir)
    print(f"  Step 1 done ({(time.time()-t0)/60:.1f} min)", flush=True)

    print(f"\nSTEP 2: subset sweep at k={ks}", flush=True)
    t0 = time.time()
    sweep_results = []
    for k in ks:
        print(f"  k={k} ...", end=" ", flush=True)
        r = sweep_worker((k, gpu_id, str(aug_path), ranked_feats))
        sweep_results.append(r)
        print(f"w_r_sm={r['within_r_recovery_small_to_medium']:.4f}", flush=True)
    print(f"  Step 2 done ({(time.time()-t0)/60:.1f} min)", flush=True)

    sw_df = pd.DataFrame(sorted(sweep_results, key=lambda r: r["k"]))
    sw_df["score"] = (sw_df["within_r_recovery_nano_to_small"]
                      + sw_df["within_r_recovery_small_to_medium"]
                      + sw_df["cross_r_miss_rate_nano"])
    sw_df["score_old"] = (sw_df["within_r_recovery_nano_to_small"]
                          + sw_df["cross_r_miss_rate_nano"])
    sw_df.to_csv(args.out_dir / "subset_sweep.tsv", sep="\t", index=False)

    best_row = sw_df.loc[sw_df["score"].idxmax()]
    best_k = int(best_row["k"])
    best_feats = ranked_feats[:best_k]
    print(f"\n  >>> Selected k = {best_k}  (score = {best_row['score']:.4f})", flush=True)

    print(f"\nSTEP 3: validation at k={best_k}, seeds={seeds}", flush=True)
    t0 = time.time()
    seed_results = []
    for seed in seeds:
        print(f"  seed={seed} ...", end=" ", flush=True)
        r = seed_worker((seed, gpu_id, str(aug_path), best_feats,
                         str(args.out_dir)))
        seed_results.append(r)
        print(f"w_r_sm={r['within_r_recovery_small_to_medium']:.4f}  "
              f"c_r_sm={r['cross_r_recovery_small_to_medium']:.4f}", flush=True)
    print(f"  Step 3 done ({(time.time()-t0)/60:.1f} min)", flush=True)

    seed_df = pd.DataFrame(sorted(seed_results, key=lambda r: r["seed"]))
    seed_df.to_csv(args.out_dir / "best_subset_validation.tsv",
                   sep="\t", index=False)

    summary = {"config": f"clip_both_T{args.T}_k{best_k}", "best_k": best_k}
    for split in ["within", "cross"]:
        for name in CFG["targets"]:
            rs = [r[f"{split}_r_{name}"] for r in seed_results]
            ms = [r[f"{split}_mse_{name}"] for r in seed_results]
            summary[f"{split}_r_{name}_mean"]   = float(np.mean(rs))
            summary[f"{split}_r_{name}_std"]    = float(np.std(rs))
            summary[f"{split}_mse_{name}_mean"] = float(np.mean(ms))
            summary[f"{split}_mse_{name}_std"]  = float(np.std(ms))
    with open(args.out_dir / "best_subset_validation.tsv", "a") as f:
        f.write(f"\n# Summary: {summary}\n")

    with open(args.out_dir / "selected_features.txt", "w") as f:
        f.write(f"# k={best_k} features (clip_both variant)\n")
        for feat in best_feats:
            f.write(feat + "\n")

    print(f"\n{'=' * 70}")
    print(f"  Feature pipeline DONE  ({(time.time()-t_total)/60:.1f} min)")
    print(f"  Selected k = {best_k}    Predictions in {args.out_dir}")
    print(f"{'=' * 70}")

    print(f"\n>>> Running controller evaluation on {args.out_dir}")
    controller_evaluate(args.out_dir, split="within")
    controller_evaluate(args.out_dir, split="cross")

    print(f"\n  Total wall time: {(time.time()-t_total)/60:.1f} min")
    print(f"  All outputs in: {args.out_dir}")


if __name__ == "__main__":
    main()
