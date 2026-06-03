#!/usr/bin/env python3
"""Retrain the native-1fps NE12th held-out fold (seed 45) and export a Jetson bundle.

Reads:  augmented.parquet ($ECHO_AUG_PATH), deployed_29_features.txt,
        W_SWEEP/w_sweep_W{0.5,0.75}.csv, LOO_CV predictions ($ECHO_LOO_DIR)
Writes: deploy_1fps_29feat/NE12th/{lstm.pt, scaler.pkl, target_stats.npz,
        feature_order.json, thresholds.json, config.json}
"""
import os, sys, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent / "pipeline"
sys.path.insert(0, str(ARTIFACTS))
import importlib
_mod = importlib.import_module("03_feature_selection")
CFG = _mod.CFG

CHEAP = Path(os.environ.get("ECHO_CHEAP_DIR", HERE))
AUG = Path(os.environ.get("ECHO_AUG_PATH", CHEAP / "preds_2fps" / "augmented.parquet"))
OUTDIR = CHEAP / "deploy_1fps_29feat" / "NE12th"
FEATS = [l.strip() for l in (HERE.parent / "pipeline" / "deployed_29_features.txt").read_text().splitlines()
         if l.strip() and not l.startswith("#")]
HELD = "Bellevue_116th_NE12th"
SEED = 45
ALL = ["Bellevue_116th_NE12th", "Bellevue_150th_Eastgate", "Bellevue_150th_Newport",
       "Bellevue_150th_SE38th", "Bellevue_Bellevue_NE8th"]
_SCALER = {}


def fit_scaler_1fps(train_df, feat_cols):
    from sklearn.preprocessing import StandardScaler
    warmup = CFG["warmup_frames"]
    gc = ["sequence", "video"] if "video" in train_df.columns else ["sequence"]
    kept = [sdf.sort_values("frame_id").iloc[warmup:].iloc[::2]
            for _, sdf in train_df.groupby(gc)]
    sc = StandardScaler(); sc.fit(pd.concat(kept, ignore_index=True)[feat_cols].values)
    _SCALER["sc"] = sc
    return sc


def build_windows_1fps(df, feat_cols, tgt_cols, stride, scaler):
    W, H, SW = CFG["window"], CFG["horizon"], CFG["sub_window"]
    n_steps = H // SW; total = W + H
    Xs, Ys, labs = [], [], []
    gc = ["sequence", "video"] if "video" in df.columns else ["sequence"]
    warmup = CFG["warmup_frames"]
    for _, sdf in df.groupby(gc):
        sdf = sdf.sort_values("frame_id").reset_index(drop=True)
        if warmup > 0:
            sdf = sdf.iloc[warmup:].reset_index(drop=True)
        sdf = sdf.iloc[::2].reset_index(drop=True)
        if len(sdf) < total:
            continue
        fv = scaler.transform(sdf[feat_cols].values); tv = sdf[tgt_cols].values
        for t in range(0, len(sdf) - total + 1, stride):
            Xs.append(fv[t:t + W])
            tg = np.zeros((n_steps, len(tgt_cols)), dtype=np.float32)
            for step in range(n_steps):
                s = t + W + step * SW
                tg[step] = tv[s:s + SW].mean(axis=0)
            Ys.append(tg); labs.append(sdf["sequence"].iloc[0])
    return (np.array(Xs, dtype=np.float32), np.array(Ys, dtype=np.float32), labs)


_mod.fit_scaler = fit_scaler_1fps
_mod.build_windows = build_windows_1fps


def main():
    import torch
    device = torch.device("cuda:0"); torch.cuda.set_device(0)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    n_steps = CFG["horizon"] // CFG["sub_window"]; k = len(FEATS)

    CFG["test_intersection"] = HELD
    CFG["train_intersections"] = [x for x in ALL if x != HELD]
    df_full = pd.read_parquet(AUG)
    data = _mod.prepare(df_full, FEATS)
    scaler = _SCALER["sc"]
    print(f"NE12th fold: train={data['n_train']} es={data['n_es']} "
          f"cross={len(data['X_c'])}  k={k}", flush=True)

    _mod.set_seed(SEED)
    model, best_ep = _mod.train_model(data["X_train"], data["y_train_norm"],
                                      data["X_es"], data["y_es_norm"], k, n_steps, device)
    cm = _mod.metrics_with_mse(
        _mod.predict_(model, data["X_c"], device) * data["t_std"] + data["t_mean"],
        data["y_c_mean"], CFG["targets"])
    print(f"  trained best_ep={best_ep}  cross_r ns={cm['r_recovery_nano_to_small']:.4f} "
          f"sm={cm['r_recovery_small_to_medium']:.4f}", flush=True)

    # ── Save bundle ──
    sd = {kk: v.cpu() for kk, v in model.state_dict().items()}
    torch.save(sd, OUTDIR / "lstm.pt")
    with open(OUTDIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    np.savez(OUTDIR / "target_stats.npz",
             mean=np.asarray(data["t_mean"], np.float32),
             std=np.asarray(data["t_std"], np.float32))
    (OUTDIR / "feature_order.json").write_text(json.dumps(FEATS, indent=2))

    sw = {w: pd.read_csv(CHEAP / f"W_SWEEP/w_sweep_W{w}.csv") for w in ["0.5", "0.75"]}
    def row(w): return sw[w][sw[w].fold == "116th_NE12th"].iloc[0]
    r05, r075 = row("0.5"), row("0.75")
    thr = {
        "fold": HELD, "seed": SEED, "fps": 1,
        "tuning": "min-gain controller, cross-split per-intersection 60/40, native-1fps",
        "W_0.5": {"mg_ns": float(r05.mg_ns), "mg_sm": float(r05.mg_sm),
                  "sys_sav_pct": float(r05.sys_sav), "yolo_sav_pct": float(r05.yolo_sav),
                  "quality_delta_miss": float(r05.added_miss), "echo_miss": float(r05.echo_miss)},
        "W_0.75": {"mg_ns": float(r075.mg_ns), "mg_sm": float(r075.mg_sm),
                   "sys_sav_pct": float(r075.sys_sav), "yolo_sav_pct": float(r075.yolo_sav),
                   "quality_delta_miss": float(r075.added_miss), "echo_miss": float(r075.echo_miss)},
        "feat_energy_frac_pct_at_1fps": 184.0 / 1941.0 * 100,
    }
    (OUTDIR / "thresholds.json").write_text(json.dumps(thr, indent=2))
    (OUTDIR / "config.json").write_text(json.dumps({
        "model_class": "MultiOutputLSTM",
        "lstm_pt_format": "pure state_dict; load via MultiOutputLSTM(input_size=29, n_steps=5) "
                          "then load_state_dict(torch.load('lstm.pt', weights_only=True))",
        "input_size": k, "n_steps": n_steps, "n_targets": 3,
        "arch": {kk: CFG[kk] for kk in ("window", "horizon", "sub_window",
                                        "hidden_size", "n_layers", "dropout")},
        "targets": CFG["targets"],
        "provenance": "native-1fps CHEAP_SET LOO; held-out fold=116th_NE12th; seed=45; T=3000",
        "best_epoch": int(best_ep),
    }, indent=2))

    # ── In-process self-check vs stored fold predictions (cross split) ──
    pc = _mod.predict_(model, data["X_c"], device) * data["t_std"] + data["t_mean"]
    stored = pd.read_csv(Path(os.environ.get("ECHO_LOO_DIR", CHEAP / "LOO_CV"))
                         / "native_fold_Bellevue_116th_NE12th"
                         / "predictions_best_seed45.csv")
    sc_cross = stored[stored.split == "cross"].sort_values("frame_idx").reset_index(drop=True)
    n = min(len(pc), len(sc_cross))
    diff = np.abs(pc[:n] - sc_cross[["pred_nano", "pred_recovery_ns",
                                     "pred_recovery_sm"]].values[:n])
    print(f"  in-process vs stored predictions: n={n}  max|Δ|={diff.max():.3e}  "
          f"mean|Δ|={diff.mean():.3e}", flush=True)
    print(f"\nSaved bundle -> {OUTDIR}", flush=True)
    for p in sorted(OUTDIR.iterdir()):
        print(f"    {p.name:20s} {p.stat().st_size:>10,d} B")


if __name__ == "__main__":
    main()
