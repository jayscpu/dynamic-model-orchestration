#!/usr/bin/env python3
"""Train LSTM under 5-fold LOO-CV at 1 fps using the 29 deployed features.

Reads:  augmented.parquet ($ECHO_AUG_PATH), deployed_29_features.txt
Writes: LOO_CV/native_fold_*/predictions_best_seed{45,46,47}.csv,
        cross_r_3seed.tsv, deployable_native1fps_SE38th_seed45.{pt,json}
Env:    NATIVE_FOLDS, NATIVE_SEEDS, NATIVE_MAX_EPOCHS, NATIVE_PATIENCE
"""
import os, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE
sys.path.insert(0, str(ARTIFACTS))
import importlib
_mod = importlib.import_module("03_feature_selection")
CFG = _mod.CFG

CHEAP = Path(os.environ.get("ECHO_CHEAP_DIR", HERE))
AUG = Path(os.environ.get("ECHO_AUG_PATH", CHEAP / "preds_2fps" / "augmented.parquet"))
LOO = Path(os.environ.get("ECHO_LOO_DIR", CHEAP / "LOO_CV"))
FEATS = [l.strip() for l in (HERE / "deployed_29_features.txt").read_text().splitlines()
         if l.strip() and not l.startswith("#")]
SEEDS = [int(s) for s in os.environ.get("NATIVE_SEEDS", "45,46,47").split(",")]
ALL_INTERSECTIONS = [
    "Bellevue_116th_NE12th", "Bellevue_150th_Eastgate", "Bellevue_150th_Newport",
    "Bellevue_150th_SE38th", "Bellevue_Bellevue_NE8th",
]
FOLDS = os.environ.get("NATIVE_FOLDS")
FOLDS = [f for f in FOLDS.split(",")] if FOLDS else list(ALL_INTERSECTIONS)
EXPORT_FOLD = "Bellevue_150th_SE38th"
EXPORT_SEED = 45

if os.environ.get("NATIVE_MAX_EPOCHS"):
    CFG["max_epochs"] = int(os.environ["NATIVE_MAX_EPOCHS"])
if os.environ.get("NATIVE_PATIENCE"):
    CFG["patience"] = int(os.environ["NATIVE_PATIENCE"])

# ── 1fps decimation ──
_LAST_SCALER = {"scaler": None}


def fit_scaler_1fps(train_df, feat_cols):
    from sklearn.preprocessing import StandardScaler
    group_cols = ["sequence", "video"] if "video" in train_df.columns else ["sequence"]
    warmup = CFG["warmup_frames"]
    kept = []
    for _, sdf in train_df.groupby(group_cols):
        sdf = sdf.sort_values("frame_id")
        sdf = sdf.iloc[warmup:]
        sdf = sdf.iloc[::2]
        kept.append(sdf)
    sc = StandardScaler()
    sc.fit(pd.concat(kept, ignore_index=True)[feat_cols].values)
    _LAST_SCALER["scaler"] = sc
    return sc


def build_windows_1fps(df, feat_cols, tgt_cols, stride, scaler):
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
        sdf = sdf.iloc[::2].reset_index(drop=True)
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


_mod.fit_scaler = fit_scaler_1fps
_mod.build_windows = build_windows_1fps


def export_model(model, scaler, data, fold_dir):
    import torch
    bundle = {
        "kind": "cheap_set_native_1fps",
        "fold_held_out": EXPORT_FOLD,
        "seed": EXPORT_SEED,
        "feat_cols": FEATS,
        "targets": CFG["targets"],
        "arch": {k: CFG[k] for k in ("window", "horizon", "sub_window",
                                     "hidden_size", "n_layers", "dropout")},
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "target_mean": np.asarray(data["t_mean"], dtype=np.float32),
        "target_std": np.asarray(data["t_std"], dtype=np.float32),
        "fps": 1,
    }
    out = LOO / "deployable_native1fps_SE38th_seed45.pt"
    torch.save(bundle, out)
    (LOO / "deployable_native1fps_SE38th_seed45.json").write_text(json.dumps({
        "kind": bundle["kind"], "fold_held_out": EXPORT_FOLD, "seed": EXPORT_SEED,
        "n_feat": len(FEATS), "feat_cols": FEATS, "targets": CFG["targets"],
        "arch": bundle["arch"], "fps": 1,
    }, indent=2))
    print(f"    >>> exported deployable model -> {out}", flush=True)


def main():
    import torch
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    n_steps = CFG["horizon"] // CFG["sub_window"]
    k = len(FEATS)
    print(f"NATIVE-1fps LOO-CV  CHEAP_SET k={k}  seeds={SEEDS}  folds={FOLDS}  "
          f"T=3000  max_epochs={CFG['max_epochs']} patience={CFG['patience']}",
          flush=True)

    df_full = pd.read_parquet(AUG)
    t_all = time.time()

    for held in FOLDS:
        CFG["test_intersection"] = held
        CFG["train_intersections"] = [x for x in ALL_INTERSECTIONS if x != held]
        fold_dir = LOO / f"native_fold_{held}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*64}\nFOLD held-out = {held}\n{'='*64}", flush=True)

        seed_rows = []
        for seed in SEEDS:
            data = _mod.prepare(df_full, FEATS)
            if seed == SEEDS[0]:
                print(f"  windows train={data['n_train']} es={data['n_es']} "
                      f"within={len(data['X_w'])} cross={len(data['X_c'])}", flush=True)
            _mod.set_seed(seed)
            t0 = time.time()
            model, best_ep = _mod.train_model(
                data["X_train"], data["y_train_norm"],
                data["X_es"], data["y_es_norm"], k, n_steps, device)
            pc = _mod.predict_(model, data["X_c"], device) * data["t_std"] + data["t_mean"]
            pw = _mod.predict_(model, data["X_w"], device) * data["t_std"] + data["t_mean"]
            cm = _mod.metrics_with_mse(pc, data["y_c_mean"], CFG["targets"])
            wm = _mod.metrics_with_mse(pw, data["y_w_mean"], CFG["targets"])

            rows = []
            for i in range(len(data["y_c_mean"])):
                rows.append({
                    "frame_idx": i, "split": "cross",
                    "pred_nano": float(pc[i, 0]), "pred_recovery_ns": float(pc[i, 1]),
                    "pred_recovery_sm": float(pc[i, 2]),
                    "true_nano": float(data["y_c_mean"][i, 0]),
                    "true_recovery_ns": float(data["y_c_mean"][i, 1]),
                    "true_recovery_sm": float(data["y_c_mean"][i, 2]),
                    "intersection": (data["seq_c"][i] if i < len(data["seq_c"]) else held),
                })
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
            pd.DataFrame(rows).to_csv(fold_dir / f"predictions_best_seed{seed}.csv", index=False)
            seed_rows.append({"seed": seed, "best_ep": best_ep,
                              **{f"cross_r_{n}": cm[f"r_{n}"] for n in CFG["targets"]},
                              **{f"within_r_{n}": wm[f"r_{n}"] for n in CFG["targets"]}})
            print(f"    seed {seed}: best_ep={best_ep} ({time.time()-t0:.0f}s)  "
                  f"cross_r ns={cm['r_recovery_nano_to_small']:.4f} "
                  f"sm={cm['r_recovery_small_to_medium']:.4f} | "
                  f"within_r ns={wm['r_recovery_nano_to_small']:.4f} "
                  f"sm={wm['r_recovery_small_to_medium']:.4f}", flush=True)

            if held == EXPORT_FOLD and seed == EXPORT_SEED:
                export_model(model, _LAST_SCALER["scaler"], data, fold_dir)
            del model; torch.cuda.empty_cache()

        pd.DataFrame(seed_rows).to_csv(fold_dir / "cross_r_3seed.tsv", sep="\t", index=False)

    print(f"\nALL FOLDS DONE ({(time.time()-t_all)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
