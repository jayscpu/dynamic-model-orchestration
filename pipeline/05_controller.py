#!/usr/bin/env python3
"""Tune the min-gain controller per intersection on a 60/40 chronological split.

Reads:  predictions_best_seed*.csv ($ECHO_PRED_DIR)
Writes: results/controller/sweep_train_test_{SPLIT}.csv ($ECHO_RESULTS_DIR)
Env:    ECHO_SPLIT (within|cross), ECHO_QUALITY_WEIGHT, ECHO_RESULTS_TAG
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

PER_INFERENCE_MJ = {0: 198.3, 1: 254.8, 2: 369.5}
FRAMES_PER_DECISION = 30
ENERGY_MJ = {k: v * FRAMES_PER_DECISION for k, v in PER_INFERENCE_MJ.items()}

HERE = Path(__file__).resolve().parent


def _find_pred_dir():
    """Locate the directory containing predictions_best_seed*.csv."""
    candidates = [os.environ.get("ECHO_PRED_DIR")]
    candidates += [
        HERE / "results" / "recalibration",
        HERE / "predictions",
    ]
    for c in candidates:
        if c and list(Path(c).glob("predictions_best_seed*.csv")):
            return Path(c)
    raise FileNotFoundError(
        "Could not find predictions_best_seed*.csv. "
        "Set ECHO_PRED_DIR or copy the prediction CSVs into draft/predictions/.")


PRED_DIR = _find_pred_dir()
PRED_FILES = sorted(PRED_DIR.glob("predictions_best_seed*.csv"))
assert PRED_FILES, f"No predictions_best_seed*.csv files in {PRED_DIR}"

SPLIT = os.environ.get("ECHO_SPLIT", "within")
assert SPLIT in {"within", "cross"}, f"ECHO_SPLIT must be within|cross"
TRAIN_FRAC = 0.60
CATASTROPHIC_T = 0.50
GRID = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
QUALITY_WEIGHT = float(os.environ.get("ECHO_QUALITY_WEIGHT", 0.5))

TAG = os.environ.get("ECHO_RESULTS_TAG", PRED_DIR.name)
RESULTS_DIR = Path(os.environ.get("ECHO_RESULTS_DIR", HERE / "results" / "controller"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = RESULTS_DIR / f"sweep_train_test_{SPLIT}.csv"


# ── Helpers ──

def load_predictions():
    dfs = [pd.read_csv(p) for p in PRED_FILES]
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


def quality(misses):
    return {
        "mean_miss":         float(misses.mean()),
        "p95_miss":          float(np.percentile(misses, 95)),
        "catastrophic_rate": float((misses > CATASTROPHIC_T).mean()),
    }


def evaluate_min_gain(df, mg_ns, mg_sm):
    """Run the min_gain controller on df with given thresholds, return metrics."""
    pred_ns = df["pred_recovery_ns"].values
    pred_sm = df["pred_recovery_sm"].values
    true_per_tier = np.stack([
        df["true_nano"].values,
        df["true_small"].values,
        df["true_medium"].values,
    ])
    n = len(df)
    pick_nano = pred_ns < mg_ns
    pick_small = (~pick_nano) & (pred_sm < mg_sm)
    pick_medium = ~(pick_nano | pick_small)
    tier_idx = np.where(pick_nano, 0, np.where(pick_small, 1, 2))
    energy_total_mj = (pick_nano.sum() * ENERGY_MJ[0]
                       + pick_small.sum() * ENERGY_MJ[1]
                       + pick_medium.sum() * ENERGY_MJ[2])
    misses = true_per_tier[tier_idx, np.arange(n)]
    return {
        **quality(misses),
        "energy_total_j": energy_total_mj / 1000,
        "pct_nano":   pick_nano.sum() / n * 100,
        "pct_small":  pick_small.sum() / n * 100,
        "pct_medium": pick_medium.sum() / n * 100,
    }


def evaluate_baseline(df, tier):
    misses = np.stack([df["true_nano"].values,
                        df["true_small"].values,
                        df["true_medium"].values])[tier]
    n = len(df)
    return {
        **quality(misses),
        "energy_total_j": n * ENERGY_MJ[tier] / 1000,
        "pct_nano":   100.0 if tier == 0 else 0.0,
        "pct_small":  100.0 if tier == 1 else 0.0,
        "pct_medium": 100.0 if tier == 2 else 0.0,
    }


def tune(train_df):
    """Pick the (mg_ns, mg_sm) maximising a quality+energy score vs train always_medium."""
    ref = evaluate_baseline(train_df, tier=2)
    best = None
    for mg_ns in GRID:
        for mg_sm in GRID:
            m = evaluate_min_gain(train_df, mg_ns, mg_sm)
            quality_gain = 1.0 - m["mean_miss"] / max(ref["mean_miss"], 1e-9)
            energy_gain = 1.0 - m["energy_total_j"] / max(ref["energy_total_j"], 1e-9)
            score = quality_gain + QUALITY_WEIGHT * energy_gain
            if best is None or score > best["score"]:
                best = {"mg_ns": mg_ns, "mg_sm": mg_sm, "score": score,
                        "train_mean_miss": m["mean_miss"],
                        "train_energy_j":  m["energy_total_j"]}
    return best


# ── Main ──

def main():
    df_all = load_predictions()
    df = df_all[df_all["split"] == SPLIT].reset_index(drop=True)
    intersections = sorted(df["intersection"].unique())

    print(f"Train/test split — {SPLIT} portion, "
          f"{len(df)} decisions across {len(intersections)} intersection(s).")
    print(f"Per-intersection chronological split: "
          f"{int(TRAIN_FRAC*100)}% train / {int((1-TRAIN_FRAC)*100)}% test.")
    print(f"Tuning objective:  score = quality_gain + "
          f"{QUALITY_WEIGHT} · energy_gain  (vs always_medium)\n")

    rows = []
    print("=" * 110)
    header = (f"{'intersection':28s}  n_train n_test   "
              f"tuned (mg_ns, mg_sm)   "
              f"TEST mean   p95     catastr   E(J)     mix n/s/m")
    print(header)
    print("=" * 110)

    for inter in intersections:
        sub = df[df["intersection"] == inter].sort_values("frame_idx") \
                                              .reset_index(drop=True)
        n = len(sub)
        cut = int(n * TRAIN_FRAC)
        train = sub.iloc[:cut].reset_index(drop=True)
        test  = sub.iloc[cut:].reset_index(drop=True)
        if len(train) == 0 or len(test) == 0:
            print(f"  {inter}: insufficient data, skipping")
            continue

        best = tune(train)
        echo = evaluate_min_gain(test, best["mg_ns"], best["mg_sm"])
        bn = evaluate_baseline(test, 0)
        bs = evaluate_baseline(test, 1)
        bm = evaluate_baseline(test, 2)

        print(f"{inter:28s}  {len(train):6d} {len(test):6d}   "
              f"({best['mg_ns']:.3f}, {best['mg_sm']:.3f})        "
              f"{echo['mean_miss']:.3f}  {echo['p95_miss']:.3f}  "
              f"{echo['catastrophic_rate']*100:5.1f}%  "
              f"{echo['energy_total_j']:7.1f}  "
              f"({echo['pct_nano']:4.1f}/{echo['pct_small']:4.1f}/{echo['pct_medium']:4.1f})")
        for name, b in [("  vs always_nano:",  bn),
                        ("  vs always_small:", bs),
                        ("  vs always_med:",   bm)]:
            print(f"{name:30s}            "
                  f"                       "
                  f"{b['mean_miss']:.3f}  {b['p95_miss']:.3f}  "
                  f"{b['catastrophic_rate']*100:5.1f}%  "
                  f"{b['energy_total_j']:7.1f}")

        for ctrl, m in [("min_gain_tuned", echo),
                        ("always_nano", bn),
                        ("always_small", bs),
                        ("always_medium", bm)]:
            rows.append({
                "intersection": inter,
                "n_train": len(train), "n_test": len(test),
                "controller": ctrl,
                "tuned_mg_ns": best["mg_ns"] if ctrl == "min_gain_tuned" else None,
                "tuned_mg_sm": best["mg_sm"] if ctrl == "min_gain_tuned" else None,
                **m,
            })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"\n  CSV: {OUT_CSV}")

    # ── Aggregate summary ──
    echo_rows = out[out["controller"] == "min_gain_tuned"]
    med_rows  = out[out["controller"] == "always_medium"]
    if len(echo_rows) and len(med_rows):
        echo_E_total = float(echo_rows["energy_total_j"].sum())
        med_E_total  = float(med_rows["energy_total_j"].sum())
        energy_savings_pct = (1.0 - echo_E_total / med_E_total) * 100

        n_test = int(echo_rows["n_test"].sum())
        weights = echo_rows["n_test"].values / n_test
        echo_mean_miss = float((echo_rows["mean_miss"].values * weights).sum())
        med_mean_miss  = float((med_rows["mean_miss"].values
                               * (med_rows["n_test"].values / n_test)).sum())
        mix = {
            "nano":   float((echo_rows["pct_nano"].values   * weights).sum()),
            "small":  float((echo_rows["pct_small"].values  * weights).sum()),
            "medium": float((echo_rows["pct_medium"].values * weights).sum()),
        }
        mg_pairs = list(zip(echo_rows["tuned_mg_ns"].values,
                            echo_rows["tuned_mg_sm"].values))

        print("\n" + "=" * 78)
        print(f"  AGGREGATE SUMMARY  ({SPLIT}, {len(echo_rows)} intersections, "
              f"{n_test} test decisions)")
        print(f"  Predictions:  {PRED_DIR}")
        print(f"  Results dir:  {RESULTS_DIR}")
        print("=" * 78)
        print(f"  Per-intersection tuned operating points (mg_ns, mg_sm):")
        for inter, mg in zip(echo_rows["intersection"].values, mg_pairs):
            print(f"    {inter:30s}  ({mg[0]:.3f}, {mg[1]:.3f})")
        print(f"\n  min_gain_tuned (test-split, weighted by n_test):")
        print(f"    mean miss rate    {echo_mean_miss:.4f}")
        print(f"    energy total      {echo_E_total:8.1f} J")
        print(f"    tier mix          nano {mix['nano']:.1f}% / "
              f"small {mix['small']:.1f}% / medium {mix['medium']:.1f}%")
        print(f"\n  always_medium baseline (test-split):")
        print(f"    mean miss rate    {med_mean_miss:.4f}")
        print(f"    energy total      {med_E_total:8.1f} J")
        print(f"\n  >>> Energy savings vs always_medium: "
              f"{energy_savings_pct:+.1f}%  "
              f"(quality delta: {echo_mean_miss - med_mean_miss:+.4f} miss rate)")


if __name__ == "__main__":
    main()
