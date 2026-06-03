#!/usr/bin/env python3
"""Compare the clip_none and clip_both ablation runs and recommend a clipping strategy.

Reads (per variant dir): best_subset_validation.tsv,
        sweep_train_test_within.csv, sweep_train_test_cross.csv
Writes: stdout comparison tables and recommendation
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
VARIANTS = ["clip_none", "clip_both"]
TARGETS = ["miss_rate_nano", "recovery_nano_to_small", "recovery_small_to_medium"]
TARGET_SHORT = {
    "miss_rate_nano":           "miss_rate_nano",
    "recovery_nano_to_small":   "recovery_ns",
    "recovery_small_to_medium": "recovery_sm",
}


# ── Loaders ──

def load_validation(variant_dir):
    """Read best_subset_validation.tsv; return (seed_df, summary_dict).
    The summary dict comes from the appended `# Summary:` line, or is
    recomputed from per-seed rows if that line is absent."""
    path = variant_dir / "best_subset_validation.tsv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run the pipeline first.")
    text = path.read_text()
    summary = None
    for line in text.splitlines():
        if line.startswith("# Summary:"):
            summary = ast.literal_eval(line.split("# Summary:", 1)[1].strip())
            break
    seed_df = pd.read_csv(path, sep="\t", comment="#")
    if summary is None:
        summary = {"best_k": None}
        for split in ["within", "cross"]:
            for name in TARGETS:
                summary[f"{split}_r_{name}_mean"]   = float(
                    seed_df[f"{split}_r_{name}"].mean())
                summary[f"{split}_r_{name}_std"]    = float(
                    seed_df[f"{split}_r_{name}"].std(ddof=0))
                summary[f"{split}_mse_{name}_mean"] = float(
                    seed_df[f"{split}_mse_{name}"].mean())
                summary[f"{split}_mse_{name}_std"]  = float(
                    seed_df[f"{split}_mse_{name}"].std(ddof=0))
    return seed_df, summary


def load_controller(variant_dir, split):
    path = variant_dir / f"sweep_train_test_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run the pipeline first.")
    return pd.read_csv(path)


# ── Aggregates ──

def aggregate_controller(ctrl_df):
    """Per-controller weighted means + energy savings vs always_medium."""
    echo = ctrl_df[ctrl_df["controller"] == "min_gain_tuned"]
    med  = ctrl_df[ctrl_df["controller"] == "always_medium"]
    if echo.empty or med.empty:
        return None
    n_test = int(echo["n_test"].sum())
    w_echo = echo["n_test"].values / n_test
    w_med  = med["n_test"].values  / n_test
    echo_E = float(echo["energy_total_j"].sum())
    med_E  = float(med["energy_total_j"].sum())
    return {
        "n_intersections": int(len(echo)),
        "n_test": n_test,
        "echo_mean_miss": float((echo["mean_miss"].values * w_echo).sum()),
        "med_mean_miss":  float((med["mean_miss"].values  * w_med).sum()),
        "echo_energy_j":  echo_E,
        "med_energy_j":   med_E,
        "energy_savings_pct": (1.0 - echo_E / med_E) * 100,
        "mix_nano":   float((echo["pct_nano"].values   * w_echo).sum()),
        "mix_small":  float((echo["pct_small"].values  * w_echo).sum()),
        "mix_medium": float((echo["pct_medium"].values * w_echo).sum()),
    }


# ── Printing ──

def hr(c="─", n=92):
    print(c * n)


def print_predictor_block(summaries):
    hr("═")
    print("  PREDICTOR METRICS  (3-seed validation, REPORT_SEEDS=45,46,47)")
    hr("═")
    print(f"  {'':30s} {'clip_none':>22s}     {'clip_both':>22s}")
    print(f"  {'selected k':30s} {str(summaries['clip_none']['best_k']):>22s}"
          f"     {str(summaries['clip_both']['best_k']):>22s}")
    print()
    for metric in ["r", "mse"]:
        for split in ["within", "cross"]:
            label = f"{split} {metric.upper()}"
            hr()
            print(f"  {label}")
            hr()
            for name in TARGETS:
                short = TARGET_SHORT[name]
                k = f"{split}_{metric}_{name}"
                a = summaries["clip_none"]
                b = summaries["clip_both"]
                a_str = f"{a[f'{k}_mean']:+.4f} ± {a[f'{k}_std']:.4f}"
                b_str = f"{b[f'{k}_mean']:+.4f} ± {b[f'{k}_std']:.4f}"
                better = ""
                if metric == "r":
                    if a[f"{k}_mean"] > b[f"{k}_mean"]:
                        better = "  ← clip_none"
                    elif b[f"{k}_mean"] > a[f"{k}_mean"]:
                        better = "  ← clip_both"
                else:
                    if a[f"{k}_mean"] < b[f"{k}_mean"]:
                        better = "  ← clip_none"
                    elif b[f"{k}_mean"] < a[f"{k}_mean"]:
                        better = "  ← clip_both"
                print(f"  {short:30s} {a_str:>22s}     {b_str:>22s}{better}")
            print()


def print_controller_block(ctrl_dfs, split):
    hr("═")
    print(f"  CONTROLLER TEST-SPLIT RESULTS — {split.upper()}")
    print(f"  Per-intersection: tuned (mg_ns, mg_sm), test mean miss, "
          f"energy (J), tier mix")
    hr("═")
    a = ctrl_dfs["clip_none"]
    b = ctrl_dfs["clip_both"]
    a_echo = a[a["controller"] == "min_gain_tuned"].set_index("intersection")
    b_echo = b[b["controller"] == "min_gain_tuned"].set_index("intersection")
    inters = sorted(set(a_echo.index) | set(b_echo.index))

    header = (f"  {'intersection':28s} {'variant':10s} "
              f"{'(mg_ns,mg_sm)':>14s} {'mean_miss':>10s} {'E(J)':>9s} "
              f"{'n/s/m mix (%)':>22s}")
    print(header)
    hr()
    for inter in inters:
        for vname, src in [("clip_none", a_echo), ("clip_both", b_echo)]:
            if inter not in src.index:
                print(f"  {inter:28s} {vname:10s}   (missing)")
                continue
            r = src.loc[inter]
            mg = f"({r['tuned_mg_ns']:.3f},{r['tuned_mg_sm']:.3f})"
            mix = f"{r['pct_nano']:4.1f}/{r['pct_small']:4.1f}/{r['pct_medium']:4.1f}"
            print(f"  {inter:28s} {vname:10s} "
                  f"{mg:>14s} {r['mean_miss']:10.4f} {r['energy_total_j']:9.1f} "
                  f"{mix:>22s}")
        print()


def print_aggregate_block(aggs, split):
    hr("═")
    print(f"  AGGREGATE — {split.upper()} (weighted by n_test)")
    hr("═")
    a, b = aggs["clip_none"], aggs["clip_both"]
    if a is None or b is None:
        print("  (missing controller rows)")
        return
    rows = [
        ("intersections",        f"{a['n_intersections']}",         f"{b['n_intersections']}"),
        ("n_test (decisions)",   f"{a['n_test']}",                   f"{b['n_test']}"),
        ("min_gain mean miss",   f"{a['echo_mean_miss']:.4f}",       f"{b['echo_mean_miss']:.4f}"),
        ("always_medium miss",   f"{a['med_mean_miss']:.4f}",        f"{b['med_mean_miss']:.4f}"),
        ("min_gain energy (J)",  f"{a['echo_energy_j']:.1f}",        f"{b['echo_energy_j']:.1f}"),
        ("always_med energy (J)",f"{a['med_energy_j']:.1f}",         f"{b['med_energy_j']:.1f}"),
        ("energy savings",       f"{a['energy_savings_pct']:+.1f}%", f"{b['energy_savings_pct']:+.1f}%"),
        ("tier mix nano",        f"{a['mix_nano']:.1f}%",            f"{b['mix_nano']:.1f}%"),
        ("tier mix small",       f"{a['mix_small']:.1f}%",           f"{b['mix_small']:.1f}%"),
        ("tier mix medium",      f"{a['mix_medium']:.1f}%",          f"{b['mix_medium']:.1f}%"),
    ]
    print(f"  {'metric':28s} {'clip_none':>22s}     {'clip_both':>22s}")
    hr()
    for label, sa, sb in rows:
        print(f"  {label:28s} {sa:>22s}     {sb:>22s}")
    print()


def recommend(summaries, aggs):
    hr("═")
    print("  RECOMMENDATION")
    hr("═")
    p_wins = {"clip_none": 0, "clip_both": 0}
    for metric, better in [("r", "max"), ("mse", "min")]:
        for split in ["within", "cross"]:
            for name in TARGETS:
                k = f"{split}_{metric}_{name}_mean"
                a, b = summaries["clip_none"][k], summaries["clip_both"][k]
                if a == b:
                    continue
                if (better == "max" and a > b) or (better == "min" and a < b):
                    p_wins["clip_none"] += 1
                else:
                    p_wins["clip_both"] += 1
    print(f"  Predictor head-to-head (12 metric × split × target combos):")
    print(f"    clip_none wins: {p_wins['clip_none']:>2d}")
    print(f"    clip_both wins: {p_wins['clip_both']:>2d}")
    print()
    for split in ["within", "cross"]:
        a, b = aggs[split]["clip_none"], aggs[split]["clip_both"]
        if a is None or b is None:
            continue
        d_miss = a["echo_mean_miss"] - b["echo_mean_miss"]
        d_energy = a["energy_savings_pct"] - b["energy_savings_pct"]
        print(f"  Controller {split:5s}: "
              f"Δmean_miss(none-both) = {d_miss:+.4f}    "
              f"Δenergy_savings(none-both) = {d_energy:+.1f} pp")
    print()
    winner_pred = "clip_none" if p_wins["clip_none"] >= p_wins["clip_both"] else "clip_both"
    ctrl_score = {"clip_none": 0, "clip_both": 0}
    for split in ["within", "cross"]:
        a, b = aggs[split]["clip_none"], aggs[split]["clip_both"]
        if a is None or b is None:
            continue
        if a["energy_savings_pct"] > b["energy_savings_pct"]:
            ctrl_score["clip_none"] += 1
        elif b["energy_savings_pct"] > a["energy_savings_pct"]:
            ctrl_score["clip_both"] += 1
        if a["echo_mean_miss"] < b["echo_mean_miss"]:
            ctrl_score["clip_none"] += 1
        elif b["echo_mean_miss"] < a["echo_mean_miss"]:
            ctrl_score["clip_both"] += 1
    winner_ctrl = "clip_none" if ctrl_score["clip_none"] >= ctrl_score["clip_both"] else "clip_both"

    if winner_pred == winner_ctrl:
        verdict = winner_pred
        why = "wins on both predictor metrics and controller behaviour"
    else:
        verdict = winner_ctrl
        why = (f"predictor edge goes to {winner_pred}, but controller "
               f"behaviour (energy savings + miss rate) favours {winner_ctrl} — "
               f"the controller is the downstream eval, so it gets the tiebreaker")
    print(f"  >>> Recommended clipping strategy: {verdict.upper()}")
    print(f"      {why}")
    print()
    print("  Interpretation:")
    print("    - clip_none keeps the recovery sign — negative values flag")
    print("      decisions where moving to a bigger model would HURT (the")
    print("      smaller model already wins). The controller can learn to")
    print("      stay at the cheaper tier on those frames.")
    print("    - clip_both forces recovery ≥ 0 — the predictor never sees")
    print("      'bigger model is worse' as a target, which can over-promote")
    print("      to medium and inflate energy.")
    hr("═")


# ── Main ──

def main():
    summaries, ctrl_within, ctrl_cross = {}, {}, {}
    aggs = {"within": {}, "cross": {}}
    missing = []
    for v in VARIANTS:
        d = HERE / v
        try:
            _, summaries[v] = load_validation(d)
        except FileNotFoundError as e:
            missing.append(str(e)); continue
        try:
            ctrl_within[v] = load_controller(d, "within")
            ctrl_cross[v]  = load_controller(d, "cross")
            aggs["within"][v] = aggregate_controller(ctrl_within[v])
            aggs["cross"][v]  = aggregate_controller(ctrl_cross[v])
        except FileNotFoundError as e:
            missing.append(str(e))

    if missing:
        print("  Cannot compare — missing files:")
        for m in missing:
            print(f"    {m}")
        print("\n  Run both variants first:")
        print("    python analysis/clipping/clip_none/run_clip_none.py --gpu 0")
        print("    python analysis/clipping/clip_both/run_clip_both.py --gpu 0")
        return

    print()
    print("#" * 92)
    print("#  CLIPPING ABLATION — COMPARISON  (clip_none  vs  clip_both)")
    print("#" * 92)

    print_predictor_block(summaries)
    print_controller_block(ctrl_within, "within")
    print_aggregate_block(aggs["within"], "within")
    print_controller_block(ctrl_cross, "cross")
    print_aggregate_block(aggs["cross"], "cross")
    recommend(summaries, aggs)


if __name__ == "__main__":
    main()
