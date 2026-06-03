#!/usr/bin/env python3
"""Re-rank feature-subset sizes under 11 scoring criteria to test k=40 robustness.

Reads:  results/filtered_k40/subset_sweep.tsv (--sweep)
Writes: stdout table; optional text file (--save)
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_SWEEP = HERE.parent.parent / "results" / "filtered_k40" / "subset_sweep.tsv"


def load_sweep(path):
    df = pd.read_csv(path, sep="\t")
    required = [
        "k",
        "within_r_miss_rate_nano",
        "within_r_recovery_nano_to_small",
        "within_r_recovery_small_to_medium",
        "cross_r_miss_rate_nano",
        "cross_r_recovery_nano_to_small",
        "cross_r_recovery_small_to_medium",
    ]
    for col in required:
        assert col in df.columns, f"Missing column: {col}"
    return df


def build_criteria(df):
    """Return {name: Series} for each candidate criterion."""
    w_nano = df["within_r_miss_rate_nano"]
    w_ns   = df["within_r_recovery_nano_to_small"]
    w_sm   = df["within_r_recovery_small_to_medium"]
    c_nano = df["cross_r_miss_rate_nano"]
    c_ns   = df["cross_r_recovery_nano_to_small"]
    c_sm   = df["cross_r_recovery_small_to_medium"]

    return {
        "A: original (w_ns+w_sm+c_nano)":        w_ns + w_sm + c_nano,
        "B: old (w_ns+c_nano)":                  w_ns + c_nano,
        "C: cross_ns + cross_sm":                c_ns + c_sm,
        "D: cross_ns + cross_sm + cross_nano":   c_ns + c_sm + c_nano,
        "E: cross_ns + cross_sm + 0.5*c_nano":   c_ns + c_sm + 0.5 * c_nano,
        "F: all 6 (w+c for all 3)":              w_ns + w_sm + w_nano + c_ns + c_sm + c_nano,
        "G: w+c recovery only":                  w_ns + w_sm + c_ns + c_sm,
        "H: 0.5*w_rec + 1.0*c_all":             0.5 * (w_ns + w_sm) + c_ns + c_sm + c_nano,
        "I: cross_nano only":                    c_nano,
        "J: cross_ns only":                      c_ns,
        "K: cross_sm only":                      c_sm,
    }


def analyse(df, criteria):
    """Print and return the full robustness analysis."""
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    # ── Table 1 ──
    p(f"{'Criterion':<40s}  {'Best k':>6s}  {'Score':>8s}  "
      f"{'k=40 rank':>9s}  {'Gap to #1':>9s}")
    p("=" * 80)

    winners = {}
    for name, scores in criteria.items():
        best_idx = scores.idxmax()
        best_k = int(df.loc[best_idx, "k"])
        best_score = float(scores.iloc[best_idx])

        k40_score = float(scores[df["k"] == 40].values[0])
        rank = int((scores > k40_score).sum() + 1)
        gap = best_score - k40_score

        p(f"{name:<40s}  {best_k:>6d}  {best_score:>8.4f}  "
          f"{rank:>9d}  {gap:>+9.4f}")

        winners[best_k] = winners.get(best_k, 0) + 1

    # ── Table 2 ──
    p()
    p("How often each k wins across all criteria:")
    for k in sorted(winners.keys()):
        bar = "#" * winners[k]
        p(f"  k={k:2d}:  {winners[k]:2d}/{len(criteria)}  {bar}")

    # ── Table 3 ──
    p()
    p("Is k=40 in the top 3 for every criterion?")
    all_top3 = True
    for name, scores in criteria.items():
        top3_ks = df.loc[scores.nlargest(3).index, "k"].astype(int).tolist()
        in_top3 = 40 in top3_ks
        if not in_top3:
            all_top3 = False
        marker = "Y" if in_top3 else "N"
        p(f"  [{marker}]  {name:<40s}  top3: k={top3_ks}")

    # ── Summary ──
    n_wins = winners.get(40, 0)
    p()
    p(f"SUMMARY: k=40 wins {n_wins}/{len(criteria)} criteria, "
      f"always in top 3: {'yes' if all_top3 else 'NO'}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Test k=40 robustness across 11 selection criteria")
    parser.add_argument("--sweep", type=Path, default=DEFAULT_SWEEP,
                        help="Path to subset_sweep.tsv")
    parser.add_argument("--save", type=Path, default=None,
                        help="Save output to file (default: print only)")
    args = parser.parse_args()

    df = load_sweep(args.sweep)
    criteria = build_criteria(df)
    output = analyse(df, criteria)

    if args.save:
        args.save.write_text(output + "\n")
        print(f"\nSaved to {args.save}")


if __name__ == "__main__":
    main()
