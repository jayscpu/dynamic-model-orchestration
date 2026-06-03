#!/usr/bin/env python3
"""Sweep the controller quality-weight W over native-1fps CROSS folds at 30 fpd.

Reads:  LOO_CV/native_fold_*/ cross predictions ($ECHO_LOO_DIR), 05_controller.py
Writes: W_SWEEP/w_sweep_measured_30fpd.{md,csv},
        W_SWEEP/MEASURED_30FPD/ per-fold controller outputs
"""
import os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent / "pipeline"
CHEAP = Path(os.environ.get("ECHO_CHEAP_DIR", HERE))
LOO = Path(os.environ.get("ECHO_LOO_DIR", CHEAP / "LOO_CV"))
OUT = CHEAP / "W_SWEEP"
CONTROLLER = HERE.parent / "pipeline" / "05_controller.py"
MEAS = OUT / "MEASURED_30FPD"

# ── measured energy constants ──
FEAT_MJ_PER_FRAME = 480.0
MEDIUM_MJ_PER_INFERENCE = 369.5
FRAMES_PER_DECISION = 30
FEAT_FRAC = FEAT_MJ_PER_FRAME / (MEDIUM_MJ_PER_INFERENCE * FRAMES_PER_DECISION) * 100
FEAT_FRAC_15 = FEAT_MJ_PER_FRAME / (MEDIUM_MJ_PER_INFERENCE * 15) * 100

W_VALUES = [0.5, 0.75, 1.0, 1.5]
FOLDS = ["Bellevue_116th_NE12th", "Bellevue_150th_Eastgate", "Bellevue_150th_Newport",
         "Bellevue_150th_SE38th", "Bellevue_Bellevue_NE8th"]
ALL_MEDIUM_FOLD = "150th_Eastgate"
NEG_R_FOLD = "NE8th"
HARD_FOLDS = ["NE8th", "150th_SE38th"]


def run_06(pred_dir, w, res_dir):
    res_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(ECHO_PRED_DIR=str(pred_dir), ECHO_SPLIT="cross",
               ECHO_RESULTS_DIR=str(res_dir), ECHO_QUALITY_WEIGHT=str(w))
    subprocess.run([sys.executable, str(CONTROLLER)], cwd=str(CONTROLLER.parent),
                   env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c = pd.read_csv(res_dir / "sweep_train_test_cross.csv")
    echo = c[c.controller == "min_gain_tuned"].iloc[0]
    am = c[c.controller == "always_medium"].iloc[0]
    return echo, am


def eval_W(w):
    rows = []
    for held in FOLDS:
        fd = LOO / f"native_fold_{held}"
        echo, am = run_06(fd, w, MEAS / f"W{w}" / f"fold_{held}")
        yolo = (1 - echo.energy_total_j / am.energy_total_j) * 100
        added = echo.mean_miss - am.mean_miss
        sysv = yolo - FEAT_FRAC
        rows.append(dict(
            W=w, fold=held.replace("Bellevue_", ""),
            mg_ns=echo.tuned_mg_ns, mg_sm=echo.tuned_mg_sm,
            echo_miss=echo.mean_miss, am_miss=am.mean_miss, added_miss=added,
            yolo_sav=yolo, n=int(round(echo.pct_nano)), s=int(round(echo.pct_small)),
            m=int(round(echo.pct_medium)), sys_sav=sysv,
            win="WIN" if sysv > 0 else "LOSE"))
    return pd.DataFrame(rows)


def load_15fpd(w):
    """Load prior 15-fpd measured per-fold results for comparison."""
    p = OUT / "w_sweep_measured_all.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return d[d.W == w]


def main():
    MEAS.mkdir(parents=True, exist_ok=True)
    per_W = {w: eval_W(w) for w in W_VALUES}
    prev_W = {w: load_15fpd(w) for w in W_VALUES}

    L = []
    L.append("# W-sweep — native-1fps CROSS (LOO), MEASURED Jetson energy, "
             "FRAMES_PER_DECISION=30, no retrain\n")
    L.append("On-device cadence: features @1fps, YOLO every frame @30fps = **30 YOLO "
             "inferences per decision** (FRAMES_PER_DECISION=30, was 15). 5-fold LOO cross, "
             "3 seeds averaged, per-intersection 60/40 tuning. Measured Jetson energy "
             "(25 W, unpinned, total-board): PER_INFERENCE_MJ = {0:198.3, 1:254.8, 2:369.5}.\n")
    L.append("FRAMES_PER_DECISION is a common per-tier multiplier → it cancels in the energy "
             "ratio (YOLO_sav) and in the tuning score, so tuned thresholds, ECHO miss, "
             "added_miss, YOLO_sav% and tier mix are identical to the 15-fpd measured run. "
             "Only the cheap-feature fraction changes (features 1/decision; always-medium runs "
             "FRAMES_PER_DECISION YOLO inferences/decision):\n")
    L.append(f"> FEAT_FRAC = 480 / (369.5 × 30) = **{FEAT_FRAC:.2f}%**  (was 480/(369.5×15) = "
             f"**{FEAT_FRAC_15:.2f}%**).\n")
    L.append("Features run ONLY on ECHO; always-medium = YOLO-only. "
             "system_sav% = YOLO_sav% − FEAT_FRAC. added_miss = ECHO miss − always-medium miss "
             "(energy always paired with its quality cost).\n")

    # ── Per-W per-fold and aggregate ──
    for w in W_VALUES:
        df = per_W[w]
        nwin = int((df.win == "WIN").sum())
        L.append(f"## W = {w}\n")
        L.append("| fold | (mg_ns,mg_sm) | ECHO_miss | AM_miss | added_miss | "
                 "YOLO_sav% | mix n/s/m | sys_sav% | result |")
        L.append("|" + "---|" * 9)
        for _, r in df.iterrows():
            L.append(f"| {r['fold']} | ({r['mg_ns']:.3f},{r['mg_sm']:.3f}) | "
                     f"{r['echo_miss']:.3f} | {r['am_miss']:.3f} | {r['added_miss']:+.3f} | "
                     f"{r['yolo_sav']:+.1f}% | {r['n']}/{r['s']}/{r['m']} | "
                     f"{r['sys_sav']:+.1f}% | **{r['win']}** |")
        strat_em = df[df.fold != ALL_MEDIUM_FOLD]
        strat_nr = df[df.fold != NEG_R_FOLD]
        L.append(f"\n**Aggregate (W={w}):** "
                 f"mean YOLO_sav {df.yolo_sav.mean():+.1f}% · "
                 f"mean added_miss {df.added_miss.mean():+.4f} · "
                 f"mean ABS ECHO miss {df.echo_miss.mean():.4f} · "
                 f"mean sys_sav {df.sys_sav.mean():+.1f}% · WIN {nwin}/5")
        L.append(f"- stratified (excl. {ALL_MEDIUM_FOLD}, all-medium): "
                 f"mean sys_sav {strat_em.sys_sav.mean():+.1f}% · "
                 f"mean added_miss {strat_em.added_miss.mean():+.4f} · "
                 f"mean ABS ECHO miss {strat_em.echo_miss.mean():.4f}")
        L.append(f"- stratified (excl. {NEG_R_FOLD}, negative cross-r): "
                 f"mean sys_sav {strat_nr.sys_sav.mean():+.1f}% · "
                 f"mean added_miss {strat_nr.added_miss.mean():+.4f} · "
                 f"mean ABS ECHO miss {strat_nr.echo_miss.mean():.4f}\n")

    # ── Summary table ──
    L.append("## Summary — measured, FRAMES_PER_DECISION=30\n")
    L.append("| W | mean sys_sav% | mean added_miss | #WIN/5 |")
    L.append("|---|---|---|---|")
    for w in W_VALUES:
        df = per_W[w]
        L.append(f"| {w} | {df.sys_sav.mean():+.1f}% | {df.added_miss.mean():+.4f} | "
                 f"{int((df.win=='WIN').sum())}/5 |")

    # ── Side-by-side ──
    L.append(f"\n## Side-by-side — FRAMES_PER_DECISION=15 (feat {FEAT_FRAC_15:.2f}%) vs "
             f"=30 (feat {FEAT_FRAC:.2f}%)\n")
    L.append("Same YOLO_sav% (cadence cancels in the ratio); only the feature toll differs "
             f"(−{FEAT_FRAC_15:.2f} vs −{FEAT_FRAC:.2f} pp → +{FEAT_FRAC_15-FEAT_FRAC:.2f} pp "
             "system saving at 30 fpd).\n")
    L.append("| W | YOLO_sav% | sys_sav% (15 fpd) | sys_sav% (30 fpd) | #WIN 15 | #WIN 30 |")
    L.append("|---|---|---|---|---|---|")
    for w in W_VALUES:
        new = per_W[w]
        prev = prev_W[w]
        s15 = prev.sys_sav.mean() if prev is not None else float("nan")
        w15 = int((prev.win == "WIN").sum()) if prev is not None else -1
        L.append(f"| {w} | {new.yolo_sav.mean():+.1f}% | {s15:+.1f}% | {new.sys_sav.mean():+.1f}% | "
                 f"{w15}/5 | {int((new.win=='WIN').sum())}/5 |")

    # ── Hard-site quality tracking ──
    L.append("\n## Hard sites — ECHO miss as W rises\n")
    L.append("| W | " + " | ".join(f"{f} ECHO_miss (added)" for f in HARD_FOLDS) + " |")
    L.append("|---|" + "---|" * len(HARD_FOLDS))
    for w in W_VALUES:
        df = per_W[w].set_index("fold")
        cells = [f"{df.loc[f]['echo_miss']:.3f} ({df.loc[f]['added_miss']:+.3f})" for f in HARD_FOLDS]
        L.append(f"| {w} | " + " | ".join(cells) + " |")

    out = "\n".join(L)
    print(out)
    (OUT / "w_sweep_measured_30fpd.md").write_text(out + "\n")
    all_df = pd.concat([per_W[w] for w in W_VALUES], ignore_index=True)
    all_df.to_csv(OUT / "w_sweep_measured_30fpd.csv", index=False)
    print(f"\nSaved: {OUT/'w_sweep_measured_30fpd.md'}")
    print(f"Saved: {OUT/'w_sweep_measured_30fpd.csv'}")


if __name__ == "__main__":
    main()
