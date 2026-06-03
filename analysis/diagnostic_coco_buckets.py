#!/usr/bin/env python3
"""Bucket reference boxes by COCO area and report per-bucket detector miss/recovery rates.

Reads:  results/bellevue_size_filter_boxes.pkl
Writes: stdout report; results/coco_bucket_diagnostic.txt
"""
import pickle
from pathlib import Path
import numpy as np

HERE   = Path(__file__).resolve().parent
PKL    = HERE / "results" / "bellevue_size_filter_boxes.pkl"
OUT    = HERE / "results" / "coco_bucket_diagnostic.txt"

S_MAX     = 32 ** 2
M_MAX     = 96 ** 2
MATCH_IOU = 0.5


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aA = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bA = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aA[:, None] + bA[None, :] - inter + 1e-10)


def areas(boxes):
    if len(boxes) == 0:
        return np.array([])
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def matched_flags(ref, det):
    if len(ref) == 0:
        return np.zeros(0, dtype=bool)
    if len(det) == 0:
        return np.zeros(len(ref), dtype=bool)
    iou = box_iou(ref, det)
    return (iou >= MATCH_IOU).any(axis=1)


def main():
    with open(PKL, "rb") as f:
        data = pickle.load(f)
    n_frames = len(data["x"])

    bucket_names = ["small (<32²)", "medium (32²–96²)", "large (≥96²)"]
    total_ref = [0, 0, 0]
    miss = {"nano": [0, 0, 0], "small": [0, 0, 0], "medium": [0, 0, 0]}
    per_frame = [[], [], []]

    for i in range(n_frames):
        ref = np.asarray(data["x"][i],      dtype=np.float32)
        n   = np.asarray(data["nano"][i],   dtype=np.float32)
        s   = np.asarray(data["small"][i],  dtype=np.float32)
        m   = np.asarray(data["medium"][i], dtype=np.float32)

        if len(ref) == 0:
            continue

        ar = areas(ref)
        bucket = np.where(ar < S_MAX, 0, np.where(ar < M_MAX, 1, 2))

        mn = matched_flags(ref, n)
        ms = matched_flags(ref, s)
        mm = matched_flags(ref, m)

        for b in range(3):
            mask = bucket == b
            n_in = int(mask.sum())
            if n_in == 0:
                continue
            miss_n = int((~mn[mask]).sum())
            miss_s = int((~ms[mask]).sum())
            miss_m = int((~mm[mask]).sum())
            total_ref[b]      += n_in
            miss["nano"][b]   += miss_n
            miss["small"][b]  += miss_s
            miss["medium"][b] += miss_m
            per_frame[b].append((n_in, miss_n, miss_s, miss_m))

    lines = []
    lines.append("COCO SIZE-BUCKET DIAGNOSTIC")
    lines.append(f"  source : {PKL.name}")
    lines.append(f"  frames : {n_frames}")
    lines.append(f"  match  : IoU >= {MATCH_IOU}")
    lines.append(f"  buckets: S < {S_MAX}, M < {M_MAX}, L >= {M_MAX}  (area px^2)")
    lines.append("")

    total_boxes = sum(total_ref)
    lines.append("=== Reference-box distribution by COCO bucket ===")
    for b, name in enumerate(bucket_names):
        pct = 100 * total_ref[b] / total_boxes if total_boxes else 0
        lines.append(f"  {name:<24s} {total_ref[b]:>5d}  ({pct:5.1f}%)")
    lines.append(f"  {'total':<24s} {total_boxes:>5d}")
    lines.append("")

    lines.append("=== Global (pooled across frames) ===")
    lines.append(f"  {'bucket':<24s}{'n_ref':>7s}  "
                 f"{'miss_n':>7s} {'miss_s':>7s} {'miss_m':>7s}  "
                 f"{'rec_ns':>8s} {'rec_sm':>8s}")
    for b, name in enumerate(bucket_names):
        if total_ref[b] == 0:
            lines.append(f"  {name:<24s}{0:>7d}   --      --      --       --       --")
            continue
        rn = miss["nano"][b]   / total_ref[b]
        rs = miss["small"][b]  / total_ref[b]
        rm = miss["medium"][b] / total_ref[b]
        lines.append(f"  {name:<24s}{total_ref[b]:>7d}  "
                     f"{rn:>7.3f} {rs:>7.3f} {rm:>7.3f}  "
                     f"{rn-rs:>+8.3f} {rs-rm:>+8.3f}")
    lines.append("")

    lines.append("=== Per-frame recovery_sm (matches LSTM target signal) ===")
    lines.append(f"  {'bucket':<24s}{'frames':>7s}  "
                 f"{'µ rec_sm':>10s} {'σ rec_sm':>10s}  "
                 f"{'<0':>6s} {'>0.05':>7s}")
    for b, name in enumerate(bucket_names):
        rows = per_frame[b]
        if not rows:
            lines.append(f"  {name:<24s}{0:>7d}   --         --         --     --")
            continue
        rec_sm = np.array([(r[2] - r[3]) / r[0] for r in rows])
        lines.append(f"  {name:<24s}{len(rows):>7d}  "
                     f"{rec_sm.mean():>+10.3f} {rec_sm.std():>10.3f}  "
                     f"{(rec_sm<0).mean()*100:>5.1f}% "
                     f"{(rec_sm>0.05).mean()*100:>6.1f}%")
    lines.append("")

    lines.append("=== Verdict ===")
    if total_ref[1] > 0 and total_ref[0] > 0:
        small_rec  = (miss["small"][0] - miss["medium"][0]) / total_ref[0]
        medium_rec = (miss["small"][1] - miss["medium"][1]) / total_ref[1]
        large_rec  = ((miss["small"][2] - miss["medium"][2]) / total_ref[2]
                      if total_ref[2] else 0.0)
        lines.append(f"  pooled recovery_sm  small : {small_rec:+.3f}")
        lines.append(f"  pooled recovery_sm  medium: {medium_rec:+.3f}")
        lines.append(f"  pooled recovery_sm  large : {large_rec:+.3f}")
        lines.append("")
        if abs(small_rec) < 0.03 and medium_rec > 0.10:
            lines.append("  -> HYPOTHESIS SUPPORTED")
            lines.append("     Small bucket has no s->m gap, medium bucket has a real gap.")
            lines.append("     Proceed: retrain LSTM on COCO-medium-only targets.")
        elif medium_rec > 0.05 and medium_rec > small_rec + 0.03:
            lines.append("  -> HYPOTHESIS WEAKLY SUPPORTED")
            lines.append("     Medium gap exists but small bucket also has signal.")
            lines.append("     Consider union of S+M, not medium-only.")
        else:
            lines.append("  -> HYPOTHESIS NOT SUPPORTED on this 200-frame sample.")
            lines.append("     The s->m gap is not concentrated in any one bucket.")
            lines.append("     Rethink target reconstruction before spending on retraining.")

    text = "\n".join(lines)
    print(text)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
