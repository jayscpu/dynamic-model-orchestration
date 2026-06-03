#!/usr/bin/env python3
"""Extract YOLO bounding boxes and per-tier match results from Bellevue videos.

Reads:  <data-dir>/<intersection>/*.mp4, auto-downloaded YOLO11 weights
Writes: one pickle per video in <out-dir> (areas + hit booleans per frame)
"""

import argparse
import multiprocessing as mp
import os
import pickle
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

# ── Config ──
INTERSECTIONS = [
    "Bellevue_116th_NE12th",
    "Bellevue_150th_Eastgate",
    "Bellevue_150th_Newport",
    "Bellevue_150th_SE38th",
    "Bellevue_Bellevue_NE8th",
]

CONF = 0.25
IOU_NMS = 0.7
CLASSES = [2, 3, 5, 7]
MATCH_IOU = 0.5
FRAME_SKIP = 15
WEIGHTS = {
    "x":      "yolo11x.pt",
    "nano":   "yolo11n.pt",
    "small":  "yolo11s.pt",
    "medium": "yolo11m.pt",
}
IMGSZ = {"x": 1280, "nano": 640, "small": 640, "medium": 640}


# ── Matching ──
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


def match_detections(ref_boxes, det_boxes):
    """Bool array: which ref boxes are matched by any det box (class-agnostic)."""
    if len(ref_boxes) == 0:
        return np.array([], dtype=bool)
    if len(det_boxes) == 0:
        return np.zeros(len(ref_boxes), dtype=bool)
    iou = box_iou(ref_boxes, det_boxes)
    return (iou >= MATCH_IOU).any(axis=1)


def match_detections_ca(ref_boxes, ref_cls, det_boxes, det_cls):
    """Class-aware matching: IoU >= threshold AND same class."""
    if len(ref_boxes) == 0:
        return np.array([], dtype=bool)
    if len(det_boxes) == 0:
        return np.zeros(len(ref_boxes), dtype=bool)
    iou = box_iou(ref_boxes, det_boxes)
    cls_match = ref_cls[:, None] == det_cls[None, :]
    return ((iou >= MATCH_IOU) & cls_match).any(axis=1)


# ── Checkpoint validation ──
def is_valid_checkpoint(path):
    """Check if a pickle file exists AND is loadable (not corrupt)."""
    if not path.exists():
        return False
    try:
        with open(path, "rb") as f:
            d = pickle.load(f)
        return isinstance(d, dict) and "frames" in d and d["n_frames"] > 0
    except Exception:
        path.unlink(missing_ok=True)
        return False


# ── Per-video processing ──
def process_video(video_path, intersection, gpu_id, out_dir, models):
    """Run all 4 YOLO tiers on one video, match, save compact results."""
    vname = Path(video_path).stem
    out_file = out_dir / f"{intersection}__{vname}.pkl"

    if is_valid_checkpoint(out_file):
        print(f"  [GPU {gpu_id}] SKIP {intersection}/{vname}", flush=True)
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [GPU {gpu_id}] ERROR: cannot open {video_path}", flush=True)
        return

    results = []
    raw_idx = 0
    frame_idx = 0
    n_errors = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if raw_idx % FRAME_SKIP == 0:
            if frame.shape[:2] != (720, 1280):
                frame = cv2.resize(frame, (1280, 720))

            try:
                boxes = {}
                cls_ids = {}
                for tag in ["x", "nano", "small", "medium"]:
                    r = models[tag].predict(
                        frame, imgsz=IMGSZ[tag], conf=CONF, iou=IOU_NMS,
                        classes=CLASSES, verbose=False, device=gpu_id
                    )[0]
                    boxes[tag] = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                    cls_ids[tag] = r.boxes.cls.cpu().numpy().astype(np.int32)

                ref = boxes["x"]
                ref_cls = cls_ids["x"]
                if len(ref) == 0:
                    results.append({
                        "frame_idx": frame_idx,
                        "ref_areas": np.array([], dtype=np.float32),
                        "ref_cls":   np.array([], dtype=np.int32),
                        "hit_nano":   np.array([], dtype=bool),
                        "hit_small":  np.array([], dtype=bool),
                        "hit_medium": np.array([], dtype=bool),
                        "hit_nano_ca":   np.array([], dtype=bool),
                        "hit_small_ca":  np.array([], dtype=bool),
                        "hit_medium_ca": np.array([], dtype=bool),
                    })
                else:
                    areas = (ref[:, 2] - ref[:, 0]) * (ref[:, 3] - ref[:, 1])
                    results.append({
                        "frame_idx": frame_idx,
                        "ref_areas": areas.astype(np.float32),
                        "ref_cls":   ref_cls,
                        "hit_nano":   match_detections(ref, boxes["nano"]),
                        "hit_small":  match_detections(ref, boxes["small"]),
                        "hit_medium": match_detections(ref, boxes["medium"]),
                        "hit_nano_ca":   match_detections_ca(ref, ref_cls,
                                            boxes["nano"], cls_ids["nano"]),
                        "hit_small_ca":  match_detections_ca(ref, ref_cls,
                                            boxes["small"], cls_ids["small"]),
                        "hit_medium_ca": match_detections_ca(ref, ref_cls,
                                            boxes["medium"], cls_ids["medium"]),
                    })

            except Exception as e:
                n_errors += 1
                print(f"  [GPU {gpu_id}] WARN: frame {frame_idx} of "
                      f"{intersection}/{vname} failed: {e}", flush=True)
                results.append({
                    "frame_idx": frame_idx,
                    "ref_areas": np.array([], dtype=np.float32),
                    "ref_cls":   np.array([], dtype=np.int32),
                    "hit_nano":   np.array([], dtype=bool),
                    "hit_small":  np.array([], dtype=bool),
                    "hit_medium": np.array([], dtype=bool),
                    "hit_nano_ca":   np.array([], dtype=bool),
                    "hit_small_ca":  np.array([], dtype=bool),
                    "hit_medium_ca": np.array([], dtype=bool),
                })

            frame_idx += 1
            if frame_idx % 500 == 0:
                elapsed = time.time() - t0
                fps = frame_idx / elapsed
                print(f"  [GPU {gpu_id}] {intersection}/{vname}: "
                      f"{frame_idx} frames  ({fps:.1f} fps, {elapsed:.0f}s)",
                      flush=True)

        raw_idx += 1

    cap.release()

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=out_dir, suffix=".pkl.tmp")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            pickle.dump({
                "intersection": intersection,
                "video": vname,
                "n_frames": frame_idx,
                "n_errors": n_errors,
                "frames": results,
            }, f)
        os.replace(tmp_path, out_file)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    elapsed = time.time() - t0
    fps = frame_idx / max(elapsed, 1)
    err_msg = f", {n_errors} errors" if n_errors else ""
    print(f"  [GPU {gpu_id}] DONE {intersection}/{vname}: "
          f"{frame_idx} frames in {elapsed:.0f}s ({fps:.1f} fps{err_msg})", flush=True)


# ── GPU worker ──
def gpu_worker(gpu_id, video_list, out_dir):
    """One process per GPU: load models once, process assigned videos."""
    from ultralytics import YOLO

    print(f"[GPU {gpu_id}] Loading 4 YOLO models...", flush=True)
    models = {}
    for tag, wt in WEIGHTS.items():
        models[tag] = YOLO(wt)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for tag in models:
        models[tag].predict(
            dummy, imgsz=IMGSZ[tag], conf=CONF, iou=IOU_NMS,
            classes=CLASSES, verbose=False, device=gpu_id
        )
    print(f"[GPU {gpu_id}] Ready — {len(video_list)} videos assigned", flush=True)

    for intersection, vpath in video_list:
        process_video(vpath, intersection, gpu_id, out_dir, models)

    print(f"[GPU {gpu_id}] Finished all videos.", flush=True)


# ── Main ──
def main():
    parser = argparse.ArgumentParser(description="Extract YOLO boxes from Bellevue videos")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Root dir containing intersection folders with .mp4 files")
    parser.add_argument("--out-dir", type=str, default="./box_results",
                        help="Output directory for per-video pickles")
    parser.add_argument("--n-gpus", type=int, default=4,
                        help="Number of GPUs to use")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_gpus = args.n_gpus

    all_videos = []
    for inter in INTERSECTIONS:
        vdir = data_dir / inter
        if not vdir.exists():
            print(f"WARNING: {vdir} not found, skipping")
            continue
        vids = sorted(vdir.glob("*.mp4"))
        print(f"  {inter}: {len(vids)} videos")
        for vp in vids:
            all_videos.append((inter, str(vp)))

    print(f"\nTotal: {len(all_videos)} videos across {n_gpus} GPUs")

    assignments = [[] for _ in range(n_gpus)]
    for i, v in enumerate(all_videos):
        assignments[i % n_gpus].append(v)
    for g in range(n_gpus):
        print(f"  GPU {g}: {len(assignments[g])} videos")

    mp.set_start_method("spawn", force=True)
    processes = []
    for gpu_id in range(n_gpus):
        if not assignments[gpu_id]:
            continue
        p = mp.Process(target=gpu_worker,
                       args=(gpu_id, assignments[gpu_id], out_dir))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

    pkl_files = list(out_dir.glob("*.pkl"))
    total_frames = 0
    for pf in pkl_files:
        with open(pf, "rb") as f:
            d = pickle.load(f)
            total_frames += d["n_frames"]
    print(f"\n{'='*60}")
    print(f"DONE: {len(pkl_files)} videos, {total_frames:,} frames total")
    print(f"Results in: {out_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
