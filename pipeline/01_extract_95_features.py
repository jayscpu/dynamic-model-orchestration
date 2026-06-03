#!/usr/bin/env python3
"""Extract 30 per-frame features from intersection videos and merge them with the baseline 65.

Reads:  $ECHO_DATA_DIR/<intersection>/*.mp4, $ECHO_DET_DIR/pod_detections_*.csv, $ECHO_ORIG_CSV
Writes: $ECHO_OUTPUT_DIR/features_30_*.csv, pod_new_30_features.csv, pod_features_merged_95.csv
"""

import os
import sys
import time
import glob
import subprocess
import datetime
from pathlib import Path
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# ── Feature name definitions ──

SPATIAL_65 = [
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
]

NEW_FEATURES = [
    "optical_flow_magnitude_mean", "optical_flow_magnitude_std",
    "optical_flow_direction_entropy",
    "ssim_vs_prev",
    "det_confidence_mean",
    "det_spatial_dispersion",
    "det_small_object_ratio",
    "det_count_nano",
    "det_count_small",
    "det_confidence_small",
]

ALL_FEATURES = SPATIAL_65 + NEW_FEATURES

DELTA_BASE_FEATURES = [
    "foreground_blob_count", "foreground_pixel_ratio", "motion_pixel_ratio",
    "temporal_diff_mean", "optical_flow_magnitude_mean", "edge_density_coarse",
    "image_entropy", "mean_brightness",
]
DELTA_FEATURES = [f"delta5_{f}" for f in DELTA_BASE_FEATURES] + \
                 [f"delta10_{f}" for f in DELTA_BASE_FEATURES]

TOP_35_SPEARMAN = [
    "glcm_entropy", "image_entropy", "glcm_energy", "brightness_std",
    "rms_contrast", "glcm_contrast", "mscn_v_pair_mean",
    "gabor_nyquist_energy", "foreground_edge_density", "edge_density_coarse",
    "foreground_pixel_ratio", "edge_fine_coarse_ratio", "fast_keypoints_half",
    "shadow_pixel_ratio", "glcm_homogeneity", "gradient_magnitude_std",
    "spatial_frequency", "foreground_blob_count", "mid_gradient_std",
    "downsample_info_loss", "downsample_ssim", "mscn_mean",
    "motion_pixel_ratio", "mid_high_freq_energy", "fft_critical_band_ratio",
    "temporal_diff_mean", "mscn_skewness", "temporal_diff_std",
    "keypoint_loss_ratio", "saturation_std", "ratio_top_bot_gradient_std",
    "bot_gradient_std", "dark_channel_mean", "colorfulness", "mscn_h_pair_std",
]

# ── Paths ──
HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("ECHO_DATA_DIR", HERE / "data"))
DET_DIR = Path(os.environ.get("ECHO_DET_DIR", HERE / "detections"))
OUTPUT_DIR = Path(os.environ.get("ECHO_OUTPUT_DIR", HERE / "new_features"))
FRAMES_DIR = OUTPUT_DIR / "frames"

INTERSECTIONS = [
    "Bellevue_116th_NE12th",
    "Bellevue_150th_Eastgate",
    "Bellevue_150th_Newport",
    "Bellevue_150th_SE38th",
    "Bellevue_Bellevue_NE8th",
]

TOTAL_PX = 1280 * 720

FEATURE_COLS = [
    "blob_small_fraction", "blob_large_fraction", "blob_size_cv",
    "blob_compactness_mean", "blob_compactness_std",
    "blob_aspect_ratio_mean", "blob_aspect_ratio_std",
    "blob_nn_dist_mean", "blob_nn_dist_std", "blob_overlap_count",
    "fg_spatial_entropy", "fg_center_of_mass_y", "fg_center_of_mass_x",
    "fg_quadrant_imbalance", "fg_perimeter_ratio",
    "motion_spatial_entropy", "motion_concentration",
    "motion_vertical_bias", "temporal_diff_skewness", "temporal_diff_kurtosis",
    "contour_count", "contour_small_fraction", "contour_large_fraction",
    "contour_closed_ratio", "contour_hierarchy_depth",
    "spectral_centroid", "spectral_rolloff_85", "band_energy_fine_over_coarse",
    "subband_entropy", "feature_congestion",
]

# ── Precompute Gabor kernels ──
def build_gabor_kernels():
    kernels = []
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    for theta in angles:
        k1 = cv2.getGaborKernel((21,21), 3.0, theta, 10, 0.5)
        k2 = cv2.getGaborKernel((11,11), 1.5, theta, 5, 0.5)
        kernels.append(k1)
        kernels.append(k2)
    return kernels

GABOR_KERNELS = build_gabor_kernels()

# ── Feature extraction (per-frame) ──

def extract_30_features(bgr, gray, fg_clean, n_labels, labels, stats, centroids,
                        edges, temporal_diff, has_prev, gabor_kernels):
    feats = {}

    if n_labels > 1:
        areas_all = stats[1:, cv2.CC_STAT_AREA]
        valid_mask = (areas_all >= 200) & (areas_all < 0.3 * TOTAL_PX)
        n_valid = int(valid_mask.sum())
    else:
        n_valid = 0

    if n_valid == 0:
        for k in FEATURE_COLS[:10]:
            feats[k] = 0.0
    else:
        valid_areas = areas_all[valid_mask]
        valid_labels = np.where(valid_mask)[0] + 1
        valid_cents = centroids[1:][valid_mask]

        feats["blob_small_fraction"] = float(np.sum(valid_areas < 500) / n_valid)
        feats["blob_large_fraction"] = float(np.sum(valid_areas > 5000) / n_valid)

        feats["blob_size_cv"] = float(np.std(valid_areas) / (np.mean(valid_areas) + 1e-8))

        if n_valid > 200:
            idx_sub = np.random.choice(n_valid, 200, replace=False)
        else:
            idx_sub = np.arange(n_valid)

        compactness_vals = []
        for ii in idx_sub:
            lab = valid_labels[ii]
            blob_mask = (labels == lab).astype(np.uint8)
            contours_i, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours_i:
                peri = cv2.arcLength(contours_i[0], True)
            else:
                peri = 0
            comp = 4 * np.pi * valid_areas[ii] / (peri**2 + 1e-8)
            compactness_vals.append(comp)
        compactness_vals = np.array(compactness_vals)
        feats["blob_compactness_mean"] = float(compactness_vals.mean())
        feats["blob_compactness_std"] = float(compactness_vals.std())

        ar_vals = stats[valid_labels, cv2.CC_STAT_WIDTH].astype(float) / (
            stats[valid_labels, cv2.CC_STAT_HEIGHT].astype(float) + 1e-8)
        feats["blob_aspect_ratio_mean"] = float(ar_vals.mean())
        feats["blob_aspect_ratio_std"] = float(ar_vals.std())

        if n_valid <= 1:
            feats["blob_nn_dist_mean"] = 0.0
            feats["blob_nn_dist_std"] = 0.0
        else:
            dists = cdist(valid_cents, valid_cents)
            np.fill_diagonal(dists, np.inf)
            nn_dists = dists.min(axis=1)
            feats["blob_nn_dist_mean"] = float(nn_dists.mean())
            feats["blob_nn_dist_std"] = float(nn_dists.std())

        if n_valid <= 1:
            feats["blob_overlap_count"] = 0.0
        else:
            xs = stats[valid_labels, cv2.CC_STAT_LEFT]
            ys = stats[valid_labels, cv2.CC_STAT_TOP]
            ws = stats[valid_labels, cv2.CC_STAT_WIDTH]
            hs = stats[valid_labels, cv2.CC_STAT_HEIGHT]
            overlap = 0
            for i in range(n_valid):
                for j in range(i+1, n_valid):
                    if (xs[i] < xs[j]+ws[j] and xs[j] < xs[i]+ws[i] and
                        ys[i] < ys[j]+hs[j] and ys[j] < ys[i]+hs[i]):
                        overlap += 1
            feats["blob_overlap_count"] = float(overlap)

    fg_sum = fg_clean.sum()
    if fg_sum == 0:
        feats["fg_spatial_entropy"] = 0.0
        feats["fg_center_of_mass_y"] = 0.5
        feats["fg_center_of_mass_x"] = 0.5
        feats["fg_quadrant_imbalance"] = 0.0
        feats["fg_perimeter_ratio"] = 0.0
    else:
        fractions = np.zeros(16)
        cell_h, cell_w = 180, 320
        for r in range(4):
            for c in range(4):
                cell = fg_clean[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
                fractions[r*4+c] = cell.sum() / (cell_h * cell_w)
        total_frac = fractions.sum()
        if total_frac < 1e-10:
            feats["fg_spatial_entropy"] = 0.0
        else:
            p = fractions / total_frac
            feats["fg_spatial_entropy"] = float(-np.sum(p * np.log2(p + 1e-10)))

        ys, xs = np.where(fg_clean > 0)
        feats["fg_center_of_mass_y"] = float(ys.mean() / 720)
        feats["fg_center_of_mass_x"] = float(xs.mean() / 1280)

        h2, w2 = 360, 640
        q = np.array([
            fg_clean[:h2, :w2].sum(),
            fg_clean[:h2, w2:].sum(),
            fg_clean[h2:, :w2].sum(),
            fg_clean[h2:, w2:].sum(),
        ], dtype=float) / (h2 * w2)
        feats["fg_quadrant_imbalance"] = float(q.max() - q.min())

        dilated = cv2.dilate(fg_clean, np.ones((3,3), np.uint8))
        boundary = cv2.bitwise_xor(dilated, fg_clean)
        feats["fg_perimeter_ratio"] = float(boundary.sum() / TOTAL_PX)

    if not has_prev:
        feats["motion_spatial_entropy"] = 0.0
        feats["motion_concentration"] = 1.0
        feats["motion_vertical_bias"] = 0.0
        feats["temporal_diff_skewness"] = 0.0
        feats["temporal_diff_kurtosis"] = 0.0
    else:
        td = temporal_diff
        total_motion = td.sum()

        if total_motion < 1.0:
            feats["motion_spatial_entropy"] = 0.0
            feats["motion_concentration"] = 1.0
            feats["motion_vertical_bias"] = 0.0
        else:
            cell_h, cell_w = 180, 320
            cell_sums = np.zeros(16)
            for r in range(4):
                for c in range(4):
                    cell_sums[r*4+c] = td[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w].sum()
            cs_total = cell_sums.sum()
            p = cell_sums / (cs_total + 1e-10)
            feats["motion_spatial_entropy"] = float(-np.sum(p * np.log2(p + 1e-10)))

            sorted_cs = np.sort(cell_sums)[::-1]
            cumsum = np.cumsum(sorted_cs)
            threshold = 0.8 * cs_total
            k = int(np.searchsorted(cumsum, threshold) + 1)
            feats["motion_concentration"] = float(k / 16)

            top_sum = td[:360, :].sum()
            bot_sum = td[360:, :].sum()
            feats["motion_vertical_bias"] = float((top_sum - bot_sum) / (total_motion + 1e-8))

        flat = td.ravel()
        std_val = flat.std()
        if std_val < 1e-8:
            feats["temporal_diff_skewness"] = 0.0
            feats["temporal_diff_kurtosis"] = 0.0
        else:
            m = flat.mean()
            z = (flat - m) / std_val
            n = len(z)
            feats["temporal_diff_skewness"] = float(np.mean(z**3))
            feats["temporal_diff_kurtosis"] = float(np.mean(z**4) - 3.0)

    contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    n_contours = len(contours)
    if n_contours == 0:
        feats["contour_count"] = 0.0
        feats["contour_small_fraction"] = 0.0
        feats["contour_large_fraction"] = 0.0
        feats["contour_closed_ratio"] = 0.0
        feats["contour_hierarchy_depth"] = 0.0
    else:
        feats["contour_count"] = float(n_contours)

        if n_contours > 500:
            sample_idx = np.random.choice(n_contours, 500, replace=False)
            sample_contours = [contours[i] for i in sample_idx]
        else:
            sample_contours = contours
        n_sample = len(sample_contours)

        perimeters = np.array([cv2.arcLength(c, False) for c in sample_contours])
        feats["contour_small_fraction"] = float(np.sum(perimeters < 50) / n_sample)
        feats["contour_large_fraction"] = float(np.sum(perimeters > 200) / n_sample)

        closed = 0
        for c in sample_contours:
            if len(c) >= 2:
                dx = float(c[0][0][0]) - float(c[-1][0][0])
                dy = float(c[0][0][1]) - float(c[-1][0][1])
                if dx*dx + dy*dy < 25:
                    closed += 1
        feats["contour_closed_ratio"] = float(closed / n_sample)

        h_arr = hierarchy[0]
        parents = h_arr[:, 3]
        depths = np.zeros(n_contours, dtype=np.int32)
        for i in range(n_contours):
            d = 0
            idx = i
            while parents[idx] >= 0:
                d += 1
                idx = parents[idx]
                if d > 50:
                    break
            depths[i] = d
        feats["contour_hierarchy_depth"] = float(depths.max())

    gray_small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    gray_sf = gray_small.astype(np.float64)
    f = np.fft.fft2(gray_sf)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)

    sh, sw = gray_small.shape
    cy, cx = sh // 2, sw // 2
    Y, X = np.ogrid[:sh, :sw]
    radius = np.sqrt((X - cx)**2 + (Y - cy)**2)
    max_radius = np.sqrt(cx**2 + cy**2)

    total_mag = magnitude.sum()
    if total_mag < 1e-8:
        feats["spectral_centroid"] = 0.0
        feats["spectral_rolloff_85"] = 0.0
        feats["band_energy_fine_over_coarse"] = 0.0
    else:
        feats["spectral_centroid"] = float(np.sum(radius * magnitude) / (total_mag + 1e-8) / max_radius)

        radii_flat = radius.ravel()
        mag_flat = magnitude.ravel()
        order = np.argsort(radii_flat)
        cumsum_mag = np.cumsum(mag_flat[order])
        total = cumsum_mag[-1]
        idx_85 = np.searchsorted(cumsum_mag, 0.85 * total)
        idx_85 = min(idx_85, len(order) - 1)
        feats["spectral_rolloff_85"] = float(radii_flat[order[idx_85]] / max_radius)

        band_coarse = magnitude[radius <= 0.25 * max_radius].sum()
        band_fine = magnitude[radius >= 0.75 * max_radius].sum()
        feats["band_energy_fine_over_coarse"] = float(band_fine / (band_coarse + 1e-8))

    energy_maps = []
    for kernel in gabor_kernels:
        response = cv2.filter2D(gray_sf, cv2.CV_64F, kernel)
        energy = response ** 2
        smoothed = cv2.blur(energy, (4, 4))
        energy_maps.append(smoothed)
    stack = np.stack(energy_maps, axis=-1)
    channel_sum = stack.sum(axis=-1, keepdims=True) + 1e-10
    p = stack / channel_sum
    np.clip(p, 1e-10, None, out=p)
    pixel_entropy = -np.sum(p * np.log2(p), axis=-1)
    feats["subband_entropy"] = float(pixel_entropy.mean())

    bgr_small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    lum = gray_sf
    lum_sq = cv2.blur(lum**2, (4, 4))
    lum_mean = cv2.blur(lum, (4, 4))
    lum_var = np.maximum(lum_sq - lum_mean**2, 0)

    grad = np.sqrt(cv2.Sobel(lum, cv2.CV_64F, 1, 0, ksize=3)**2 +
                   cv2.Sobel(lum, cv2.CV_64F, 0, 1, ksize=3)**2)
    grad_sq = cv2.blur(grad**2, (4, 4))
    grad_mean = cv2.blur(grad, (4, 4))
    grad_var = np.maximum(grad_sq - grad_mean**2, 0)

    hsv_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    sat = hsv_small[:, :, 1].astype(np.float64)
    sat_sq = cv2.blur(sat**2, (4, 4))
    sat_mean = cv2.blur(sat, (4, 4))
    sat_var = np.maximum(sat_sq - sat_mean**2, 0)

    congestion = np.cbrt(lum_var * grad_var * sat_var)
    feats["feature_congestion"] = float(congestion.mean())

    return feats


# ── Video worker ──

def process_one_video(args):
    intersection_name, video_path, frames_base_dir, expected_n_frames, gabor_kernels = args
    video_path = Path(video_path)
    vname = video_path.stem

    vid_frames_dir = Path(frames_base_dir) / intersection_name / vname
    vid_frames_dir.mkdir(parents=True, exist_ok=True)

    existing_frames = sorted(glob.glob(str(vid_frames_dir / "frame_*.jpg")))
    if len(existing_frames) < 1:
        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vf", "fps=2,scale=1280:720", "-q:v", "2",
            str(vid_frames_dir / "frame_%06d.jpg")
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR ffmpeg {intersection_name}/{vname}: {result.stderr[-200:]}", flush=True)
            return []
        existing_frames = sorted(glob.glob(str(vid_frames_dir / "frame_*.jpg")))

    n_actual = len(existing_frames)
    if n_actual != expected_n_frames:
        print(f"  WARNING frame count mismatch {intersection_name}/{vname}: "
              f"expected={expected_n_frames} actual={n_actual}", flush=True)

    n_use = min(n_actual, expected_n_frames)
    frame_files = existing_frames[:n_use]

    mog = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=50, detectShadows=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    prev_gray = None
    results = []

    t0 = time.time()
    for i, fpath in enumerate(frame_files):
        bgr = cv2.imread(fpath)
        if bgr is None:
            row = {"sequence": intersection_name, "video": vname, "frame_index": i}
            for k in FEATURE_COLS:
                row[k] = 0.0
            results.append(row)
            continue

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        fg_mask = mog.apply(bgr)
        fg_binary = (fg_mask == 255).astype(np.uint8)
        fg_clean = cv2.morphologyEx(fg_binary, cv2.MORPH_CLOSE, kernel)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, kernel)

        n_labels, labels_map, stats, centroids_cc = cv2.connectedComponentsWithStats(
            fg_clean, connectivity=8)

        edges = cv2.Canny(gray, 50, 150)

        if prev_gray is not None:
            temporal_diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
            has_prev = True
        else:
            temporal_diff = np.zeros_like(gray, dtype=np.float32)
            has_prev = False

        feats = extract_30_features(
            bgr, gray, fg_clean, n_labels, labels_map, stats, centroids_cc,
            edges, temporal_diff, has_prev, gabor_kernels)

        feats["sequence"] = intersection_name
        feats["video"] = vname
        feats["frame_index"] = i
        results.append(feats)

        prev_gray = gray

    elapsed = time.time() - t0
    fps = n_use / elapsed if elapsed > 0 else 0
    print(f"  {intersection_name}/{vname}: {n_use} frames in {elapsed:.1f}s ({fps:.1f} fps)", flush=True)
    return results


# ── Main ──

def main():
    t_start = time.time()

    print("Loading detection CSVs...", flush=True)
    ref = {}
    total_frames = 0
    for inter in INTERSECTIONS:
        det_path = DET_DIR / f"pod_detections_{inter}.csv"
        df = pd.read_csv(det_path)
        for video, grp in df.groupby("video"):
            fids = grp["frame_id"].tolist()
            ref[(inter, video)] = fids
            total_frames += len(fids)
    print(f"  Total reference frames: {total_frames}", flush=True)

    gabor_kernels = build_gabor_kernels()

    frames_done_total = 0
    completed_videos_total = 0
    total_videos = 0
    for inter in INTERSECTIONS:
        video_dir = DATA_DIR / inter
        videos = sorted(video_dir.glob("*.mp4"))
        for vp in videos:
            if (inter, vp.stem) in ref:
                total_videos += 1

    for inter in INTERSECTIONS:
        out_csv = OUTPUT_DIR / f"features_30_{inter}.csv"
        expected_rows = sum(len(v) for k, v in ref.items() if k[0] == inter)

        if out_csv.exists():
            existing = pd.read_csv(out_csv)
            if len(existing) >= expected_rows:
                frames_done_total += len(existing)
                inter_videos = sum(1 for k in ref if k[0] == inter)
                completed_videos_total += inter_videos
                print(f"  SKIP {inter}: already complete ({len(existing)} rows)", flush=True)
                continue

        video_dir = DATA_DIR / inter
        videos = sorted(video_dir.glob("*.mp4"))
        work = []
        for vp in videos:
            vname = vp.stem
            key = (inter, vname)
            if key not in ref:
                print(f"  WARNING: no detection ref for {inter}/{vname}, skipping", flush=True)
                continue
            expected_n = len(ref[key])
            work.append((inter, str(vp), str(FRAMES_DIR), expected_n, gabor_kernels))

        if not work:
            continue

        print(f"\n{'='*70}", flush=True)
        print(f"Processing {inter}: {len(work)} videos, {expected_rows} frames", flush=True)
        print(f"{'='*70}", flush=True)

        import shutil
        inter_results = []
        inter_frames_dir = FRAMES_DIR / inter

        for w in work:
            _, video_path_str, _, expected_n, _ = w
            vp = Path(video_path_str)
            vname = vp.stem
            vid_frames_dir = inter_frames_dir / vname
            vid_frames_dir.mkdir(parents=True, exist_ok=True)

            existing_f = sorted(glob.glob(str(vid_frames_dir / "frame_*.jpg")))
            if len(existing_f) < 1:
                print(f"  Extracting frames: {vname}...", flush=True)
                cmd = [
                    "ffmpeg", "-y", "-i", str(vp),
                    "-vf", "fps=2,scale=1280:720", "-q:v", "2",
                    str(vid_frames_dir / "frame_%06d.jpg")
                ]
                subprocess.run(cmd, capture_output=True, text=True)

            result = process_one_video(w)
            completed_videos_total += 1
            if result:
                inter_results.extend(result)
                frames_done_total += len(result)

            if vid_frames_dir.exists():
                shutil.rmtree(vid_frames_dir)

            elapsed = time.time() - t_start
            if frames_done_total > 0:
                fps_overall = frames_done_total / elapsed
                remaining = total_frames - frames_done_total
                eta_s = remaining / fps_overall if fps_overall > 0 else 0
                eta_str = str(datetime.timedelta(seconds=int(eta_s)))
            else:
                eta_str = "?"
            print(f"[{completed_videos_total}/{total_videos}] videos done, "
                  f"{frames_done_total}/{total_frames} frames, ETA: {eta_str}", flush=True)

        if inter_results:
            _save_intersection(inter, inter_results, ref)

        if inter_frames_dir.exists():
            shutil.rmtree(inter_frames_dir)
            print(f"  Cleaned up frames for {inter}", flush=True)

    print("\nConcatenating intersection CSVs...", flush=True)
    all_dfs = []
    for inter in INTERSECTIONS:
        csv_path = OUTPUT_DIR / f"features_30_{inter}.csv"
        if csv_path.exists():
            all_dfs.append(pd.read_csv(csv_path))
    if all_dfs:
        merged = pd.concat(all_dfs, ignore_index=True)
        merged.to_csv(OUTPUT_DIR / "pod_new_30_features.csv", index=False)
        print(f"  Combined: {len(merged)} rows", flush=True)

        print("\n=== VERIFICATION ===", flush=True)
        print(f"Total rows: {len(merged)}", flush=True)
        nan_found = False
        for col in FEATURE_COLS:
            nan_ct = merged[col].isna().sum()
            if nan_ct > 0:
                print(f"  {col}: {nan_ct} NaN", flush=True)
                nan_found = True
        if not nan_found:
            print("  No NaN in any feature column!", flush=True)
        print(f"\nFeature statistics:", flush=True)
        for col in FEATURE_COLS:
            s = merged[col]
            print(f"  {col}: mean={s.mean():.4f} std={s.std():.4f} "
                  f"min={s.min():.4f} max={s.max():.4f}", flush=True)

    elapsed_total = time.time() - t_start
    print(f"\nTotal time: {datetime.timedelta(seconds=int(elapsed_total))}", flush=True)
    print("Done!", flush=True)


def _save_intersection(inter_name, rows, ref):
    """Assign frame_ids from reference and save CSV."""
    df = pd.DataFrame(rows)
    frame_ids = []
    for _, row in df.iterrows():
        key = (row["sequence"], row["video"])
        idx = int(row["frame_index"])
        fids = ref.get(key, [])
        if idx < len(fids):
            frame_ids.append(fids[idx])
        else:
            frame_ids.append(-1)
    df["frame_id"] = frame_ids
    df = df.drop(columns=["frame_index"])
    cols = ["sequence", "video", "frame_id"] + FEATURE_COLS
    df = df[cols]
    out_path = OUTPUT_DIR / f"features_30_{inter_name}.csv"
    df.to_csv(out_path, index=False)
    print(f"  SAVED {out_path} ({len(df)} rows)", flush=True)


# ── Merge 30 new features into pod_features_merged_95 ──

ROOT = Path(__file__).resolve().parent

ORIG_CSV = Path(os.environ.get("ECHO_ORIG_CSV", HERE / "pod_features_all.csv"))
OUT_CSV = ROOT / "pod_features_merged_95.csv"

INTERSECTION_FILES = [
    "features_30_Bellevue_116th_NE12th.csv",
    "features_30_Bellevue_150th_Eastgate.csv",
    "features_30_Bellevue_150th_Newport.csv",
    "features_30_Bellevue_150th_SE38th.csv",
    "features_30_Bellevue_Bellevue_NE8th.csv",
]

TEST_INTERSECTION = "Bellevue_150th_SE38th"

NEW_FEATURES_30 = [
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


def main_merge():
    parts = []
    for fname in INTERSECTION_FILES:
        p = ROOT / fname
        df = pd.read_csv(p)
        print(f"  {fname}: {len(df)} rows, {len(df.columns)} cols", flush=True)
        parts.append(df)
    new_df = pd.concat(parts, ignore_index=True)
    print(f"  Concatenated new features: {new_df.shape}", flush=True)

    orig = pd.read_csv(ORIG_CSV)
    print(f"  Original features: {orig.shape}", flush=True)

    merged = orig.merge(new_df, on=["sequence", "video", "frame_id"], how="inner")
    print(f"  Merged (inner): {merged.shape}", flush=True)

    train_mask = merged["sequence"] != TEST_INTERSECTION

    merged["fg_spatial_entropy"] = merged["fg_spatial_entropy"].clip(lower=0.0)

    for col in ["temporal_diff_kurtosis", "temporal_diff_skewness"]:
        p99 = np.nanpercentile(merged.loc[train_mask, col].values, 99)
        print(f"    {col} 99th pct (train): {p99:.4f}  (pre max={merged[col].max():.4f})",
              flush=True)
        merged[col] = merged[col].clip(upper=float(p99))

    nan_counts = merged[NEW_FEATURES_30].isna().sum().sum()
    print(f"\n  Verification:", flush=True)
    print(f"    Rows: {len(merged)} (orig={len(orig)})  match={len(merged)==len(orig)}",
          flush=True)
    print(f"    Columns: {len(merged.columns)}", flush=True)
    print(f"    NaN in 30 new cols: {nan_counts}", flush=True)
    spatial_cols_present = [c for c in SPATIAL_65 if c in merged.columns]
    new_cols_present = [c for c in NEW_FEATURES_30 if c in merged.columns]
    print(f"    SPATIAL_65 present: {len(spatial_cols_present)}/65", flush=True)
    print(f"    NEW_30 present: {len(new_cols_present)}/30", flush=True)
    print(f"    Total spatial features: {len(spatial_cols_present)+len(new_cols_present)}",
          flush=True)

    assert len(merged) == len(orig), "Row count mismatch!"
    assert nan_counts == 0, "NaN in new features!"
    assert len(spatial_cols_present) == 65
    assert len(new_cols_present) == 30

    merged.to_csv(OUT_CSV, index=False)
    print(f"\n  Saved: {OUT_CSV}", flush=True)

    SPATIAL_95 = SPATIAL_65 + NEW_FEATURES_30
    print(f"\nSPATIAL_95 = SPATIAL_65 + {NEW_FEATURES_30}")
    print(f"  len(SPATIAL_95) = {len(SPATIAL_95)}")


if __name__ == "__main__":
    main()
    main_merge()
