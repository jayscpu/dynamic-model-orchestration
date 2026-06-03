#!/usr/bin/env python3
"""Energy-aware live ECHO demo: an LSTM min-gain controller picks the YOLO tier per clip.

Reads:  --video, --model dir (lstm.pt, scaler.pkl, target_stats.npz),
        --features txt, Jetson INA3221 rails. train mode reads --csv.
Writes: overlay video (--save) or window, *_decisions.csv, and in
        train mode lstm.pt + scaler.pkl + target_stats.npz.
"""

import argparse
import glob
import os
import pickle
import platform
import queue as queue_mod
import random
import sys
import threading
import time
from collections import deque
from pathlib import Path
from queue import Queue

import cv2
import numpy as np
import torch
import torch.nn as nn

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    HAS_TRT = True
except ImportError:
    HAS_TRT = False

from demo_utils import letterbox, postprocess, scale_boxes


# ── CPU core pinning (Jetson) ──
SYS_GETTID = 178 if platform.machine() == "aarch64" else 186


def pin_thread_to_core(core_id):
    """Pin the calling thread to a specific CPU core (Linux only)."""
    import ctypes
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    tid = libc.syscall(SYS_GETTID)
    cpu_set = ctypes.create_string_buffer(128)
    cpu_set[core_id // 8] = bytes([1 << (core_id % 8)])
    ret = libc.sched_setaffinity(tid, 128, cpu_set)
    if ret != 0:
        print(f"Warning: core pinning failed for core {core_id}")


# ── Jetson power monitor ──
RAILS = ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC")


class JetsonPowerMonitor:
    """Reads real-time power from Jetson INA3221 rails (VDD_IN, VDD_CPU_GPU_CV,
    VDD_SOC). With no sensor, the caller reports energy as UNAVAILABLE."""

    def __init__(self):
        self.rails = self._find_rails()
        self.voltage_path, self.current_path = self.rails.get("VDD_IN", (None, None))
        if "VDD_IN" in self.rails:
            print(f"  Power sensor: VDD_IN via {self.voltage_path}", flush=True)
            extra = [r for r in RAILS if r in self.rails and r != "VDD_IN"]
            if extra:
                print(f"  Extra rails:  {', '.join(extra)}", flush=True)
            missing = [r for r in RAILS if r not in self.rails]
            if missing:
                print(f"  (rails not found: {', '.join(missing)})", flush=True)
        else:
            print("  No Jetson power sensor found — energy will be UNAVAILABLE",
                  flush=True)

    @staticmethod
    def _find_rails():
        """Discover INA3221 rails by label. Returns {label: (v_path, c_path)}
        for whichever of RAILS are present."""
        rails = {}
        for hwmon in glob.glob("/sys/class/hwmon/hwmon*"):
            try:
                with open(os.path.join(hwmon, "name")) as f:
                    if "ina3221" not in f.read():
                        continue
            except Exception:
                continue
            for ch in range(1, 5):
                try:
                    with open(os.path.join(hwmon, f"in{ch}_label")) as f:
                        label = f.read().strip()
                except Exception:
                    continue
                for want in RAILS:
                    if want in label and want not in rails:
                        v = os.path.join(hwmon, f"in{ch}_input")
                        c = os.path.join(hwmon, f"curr{ch}_input")
                        if os.path.exists(v) and os.path.exists(c):
                            rails[want] = (v, c)
        return rails

    def read_rails_mw(self):
        """Read instantaneous power (mW) on every discovered rail; empty dict if no sensor."""
        out = {}
        for name, (vp, cp) in self.rails.items():
            try:
                with open(vp) as f:
                    voltage_mv = int(f.read().strip())
                with open(cp) as f:
                    current_ma = int(f.read().strip())
                out[name] = voltage_mv * current_ma / 1000.0
            except Exception:
                continue
        return out

    def read_power_mw(self):
        """Instantaneous VDD_IN (total board) power in mW, or None if no sensor."""
        return self.read_rails_mw().get("VDD_IN")

    def profile(self, run_once, duration_s):
        """Run run_once() for ~duration_s, integrating power per rail (trapezoidal).

        Returns (mean_power_mw, energy_mj_per_call, latency_ms, n, measured),
        where the first two are {rail: value} dicts (or None if no sensor).
        """
        p_prev = self.read_rails_mw()
        have_sensor = bool(p_prev)
        energy = {r: 0.0 for r in p_prev}
        n = 0
        t0 = time.time()
        t_prev = t0
        while time.time() - t0 < duration_s:
            run_once()
            now = time.time()
            if have_sensor:
                p = self.read_rails_mw()
                for r in energy:
                    if p.get(r) is not None and p_prev.get(r) is not None:
                        energy[r] += (p[r] + p_prev[r]) / 2.0 * (now - t_prev)
                p_prev = p
            t_prev = now
            n += 1
        elapsed = time.time() - t0
        if not have_sensor or n == 0 or elapsed <= 0:
            return None, None, (elapsed / n * 1000.0 if n else 0.0), n, False
        mean_power = {r: energy[r] / elapsed for r in energy}
        energy_per_call = {r: energy[r] / n for r in energy}
        latency_ms = elapsed / n * 1000.0
        return mean_power, energy_per_call, latency_ms, n, True


# ── Power-mode capture ──
def capture_power_mode():
    """Best-effort read of the nvpmodel power mode and whether clocks are pinned.

    Returns (mode_str, clocks_pinned), clocks_pinned True/False/None. Never raises.
    """
    import subprocess
    mode = "unknown"
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True,
                             text=True, timeout=5).stdout
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        name = next((ln.split(":", 1)[1].strip() for ln in lines
                     if "power mode" in ln.lower() and ":" in ln), None)
        ident = lines[-1] if lines and lines[-1].isdigit() else None
        if name and ident:
            mode = f"{name} (id {ident})"
        elif name:
            mode = name
        elif lines:
            mode = lines[-1]
    except Exception:
        pass
    clocks_pinned = None
    try:
        base = "/sys/devices/system/cpu/cpu0/cpufreq"
        with open(os.path.join(base, "scaling_min_freq")) as f:
            mn = f.read().strip()
        with open(os.path.join(base, "scaling_max_freq")) as f:
            mx = f.read().strip()
        clocks_pinned = (mn == mx)
    except Exception:
        clocks_pinned = None
    return mode, clocks_pinned


def _fmt_rails(rail_dict):
    """Compact 'VDD_IN=4990 CPU_GPU=900 ...' string for a {rail: mW} dict."""
    short = {"VDD_IN": "VDD_IN", "VDD_CPU_GPU_CV": "CPU_GPU", "VDD_SOC": "SOC"}
    return " ".join(f"{short.get(r, r)}={rail_dict[r]:.0f}"
                    for r in RAILS if r in rail_dict)


# ── Direct TensorRT YOLO inference ──

class TRTYolo:
    """Direct TensorRT execution with Ultralytics-faithful pre/post.

    Preprocess (letterbox), class-aware NMS, and box-rescale come from
    demo_utils (a NumPy port of Ultralytics v8.4.56). Defaults conf=0.25, iou=0.7.
    """

    def __init__(self, engine_path, conf=0.25, iou=0.7):
        self.conf = conf
        self.iou = iou
        self.imgsz = 640

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.inputs, self.outputs = [], []
        self.stream = cuda.Stream()
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = abs(int(np.prod(shape)))
            host = cuda.pagelocked_empty(size, dtype)
            dev = cuda.mem_alloc(host.nbytes)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append({"host": host, "dev": dev, "name": name})
            else:
                self.outputs.append({"host": host, "dev": dev,
                                     "shape": shape, "name": name})
        self.input_dtype = self.inputs[0]["host"].dtype

    def detect(self, frame):
        """Returns (boxes_xyxy, classes, confs) in original frame coords."""
        h0, w0 = frame.shape[:2]

        # ── Preprocess ──
        img, scale, pad = letterbox(frame, new_shape=(self.imgsz, self.imgsz),
                                    auto=False)
        blob = (img[:, :, ::-1].transpose(2, 0, 1)
                .astype(self.input_dtype)) / 255.0
        blob = np.ascontiguousarray(blob)

        # ── TRT execute ──
        np.copyto(self.inputs[0]["host"], blob.ravel())
        cuda.memcpy_htod_async(self.inputs[0]["dev"],
                               self.inputs[0]["host"], self.stream)
        self.context.set_tensor_address(self.inputs[0]["name"],
                                        int(self.inputs[0]["dev"]))
        self.context.set_tensor_address(self.outputs[0]["name"],
                                        int(self.outputs[0]["dev"]))
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.outputs[0]["host"],
                               self.outputs[0]["dev"], self.stream)
        self.stream.synchronize()

        # ── Postprocess ──
        pred_np = self.outputs[0]["host"].reshape(self.outputs[0]["shape"])
        dets = postprocess(pred_np, conf_thres=self.conf, iou_thres=self.iou)[0]
        dets = dets[np.isin(dets[:, 5], (2, 3, 5, 7))]
        if not len(dets):
            return (np.empty((0, 4), dtype=np.int32),
                    np.array([], dtype=np.int32),
                    np.array([], dtype=np.float32))

        boxes = scale_boxes(dets[:, :4], pad, scale, (h0, w0))
        boxes = boxes.round().astype(np.int32)
        cls = dets[:, 5].astype(np.int32)
        confs = dets[:, 4].astype(np.float32)
        return boxes, cls, confs


# ── Features and extraction ──

def load_features(path):
    feats = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        feats.append(line)
    return feats


MODEL_NAMES = {0: "NANO", 1: "SMALL", 2: "MEDIUM"}
MODEL_COLORS = {0: (0, 200, 0), 1: (0, 200, 255), 2: (0, 0, 220)}

VEHICLE_CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

FRAME_W, FRAME_H = 1280, 720
TOTAL_PX = FRAME_W * FRAME_H
STRIP_H = FRAME_H // 3


# ── Feature extractor ──

class FeatureExtractor:
    """Extracts spatial features per frame. Maintains MOG2 and prev_gray state."""

    PRODUCES = frozenset({
        "edge_density_fine", "edge_density_coarse", "overall_edge_density",
        "laplacian_variance", "spatial_frequency",
        "gradient_magnitude_mean", "gradient_magnitude_std",
        "fast_keypoints_full", "fast_keypoints_half", "keypoint_loss_ratio",
        "foreground_blob_count", "foreground_blob_pa_ratio", "foreground_edge_density",
        "temporal_diff_mean", "temporal_diff_std", "motion_pixel_ratio",
        "glcm_homogeneity", "glcm_energy", "glcm_entropy",
        "colorfulness", "mean_brightness", "dark_channel_mean",
        "small_edge_components", "saturation_mean", "saturation_std",
        "top_edge_density", "mid_high_freq_energy", "bot_high_freq_energy",
        "mscn_v_pair_mean", "mscn_v_pair_std", "mscn_h_pair_mean", "mscn_h_pair_std",
        "blob_small_fraction", "blob_size_cv",
        "blob_compactness_mean", "blob_compactness_std", "blob_nn_dist_std",
        "fg_spatial_entropy", "fg_quadrant_imbalance", "fg_perimeter_ratio",
        "temporal_diff_skewness", "motion_concentration",
        "contour_count", "contour_small_fraction",
        "contour_closed_ratio", "contour_hierarchy_depth",
        "spectral_centroid", "spectral_rolloff_85", "band_energy_fine_over_coarse",
        "subband_entropy", "feature_congestion",
    })

    def __init__(self, feature_list):
        self.feature_list = feature_list
        self._feature_set = set(self.feature_list)
        _missing = self._feature_set - FeatureExtractor.PRODUCES
        assert not _missing, f"Demo extractor cannot compute: {_missing}"
        self.mog = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=50, detectShadows=True)
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.dark_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        self.fast_full = cv2.FastFeatureDetector_create(threshold=20)
        self.fast_half = cv2.FastFeatureDetector_create(threshold=20)
        self.gabor_kernels = self._build_gabor_kernels()
        self.prev_gray = None
        self._fft_masks = {}

    @staticmethod
    def _build_gabor_kernels():
        kernels = []
        for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
            kernels.append(cv2.getGaborKernel((21, 21), 3.0, theta, 10, 0.5))
            kernels.append(cv2.getGaborKernel((11, 11), 1.5, theta, 5, 0.5))
        return kernels

    def _get_fft_masks(self, h, w):
        key = (h, w)
        if key not in self._fft_masks:
            cy, cx = h // 2, w // 2
            Y, X = np.ogrid[:h, :w]
            dist_sq = (X - cx) ** 2 + (Y - cy) ** 2
            r_nyquist = min(h, w) // 4
            r_half = min(h, w) // 8
            max_r = np.sqrt(cx ** 2 + cy ** 2)
            radius = np.sqrt(dist_sq)
            self._fft_masks[key] = {
                "low_nyquist": dist_sq <= r_nyquist ** 2,
                "very_low": dist_sq <= r_half ** 2,
                "radius": radius,
                "max_radius": max_r,
            }
        return self._fft_masks[key]

    def extract(self, bgr):
        """Extract the requested features (a subset of PRODUCES) from a BGR frame.

        Each computation block is gated on self._feature_set; shared
        intermediates (MOG2 background model, prev_gray) always run.
        """
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_f = gray.astype(np.float64)
        h, w = gray.shape
        feats = {}
        need = self._feature_set

        # ── Shared intermediates ──
        fg_mask = self.mog.apply(bgr)
        fg_binary = (fg_mask == 255).astype(np.uint8)
        fg_clean = cv2.morphologyEx(fg_binary, cv2.MORPH_CLOSE, self.morph_kernel)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, self.morph_kernel)

        n_labels, labels_map, stats, centroids_cc = \
            cv2.connectedComponentsWithStats(fg_clean, connectivity=8)

        if n_labels > 1:
            areas_all = stats[1:, cv2.CC_STAT_AREA]
            valid_mask = (areas_all >= 200) & (areas_all < 0.3 * TOTAL_PX)
            n_valid = int(valid_mask.sum())
        else:
            areas_all = np.array([])
            valid_mask = np.array([], dtype=bool)
            n_valid = 0

        edges = cv2.Canny(gray, 50, 150)

        if self.prev_gray is not None:
            temporal_diff = cv2.absdiff(gray, self.prev_gray)
            has_prev = True
        else:
            temporal_diff = np.zeros_like(gray, dtype=np.uint8)
            has_prev = False

        # ── Frequency / resolution ──
        if "edge_density_fine" in need:
            feats["edge_density_fine"] = float(edges.mean() / 255.0)
        if "edge_density_coarse" in need:
            blurred = cv2.GaussianBlur(gray, (7, 7), 3.0)
            edges_coarse = cv2.Canny(blurred, 50, 150)
            feats["edge_density_coarse"] = float(edges_coarse.mean() / 255.0)

        if need & {"overall_edge_density", "laplacian_variance", "spatial_frequency",
                   "gradient_magnitude_mean", "gradient_magnitude_std"}:
            if "overall_edge_density" in need:
                feats["overall_edge_density"] = float(edges.mean() / 255.0)
            if "laplacian_variance" in need:
                feats["laplacian_variance"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if "spatial_frequency" in need:
                gray_float = gray.astype(float)
                feats["spatial_frequency"] = float(np.sqrt(
                    np.mean(np.diff(gray_float, axis=1) ** 2) +
                    np.mean(np.diff(gray_float, axis=0) ** 2)))
            if need & {"gradient_magnitude_mean", "gradient_magnitude_std"}:
                _gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                _gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                _grad_mag = np.sqrt(_gx ** 2 + _gy ** 2)
                feats["gradient_magnitude_mean"] = float(_grad_mag.mean())
                feats["gradient_magnitude_std"] = float(_grad_mag.std())

        if need & {"fast_keypoints_full", "fast_keypoints_half", "keypoint_loss_ratio"}:
            gray_half = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            n_kps_full = len(self.fast_full.detect(gray, None))
            n_kps_half = len(self.fast_half.detect(gray_half, None))
            feats["fast_keypoints_full"] = float(n_kps_full / (h * w))
            feats["fast_keypoints_half"] = float(n_kps_half / (gray_half.shape[0] * gray_half.shape[1]))
            feats["keypoint_loss_ratio"] = float(1.0 - n_kps_half / (n_kps_full + 1e-8))

        # ── Foreground and motion ──
        if need & {"foreground_blob_count", "foreground_blob_pa_ratio"}:
            if n_valid > 0:
                valid_areas = areas_all[valid_mask]
                feats["foreground_blob_count"] = n_valid
                perimeters = (stats[1:, cv2.CC_STAT_WIDTH] * 2 +
                              stats[1:, cv2.CC_STAT_HEIGHT] * 2)
                valid_pa = perimeters[valid_mask].astype(float) / (valid_areas + 1e-8)
                feats["foreground_blob_pa_ratio"] = float(valid_pa.mean())
            else:
                feats["foreground_blob_count"] = 0
                feats["foreground_blob_pa_ratio"] = 0.0

        if "foreground_edge_density" in need:
            fg_edges = cv2.bitwise_and(edges, edges, mask=fg_clean)
            feats["foreground_edge_density"] = float(fg_edges.sum() / (255.0 * TOTAL_PX))

        if need & {"temporal_diff_mean", "temporal_diff_std", "motion_pixel_ratio"}:
            if has_prev:
                diff_f = temporal_diff.astype(np.float64)
                feats["temporal_diff_mean"] = float(diff_f.mean())
                feats["temporal_diff_std"] = float(diff_f.std())
                _, motion_mask = cv2.threshold(temporal_diff, 25, 255, cv2.THRESH_BINARY)
                feats["motion_pixel_ratio"] = float(motion_mask.sum() / (255.0 * TOTAL_PX))
            else:
                feats["temporal_diff_mean"] = 0.0
                feats["temporal_diff_std"] = 0.0
                feats["motion_pixel_ratio"] = 0.0

        # ── Complexity ──
        if need & {"glcm_homogeneity", "glcm_energy", "glcm_entropy"}:
            gray_ds = cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            gray_q = (gray_ds // 8).astype(np.int32)
            levels = 32
            glcm = np.zeros((levels, levels), dtype=np.float64)
            left, right = gray_q[:, :-1].ravel(), gray_q[:, 1:].ravel()
            np.add.at(glcm, (left, right), 1)
            np.add.at(glcm, (right, left), 1)
            top_p, bot_p = gray_q[:-1, :].ravel(), gray_q[1:, :].ravel()
            np.add.at(glcm, (top_p, bot_p), 1)
            np.add.at(glcm, (bot_p, top_p), 1)
            glcm_norm = glcm / (glcm.sum() + 1e-10)
            ii, jj = np.meshgrid(range(levels), range(levels), indexing='ij')
            feats["glcm_homogeneity"] = float(np.sum(glcm_norm / (1 + np.abs(ii - jj))))
            feats["glcm_energy"] = float(np.sum(glcm_norm ** 2))
            glcm_flat = glcm_norm.flatten()
            glcm_flat = glcm_flat[glcm_flat > 0]
            feats["glcm_entropy"] = float(-np.sum(glcm_flat * np.log2(glcm_flat)))

        if "colorfulness" in need:
            B, G, R = bgr[:, :, 0].astype(float), bgr[:, :, 1].astype(float), bgr[:, :, 2].astype(float)
            rg = R - G
            yb = 0.5 * (R + G) - B
            feats["colorfulness"] = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) +
                                          0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
        if "mean_brightness" in need:
            feats["mean_brightness"] = float(gray.mean())

        if "dark_channel_mean" in need:
            min_channel = np.min(bgr, axis=2)
            dark = cv2.erode(min_channel, self.dark_kernel)
            feats["dark_channel_mean"] = float(dark.mean())

        if "small_edge_components" in need:
            n_edge_labels, _, edge_stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
            if n_edge_labels > 1:
                edge_areas = edge_stats[1:, cv2.CC_STAT_AREA]
                feats["small_edge_components"] = int(np.sum(edge_areas < 500))
            else:
                feats["small_edge_components"] = 0

        if need & {"saturation_mean", "saturation_std"}:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].astype(float)
            feats["saturation_mean"] = float(sat.mean())
            feats["saturation_std"] = float(sat.std())

        # ── Strip / regional ──
        if "top_edge_density" in need:
            top_strip = gray[0:STRIP_H, :]
            top_edges = cv2.Canny(top_strip, 50, 150)
            feats["top_edge_density"] = float(top_edges.mean() / 255.0)

        if need & {"mid_high_freq_energy", "bot_high_freq_energy"}:
            for prefix, strip in (("mid", gray[STRIP_H:2 * STRIP_H, :]),
                                   ("bot", gray[2 * STRIP_H:FRAME_H, :])):
                if f"{prefix}_high_freq_energy" not in need:
                    continue
                sf = strip.astype(np.float64)
                h_s, w_s = strip.shape
                fs = np.fft.fft2(sf)
                fss = np.fft.fftshift(fs)
                mag_s = np.abs(fss) ** 2
                total_e = mag_s.sum() + 1e-10
                sm = self._get_fft_masks(h_s, w_s)
                low_e = mag_s[sm["very_low"]].sum()
                feats[f"{prefix}_high_freq_energy"] = float((total_e - low_e) / total_e)

        # ── MSCN / BRISQUE ──
        if need & {"mscn_v_pair_mean", "mscn_v_pair_std",
                   "mscn_h_pair_mean", "mscn_h_pair_std"}:
            kernel_size = 7
            mu = cv2.GaussianBlur(gray_f, (kernel_size, kernel_size), 1.166)
            mu_sq = cv2.GaussianBlur(gray_f ** 2, (kernel_size, kernel_size), 1.166)
            sigma = np.sqrt(np.abs(mu_sq - mu ** 2))
            mscn = (gray_f - mu) / (sigma + 1.0)
            if need & {"mscn_v_pair_mean", "mscn_v_pair_std"}:
                v_pairs = mscn[:-1, :] * mscn[1:, :]
                if "mscn_v_pair_mean" in need:
                    feats["mscn_v_pair_mean"] = float(v_pairs.mean())
                if "mscn_v_pair_std" in need:
                    feats["mscn_v_pair_std"] = float(v_pairs.std())
            if need & {"mscn_h_pair_mean", "mscn_h_pair_std"}:
                h_pairs = mscn[:, :-1] * mscn[:, 1:]
                if "mscn_h_pair_mean" in need:
                    feats["mscn_h_pair_mean"] = float(h_pairs.mean())
                if "mscn_h_pair_std" in need:
                    feats["mscn_h_pair_std"] = float(h_pairs.std())

        # ── Blob geometry ──
        if need & {"blob_small_fraction", "blob_size_cv", "blob_compactness_mean",
                   "blob_compactness_std", "blob_nn_dist_std"}:
            if n_valid == 0:
                for k in ["blob_small_fraction", "blob_size_cv",
                           "blob_compactness_mean", "blob_compactness_std",
                           "blob_nn_dist_std"]:
                    feats[k] = 0.0
            else:
                valid_areas = areas_all[valid_mask]
                valid_labels = np.where(valid_mask)[0] + 1
                valid_cents = centroids_cc[1:][valid_mask]

                feats["blob_small_fraction"] = float(np.sum(valid_areas < 500) / n_valid)
                feats["blob_size_cv"] = float(np.std(valid_areas) / (np.mean(valid_areas) + 1e-8))

                idx_sub = (np.random.choice(n_valid, 200, replace=False)
                           if n_valid > 200 else np.arange(n_valid))
                comp_vals = []
                for ii in idx_sub:
                    lab = valid_labels[ii]
                    blob_mask = (labels_map == lab).astype(np.uint8)
                    cnts, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                    peri = cv2.arcLength(cnts[0], True) if cnts else 0
                    comp_vals.append(4 * np.pi * valid_areas[ii] / (peri ** 2 + 1e-8))
                comp_arr = np.array(comp_vals)
                feats["blob_compactness_mean"] = float(comp_arr.mean())
                feats["blob_compactness_std"] = float(comp_arr.std())

                if n_valid <= 1:
                    feats["blob_nn_dist_std"] = 0.0
                else:
                    from scipy.spatial.distance import cdist
                    dists = cdist(valid_cents, valid_cents)
                    np.fill_diagonal(dists, np.inf)
                    nn_dists = dists.min(axis=1)
                    feats["blob_nn_dist_std"] = float(nn_dists.std())

        # ── Foreground spatial ──
        if need & {"fg_spatial_entropy", "fg_quadrant_imbalance", "fg_perimeter_ratio"}:
            fg_sum = fg_clean.sum()
            if fg_sum == 0:
                feats["fg_spatial_entropy"] = 0.0
                feats["fg_quadrant_imbalance"] = 0.0
                feats["fg_perimeter_ratio"] = 0.0
            else:
                cell_h, cell_w = 180, 320
                fractions = np.zeros(16)
                for r in range(4):
                    for c in range(4):
                        cell = fg_clean[r * cell_h:(r + 1) * cell_h,
                                       c * cell_w:(c + 1) * cell_w]
                        fractions[r * 4 + c] = cell.sum() / (cell_h * cell_w)
                total_frac = fractions.sum()
                if total_frac < 1e-10:
                    feats["fg_spatial_entropy"] = 0.0
                else:
                    p = fractions / total_frac
                    feats["fg_spatial_entropy"] = float(-np.sum(p * np.log2(p + 1e-10)))

                h2, w2 = 360, 640
                q = np.array([
                    fg_clean[:h2, :w2].sum(), fg_clean[:h2, w2:].sum(),
                    fg_clean[h2:, :w2].sum(), fg_clean[h2:, w2:].sum(),
                ], dtype=float) / (h2 * w2)
                feats["fg_quadrant_imbalance"] = float(q.max() - q.min())

                dilated = cv2.dilate(fg_clean, np.ones((3, 3), np.uint8))
                boundary = cv2.bitwise_xor(dilated, fg_clean)
                feats["fg_perimeter_ratio"] = float(boundary.sum() / TOTAL_PX)

        # ── Motion structure ──
        if need & {"temporal_diff_skewness", "motion_concentration"}:
            if "temporal_diff_skewness" in need:
                if not has_prev:
                    feats["temporal_diff_skewness"] = 0.0
                else:
                    flat = temporal_diff.astype(np.float32).ravel()
                    std_val = flat.std()
                    if std_val < 1e-8:
                        feats["temporal_diff_skewness"] = 0.0
                    else:
                        z = (flat - flat.mean()) / std_val
                        feats["temporal_diff_skewness"] = float(np.mean(z ** 3))

            if "motion_concentration" in need:
                if not has_prev:
                    feats["motion_concentration"] = 1.0
                else:
                    td = temporal_diff
                    total_motion = td.sum()
                    if total_motion < 1.0:
                        feats["motion_concentration"] = 1.0
                    else:
                        cell_h, cell_w = 180, 320
                        cell_sums = np.zeros(16)
                        for r in range(4):
                            for c in range(4):
                                cell_sums[r * 4 + c] = td[r * cell_h:(r + 1) * cell_h,
                                                          c * cell_w:(c + 1) * cell_w].sum()
                        cs_total = cell_sums.sum()
                        sorted_cs = np.sort(cell_sums)[::-1]
                        cumsum = np.cumsum(sorted_cs)
                        k = int(np.searchsorted(cumsum, 0.8 * cs_total) + 1)
                        feats["motion_concentration"] = float(k / 16)

        # ── Contour geometry ──
        if need & {"contour_count", "contour_small_fraction",
                   "contour_closed_ratio", "contour_hierarchy_depth"}:
            contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE,
                                                   cv2.CHAIN_APPROX_SIMPLE)
            n_contours = len(contours)
            if n_contours == 0:
                if "contour_count" in need:
                    feats["contour_count"] = 0.0
                if "contour_small_fraction" in need:
                    feats["contour_small_fraction"] = 0.0
                if "contour_closed_ratio" in need:
                    feats["contour_closed_ratio"] = 0.0
                if "contour_hierarchy_depth" in need:
                    feats["contour_hierarchy_depth"] = 0.0
            else:
                if "contour_count" in need:
                    feats["contour_count"] = float(n_contours)

                if need & {"contour_small_fraction", "contour_closed_ratio"}:
                    if n_contours > 500:
                        sample_idx = np.random.choice(n_contours, 500, replace=False)
                        sample_contours = [contours[i] for i in sample_idx]
                    else:
                        sample_contours = contours
                    n_sample = len(sample_contours)
                    if "contour_small_fraction" in need:
                        perimeters = np.array([cv2.arcLength(c, False) for c in sample_contours])
                        feats["contour_small_fraction"] = float(np.sum(perimeters < 50) / n_sample)
                    if "contour_closed_ratio" in need:
                        closed = 0
                        for c in sample_contours:
                            if len(c) >= 2:
                                dx = float(c[0][0][0]) - float(c[-1][0][0])
                                dy = float(c[0][0][1]) - float(c[-1][0][1])
                                if dx * dx + dy * dy < 25:
                                    closed += 1
                        feats["contour_closed_ratio"] = float(closed / n_sample)

                if "contour_hierarchy_depth" in need:
                    parents = hierarchy[0][:, 3]
                    depths = np.zeros(n_contours, dtype=np.int32)
                    for i in range(n_contours):
                        d, idx = 0, i
                        while parents[idx] >= 0:
                            d += 1
                            idx = parents[idx]
                            if d > 50:
                                break
                        depths[i] = d
                    feats["contour_hierarchy_depth"] = float(depths.max())

        # ── Spectral bands and visual clutter ──
        if need & {"spectral_centroid", "spectral_rolloff_85",
                   "band_energy_fine_over_coarse", "subband_entropy",
                   "feature_congestion"}:
            gray_small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
            gray_sf = gray_small.astype(np.float64)

            if need & {"spectral_centroid", "spectral_rolloff_85",
                       "band_energy_fine_over_coarse"}:
                f_s = np.fft.fft2(gray_sf)
                fshift_s = np.fft.fftshift(f_s)
                magnitude_s = np.abs(fshift_s)
                sh, sw = gray_small.shape
                masks_s = self._get_fft_masks(sh, sw)
                total_mag = magnitude_s.sum()

                if total_mag < 1e-8:
                    feats["spectral_centroid"] = 0.0
                    feats["spectral_rolloff_85"] = 0.0
                    feats["band_energy_fine_over_coarse"] = 0.0
                else:
                    feats["spectral_centroid"] = float(
                        np.sum(masks_s["radius"] * magnitude_s) /
                        (total_mag + 1e-8) / masks_s["max_radius"])

                    radii_flat = masks_s["radius"].ravel()
                    mag_flat = magnitude_s.ravel()
                    order = np.argsort(radii_flat)
                    cumsum_mag = np.cumsum(mag_flat[order])
                    idx_85 = min(np.searchsorted(cumsum_mag, 0.85 * cumsum_mag[-1]),
                                 len(order) - 1)
                    feats["spectral_rolloff_85"] = float(
                        radii_flat[order[idx_85]] / masks_s["max_radius"])

                    band_coarse = magnitude_s[masks_s["radius"] <= 0.25 * masks_s["max_radius"]].sum()
                    band_fine = magnitude_s[masks_s["radius"] >= 0.75 * masks_s["max_radius"]].sum()
                    feats["band_energy_fine_over_coarse"] = float(band_fine / (band_coarse + 1e-8))

            if "subband_entropy" in need:
                energy_maps = []
                for kernel in self.gabor_kernels:
                    response = cv2.filter2D(gray_sf, cv2.CV_64F, kernel)
                    energy = response ** 2
                    smoothed = cv2.blur(energy, (4, 4))
                    energy_maps.append(smoothed)
                stack = np.stack(energy_maps, axis=-1)
                channel_sum = stack.sum(axis=-1, keepdims=True) + 1e-10
                p_gb = stack / channel_sum
                np.clip(p_gb, 1e-10, None, out=p_gb)
                pixel_entropy = -np.sum(p_gb * np.log2(p_gb), axis=-1)
                feats["subband_entropy"] = float(pixel_entropy.mean())

            if "feature_congestion" in need:
                bgr_small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
                lum = gray_sf
                lum_sq = cv2.blur(lum ** 2, (4, 4))
                lum_mean = cv2.blur(lum, (4, 4))
                lum_var = np.maximum(lum_sq - lum_mean ** 2, 0)
                grad_c = np.sqrt(cv2.Sobel(lum, cv2.CV_64F, 1, 0, ksize=3) ** 2 +
                                 cv2.Sobel(lum, cv2.CV_64F, 0, 1, ksize=3) ** 2)
                grad_sq = cv2.blur(grad_c ** 2, (4, 4))
                grad_mean = cv2.blur(grad_c, (4, 4))
                grad_var = np.maximum(grad_sq - grad_mean ** 2, 0)
                hsv_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
                sat_s = hsv_small[:, :, 1].astype(np.float64)
                sat_sq = cv2.blur(sat_s ** 2, (4, 4))
                sat_mean_c = cv2.blur(sat_s, (4, 4))
                sat_var = np.maximum(sat_sq - sat_mean_c ** 2, 0)
                congestion = np.cbrt(lum_var * grad_var * sat_var)
                feats["feature_congestion"] = float(congestion.mean())

        # ── Update state ──
        self.prev_gray = gray

        return {k: feats[k] for k in self.feature_list}

# ── LSTM model ──

class MultiOutputLSTM(nn.Module):
    def __init__(self, input_size, n_steps=5, n_targets=3,
                 hidden=128, n_layers=2, dropout=0.4):
        super().__init__()
        self.n_steps = n_steps
        self.n_targets = n_targets
        self.encoder = nn.LSTM(input_size=input_size, hidden_size=hidden,
                               num_layers=n_layers, batch_first=True,
                               dropout=dropout if n_layers > 1 else 0.0)
        self.decoder = nn.LSTMCell(input_size=n_targets, hidden_size=hidden)
        self.step_head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, n_targets))

    def forward(self, x):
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


# ── Min-gain controller ──

class MinGainController:
    """Energy-aware controller: escalate only when predicted recovery is large
    enough to justify the per-decision energy cost. Defaults are a Pareto-knee point."""

    DEFAULT_MG_NS = 0.02
    DEFAULT_MG_SM = 0.10

    def __init__(self, mg_ns=None, mg_sm=None):
        self.mg_ns = self.DEFAULT_MG_NS if mg_ns is None else mg_ns
        self.mg_sm = self.DEFAULT_MG_SM if mg_sm is None else mg_sm

    def select(self, pred_nano, pred_recovery_ns, pred_recovery_sm):
        """Returns model tier: 0=nano, 1=small, 2=medium. pred_nano is unused."""
        if pred_recovery_ns < self.mg_ns:
            return 0
        if pred_recovery_sm < self.mg_sm:
            return 1
        return 2


# ── Training / export ──

def train_and_export(csv_path, output_dir, features, seed=42):
    """Train LSTM on merged CSV, save weights + scaler + target stats."""
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...", flush=True)
    df = pd.read_csv(csv_path)
    df["miss_rate_nano"] = df["fn_nano"] / df["x_count"].clip(lower=1)
    df["miss_rate_small"] = df["fn_small"] / df["x_count"].clip(lower=1)
    df["miss_rate_medium"] = df["fn_medium"] / df["x_count"].clip(lower=1)
    df["recovery_nano_to_small"] = df["miss_rate_nano"] - df["miss_rate_small"]
    df["recovery_small_to_medium"] = (
        df["miss_rate_small"] - df["miss_rate_medium"]).clip(lower=0)

    tgt_cols = ["miss_rate_nano", "recovery_nano_to_small", "recovery_small_to_medium"]
    feat_cols = features

    train_intersections = [
        "Bellevue_150th_Eastgate", "Bellevue_150th_Newport",
        "Bellevue_Bellevue_NE8th", "Bellevue_116th_NE12th",
    ]
    train_frac, es_frac = 0.50, 0.60
    window, horizon, sub_window = 30, 30, 6
    warmup = 400
    n_steps = horizon // sub_window

    train_dfs, es_dfs = [], []
    for name in train_intersections:
        sub = df[df["sequence"] == name].sort_values("frame_id")
        n = len(sub)
        t_end = int(n * train_frac)
        e_end = int(n * es_frac)
        train_dfs.append(sub.iloc[:t_end])
        es_dfs.append(sub.iloc[t_end:e_end])
    train_df = pd.concat(train_dfs, ignore_index=True)
    es_df = pd.concat(es_dfs, ignore_index=True)

    group_cols = ["sequence", "video"] if "video" in train_df.columns else ["sequence"]
    kept = []
    for _, sdf in train_df.groupby(group_cols):
        sdf = sdf.sort_values("frame_id")
        kept.append(sdf.iloc[warmup:])
    scaler = StandardScaler()
    scaler.fit(pd.concat(kept, ignore_index=True)[feat_cols].values)

    def build_windows(src_df, stride):
        total = window + horizon
        X_list, Y_list = [], []
        for _, sdf in src_df.groupby(group_cols):
            sdf = sdf.sort_values("frame_id").reset_index(drop=True)
            sdf = sdf.iloc[warmup:].reset_index(drop=True)
            if len(sdf) < total:
                continue
            fv = scaler.transform(sdf[feat_cols].values)
            tv = sdf[tgt_cols].values
            for t in range(0, len(sdf) - total + 1, stride):
                X_list.append(fv[t:t + window])
                tg = np.zeros((n_steps, len(tgt_cols)), dtype=np.float32)
                for step in range(n_steps):
                    s = t + window + step * sub_window
                    tg[step] = tv[s:s + sub_window].mean(axis=0)
                Y_list.append(tg)
        return (np.array(X_list, dtype=np.float32),
                np.array(Y_list, dtype=np.float32))

    print("Building windows...", flush=True)
    X_train, y_train = build_windows(train_df, stride=15)
    X_es, y_es = build_windows(es_df, stride=30)
    print(f"  Train: {len(X_train)}  EarlyStop: {len(X_es)}", flush=True)

    y_flat = y_train.reshape(-1, len(tgt_cols))
    t_mean = y_flat.mean(axis=0)
    t_std = y_flat.std(axis=0)
    t_std[t_std < 1e-8] = 1.0
    y_train_norm = (y_train - t_mean) / t_std
    y_es_norm = (y_es - t_mean) / t_std

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}", flush=True)

    model = MultiOutputLSTM(input_size=len(feat_cols), n_steps=n_steps).to(device)
    from torch.utils.data import DataLoader, TensorDataset
    from torch.optim import Adam

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_norm)),
        batch_size=256, shuffle=True)
    vx = torch.from_numpy(X_es).to(device)
    vy = torch.from_numpy(y_es_norm).to(device)
    opt = Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    mse = nn.MSELoss()

    best, best_state, best_ep, pat = float("inf"), None, 0, 0
    print("Training...", flush=True)
    for epoch in range(300):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = mse(model(xb), yb)
            if torch.isnan(loss):
                continue
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
        if epoch % 20 == 0 or pat >= 40:
            print(f"  ep {epoch:3d}  val={vloss:.6f}  best={best:.6f}  pat={pat}",
                  flush=True)
        if pat >= 40:
            break

    model.load_state_dict(best_state)
    print(f"  Best epoch: {best_ep}  val_loss: {best:.6f}", flush=True)

    torch.save(best_state, output_dir / "lstm.pt")
    with open(output_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    np.savez(output_dir / "target_stats.npz", mean=t_mean, std=t_std)
    print(f"  Saved to {output_dir}/", flush=True)


# ── Demo ──

def run_demo(video_path, model_dir, features, mg_ns=None, mg_sm=None,
             start_min=0, end_min=None, save_path=None, detect_every=3,
             engines_dir=None, pin_cores=False):
    if not HAS_TRT:
        print("ERROR: tensorrt and pycuda required. Install with: pip install pycuda")
        return

    for name, val in [("mg_ns", mg_ns), ("mg_sm", mg_sm)]:
        if val is not None and not (0.0 <= val <= 1.0):
            print(f"ERROR: --{name.replace('_','-')} must be in [0, 1], got {val}")
            return

    model_dir = Path(model_dir)
    engines_root = Path(engines_dir) if engines_dir else model_dir
    if not (engines_root / "yolo11n_fp16.engine").exists():
        engines_root = Path(".")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading LSTM...", flush=True)
    lstm = MultiOutputLSTM(input_size=len(features), n_steps=5).to(device)
    lstm.load_state_dict(torch.load(model_dir / "lstm.pt",
                                    map_location=device, weights_only=True))
    lstm.eval()

    with open(model_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    stats = np.load(model_dir / "target_stats.npz")
    t_mean, t_std = stats["mean"], stats["std"]

    print(f"Loading TensorRT YOLO engines from {engines_root}/ ...", flush=True)
    yolo_models = {
        0: TRTYolo(str(engines_root / "yolo11n_fp16.engine")),
        1: TRTYolo(str(engines_root / "yolo11s_fp16.engine")),
        2: TRTYolo(str(engines_root / "yolo11m_fp16.engine")),
    }

    extractor = FeatureExtractor(features)
    controller = MinGainController(mg_ns=mg_ns, mg_sm=mg_sm)
    power_monitor = JetsonPowerMonitor()

    if mg_ns is None or mg_sm is None:
        print("  WARNING: using DEFAULT controller gates "
              f"(mg_ns={controller.mg_ns:.3f}, mg_sm={controller.mg_sm:.3f}). "
              "These are generic defaults, not the per-fold tuned thresholds "
              "behind paper operating points (e.g. SE38th uses 0.10/0.10). "
              "Pass --mg-ns/--mg-sm to match a specific fold.", flush=True)

    lock = threading.Lock()
    shared = {
        "current_model": 2,
        "warmup_done": False,
        "pred_nano": 0.0,
        "pred_small": 0.0,
        "pred_medium": 0.0,
        "pred_ns": 0.0,
        "pred_sm": 0.0,
    }

    feat_queue = Queue(maxsize=2)
    stop_event = threading.Event()

    # ── CPU thread: features, LSTM, controller ──
    def cpu_worker():
        if pin_cores:
            pin_thread_to_core(0)
        feature_buffer = deque(maxlen=30)
        while not stop_event.is_set():
            try:
                frame = feat_queue.get(timeout=1.0)
            except queue_mod.Empty:
                continue
            try:
                feats = extractor.extract(frame)
            except Exception as e:
                print(f"[cpu_worker] feature extraction failed: {e!r}", flush=True)
                continue
            feat_vec = np.array([feats[k] for k in features], dtype=np.float32)
            feat_scaled = scaler.transform(feat_vec.reshape(1, -1)).flatten()
            feature_buffer.append(feat_scaled)

            if len(feature_buffer) >= 30:
                window = np.array(list(feature_buffer), dtype=np.float32)
                x_tensor = torch.from_numpy(window).unsqueeze(0).to(device)
                with torch.no_grad():
                    raw_pred = lstm(x_tensor).cpu().numpy()
                pred = raw_pred[0].mean(axis=0) * t_std + t_mean
                p_nano = float(np.clip(pred[0], 0.0, 1.0))
                p_ns = float(pred[1])
                p_sm = float(pred[2])
                p_small = float(np.clip(p_nano - p_ns, 0.0, 1.0))
                p_medium = float(np.clip(p_small - max(0.0, p_sm), 0.0, 1.0))

                new_model = controller.select(p_nano, p_ns, p_sm)
                with lock:
                    shared["current_model"] = new_model
                    shared["warmup_done"] = True
                    shared["pred_nano"] = p_nano
                    shared["pred_small"] = p_small
                    shared["pred_medium"] = p_medium
                    shared["pred_ns"] = p_ns
                    shared["pred_sm"] = p_sm

    cpu_thread = threading.Thread(target=cpu_worker, daemon=True)
    cpu_thread.start()

    if pin_cores:
        pin_thread_to_core(1)

    # ── Open video ──
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Cannot open {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_skip = max(1, int(fps / 1))

    if start_min > 0:
        start_frame = int(start_min * 60 * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        print(f"Skipping to minute {start_min} (frame {start_frame})", flush=True)

    end_frame_count = None
    if end_min is not None:
        span_min = end_min - start_min
        if span_min <= 0:
            print(f"ERROR: --end ({end_min}) must be greater than --start ({start_min})")
            cap.release()
            return
        end_frame_count = int(span_min * 60 * fps)
        print(f"Will stop at minute {end_min} ({end_frame_count} frames after start)", flush=True)

    # ── Power-mode capture ──
    power_mode, clocks_pinned = capture_power_mode()
    print(f"Power mode: {power_mode}  "
          f"(jetson_clocks pinned: {clocks_pinned})", flush=True)
    if clocks_pinned:
        print("  WARNING: clocks appear PINNED (jetson_clocks active?). This "
              "demo characterises the DVFS-on 15W mode; per-tier energy will "
              "not reflect that mode.", flush=True)

    # ── Per-tier energy calibration ──
    cal_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    ret_cal, cal_frame = cap.read()
    if ret_cal and cal_frame is not None:
        if cal_frame.shape[:2] != (FRAME_H, FRAME_W):
            cal_frame = cv2.resize(cal_frame, (FRAME_W, FRAME_H))
    else:
        cal_frame = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, cal_pos)

    rail_power = {"idle": {}, "feat": {}, 0: {}, 1: {}, 2: {}}
    has_sensor = bool(power_monitor.rails)

    idle_mw = None
    FEAT_ENERGY_MJ = None
    ENERGY_MJ_MEASURED = {}
    ENERGY_CPU_GPU_MJ_MEASURED = {}
    ENERGY_SOC_MJ_MEASURED = {}
    LATENCY_MS_MEASURED = {}
    ENERGY_INCREMENTAL_MJ_MEASURED = {}
    energy_available = has_sensor and cal_frame is not None

    if not has_sensor:
        print("  No power sensor — energy will be UNAVAILABLE (never estimated).",
              flush=True)
    elif cal_frame is None:
        print("  No calibration frame — energy will be UNAVAILABLE.", flush=True)

    if energy_available:
        print("Calibrating idle power (no inference, ~4 s)...", flush=True)
        idle_mean, _, _, _, idle_ok = power_monitor.profile(
            lambda: time.sleep(0.02), 4.0)
        if idle_ok:
            rail_power["idle"] = idle_mean
            idle_mw = idle_mean["VDD_IN"]
            print(f"  Measured idle: {idle_mw:.0f} mW  "
                  f"[{_fmt_rails(idle_mean)}]", flush=True)
        else:
            energy_available = False

    if energy_available:
        cal_extractor = FeatureExtractor(features)
        print("Calibrating feature-extraction power (CPU, ~3 s)...", flush=True)
        feat_mean, _, feat_lat, _, feat_ok = power_monitor.profile(
            lambda: cal_extractor.extract(cal_frame), 3.0)
        if feat_ok:
            rail_power["feat"] = feat_mean
            FEAT_ENERGY_MJ = feat_mean["VDD_IN"] * feat_lat / 1000.0
            print(f"  Feature-only: {feat_mean['VDD_IN']:.0f} mW  "
                  f"{feat_lat:5.1f} ms/frame -> {FEAT_ENERGY_MJ:.1f} mJ/frame  "
                  f"[{_fmt_rails(feat_mean)}]", flush=True)
        else:
            energy_available = False

    if energy_available:
        print("Calibrating per-tier energy (real frame, ~3 s each)...",
              flush=True)
        for t in (0, 1, 2):
            yolo_models[t].detect(cal_frame)
            mean_p, e_call, lat_ms, _, ok = power_monitor.profile(
                lambda t=t: yolo_models[t].detect(cal_frame), 3.0)
            if not ok:
                energy_available = False
                print(f"  {MODEL_NAMES[t]:6s}: measurement FAILED — "
                      f"energy UNAVAILABLE", flush=True)
                break
            ENERGY_MJ_MEASURED[t] = e_call["VDD_IN"]
            ENERGY_CPU_GPU_MJ_MEASURED[t] = e_call.get("VDD_CPU_GPU_CV")
            ENERGY_SOC_MJ_MEASURED[t] = e_call.get("VDD_SOC")
            LATENCY_MS_MEASURED[t] = lat_ms
            rail_power[t] = mean_p
            cg = e_call.get("VDD_CPU_GPU_CV")
            cg_str = f"{cg:6.1f}" if cg is not None else "   n/a"
            print(f"  {MODEL_NAMES[t]:6s}: {e_call['VDD_IN']:6.1f} mJ/inf "
                  f"(CPU_GPU {cg_str} mJ)  {lat_ms:5.1f} ms/inf  "
                  f"[{_fmt_rails(mean_p)}]", flush=True)

    if energy_available:
        ENERGY_INCREMENTAL_MJ_MEASURED = {
            t: max(0.0, ENERGY_MJ_MEASURED[t] - idle_mw * LATENCY_MS_MEASURED[t] / 1000.0)
            for t in (0, 1, 2)
        }
        energy_source_label = "measured (per-tier calibrated on-device, VDD_IN)"
    else:
        energy_source_label = "unavailable"
        print("  Energy UNAVAILABLE — the run will report decisions/tier mix "
              "only, no energy numbers.", flush=True)

    power_mode_after, clocks_pinned_after = capture_power_mode()
    if power_mode_after != power_mode:
        print(f"  WARNING: power mode CHANGED during calibration: "
              f"'{power_mode}' -> '{power_mode_after}'. Reported per-tier "
              f"energy may be inconsistent.", flush=True)
        power_mode = f"{power_mode} -> {power_mode_after}"

    print(f"Video: {video_path}  FPS={fps:.0f}  frames={total_frames}", flush=True)
    print(f"Controller: min_gain  mg_ns={controller.mg_ns:.3f}  "
          f"mg_sm={controller.mg_sm:.3f}", flush=True)
    print(f"Feature extraction every {frame_skip} frames (~1fps)", flush=True)
    print(f"YOLO every {detect_every} frames", flush=True)
    print("Press 'q' to quit\n", flush=True)

    writer = None
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(save_path), fourcc, fps, (FRAME_W, FRAME_H))
        print(f"Saving output to {save_path}", flush=True)

    energy_echo = 0.0
    energy_always_medium = 0.0
    energy_echo_inc = 0.0
    energy_always_medium_inc = 0.0
    energy_feat_total = 0.0
    n_feat_frames = 0
    savings_pct = 0.0
    savings_pct_inc = 0.0
    timeline = []
    raw_frame_idx = 0
    display_fps_counter = 0
    display_fps_time = time.time()
    display_fps = 0.0
    last_det_boxes = np.empty((0, 4), dtype=np.int32)
    last_det_cls = np.empty((0,), dtype=np.int32)
    last_det_confs = np.empty((0,), dtype=np.float32)
    last_box_color = MODEL_COLORS[2]
    detect_frame_counter = 0
    n_decisions = 0
    current_power_mw = None
    last_power_read = 0.0
    decision_log = []
    run_rail_sum = {r: 0.0 for r in RAILS}
    run_rail_n = 0

    try:
      while True:
        ret, frame = cap.read()
        if not ret:
            break
        raw_frame_idx += 1
        if end_frame_count is not None and raw_frame_idx > end_frame_count:
            break

        if frame.shape[:2] != (FRAME_H, FRAME_W):
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        if raw_frame_idx % frame_skip == 0 and not feat_queue.full():
            feat_queue.put(frame.copy())
            n_feat_frames += 1
            if energy_available:
                energy_feat_total += FEAT_ENERGY_MJ

        with lock:
            active_model = shared["current_model"]
            warmup_done = shared["warmup_done"]
            p_nano = shared["pred_nano"]
            p_small = shared["pred_small"]
            p_medium = shared["pred_medium"]
            p_ns = shared["pred_ns"]
            p_sm = shared["pred_sm"]

        if not warmup_done:
            active_model = 2

        detect_frame_counter += 1
        if detect_frame_counter >= detect_every:
            detect_frame_counter = 0

            last_det_boxes, last_det_cls, last_det_confs = \
                yolo_models[active_model].detect(frame)
            last_box_color = MODEL_COLORS[active_model]

            n_decisions += 1
            decision_log.append((raw_frame_idx, active_model))
            if energy_available:
                energy_echo += ENERGY_MJ_MEASURED[active_model]
                energy_always_medium += ENERGY_MJ_MEASURED[2]
                energy_echo_inc += ENERGY_INCREMENTAL_MJ_MEASURED[active_model]
                energy_always_medium_inc += ENERGY_INCREMENTAL_MJ_MEASURED[2]

        savings_pct = ((1 - energy_echo / energy_always_medium) * 100
                       if energy_always_medium > 0 else 0)
        savings_pct_inc = ((1 - energy_echo_inc / energy_always_medium_inc) * 100
                           if energy_always_medium_inc > 0 else 0)
        now_t = time.time()
        if now_t - last_power_read >= 1.0:
            rails_now = power_monitor.read_rails_mw()
            current_power_mw = rails_now.get("VDD_IN")
            if rails_now:
                for r in run_rail_sum:
                    if r in rails_now:
                        run_rail_sum[r] += rails_now[r]
                run_rail_n += 1
            last_power_read = now_t

        # ── Overlay ──
        display = frame.copy()
        for i, box in enumerate(last_det_boxes):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(display, (x1, y1), (x2, y2), last_box_color, 2)

            cls_id = int(last_det_cls[i])
            label = f"{VEHICLE_CLASS_NAMES.get(cls_id, cls_id)} {last_det_confs[i]:.0%}"
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                             0.5, 1)
            ly = y1 - 4
            if ly - th - base < 0:
                ly = y1 + th + base + 4
            cv2.rectangle(display, (x1, ly - th - base),
                          (x1 + tw + 2, ly + base), (0, 0, 0), -1)
            cv2.putText(display, label, (x1 + 1, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)

        panel_h, panel_w = 240, 440
        overlay = display[:panel_h, :panel_w].copy()
        cv2.rectangle(display, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, display[:panel_h, :panel_w], 0.7, 0,
                        display[:panel_h, :panel_w])

        color = MODEL_COLORS[active_model]
        label = MODEL_NAMES[active_model] if warmup_done else "WARMING UP"
        cv2.putText(display, f"ECHO: {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        for i, (tier, val) in enumerate(zip([0, 1, 2], [p_nano, p_small, p_medium])):
            col = MODEL_COLORS[tier] if tier == active_model else (180, 180, 180)
            cv2.putText(display,
                        f"miss[{MODEL_NAMES[tier][0]}]: {val:.3f}",
                        (10 + i * 140, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

        rec_ns_col = (0, 220, 0) if p_ns >= controller.mg_ns else (180, 180, 180)
        cv2.putText(display,
                    f"recovery n->s: {p_ns:+.3f}   gate: {controller.mg_ns:.3f}",
                    (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, rec_ns_col, 1)
        rec_sm_col = (0, 220, 0) if p_sm >= controller.mg_sm else (180, 180, 180)
        cv2.putText(display,
                    f"recovery s->m: {p_sm:+.3f}   gate: {controller.mg_sm:.3f}",
                    (10, 107),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, rec_sm_col, 1)

        if energy_available:
            energy_line = (f"Energy vs always-medium:  total {savings_pct:.1f}%  "
                           f"YOLO-only {savings_pct_inc:.1f}%")
        else:
            energy_line = "Energy: UNAVAILABLE (no on-device power measurement)"
        cv2.putText(display, energy_line, (10, 138),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
        cv2.putText(display, f"Detections: {len(last_det_boxes)}",
                    (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if current_power_mw is not None:
            cv2.putText(display, f"Board power: {current_power_mw / 1000:.1f} W  (live)",
                        (10, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1)
        else:
            cv2.putText(display, "Board power: no sensor",
                        (10, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        src_short = "measured (per-tier, VDD_IN)" if energy_available \
            else "unavailable"
        cv2.putText(display,
                    f"Energy source: {src_short}",
                    (10, 204),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)

        display_fps_counter += 1
        elapsed_fps = time.time() - display_fps_time
        if elapsed_fps >= 1.0:
            display_fps = display_fps_counter / elapsed_fps
            display_fps_counter = 0
            display_fps_time = time.time()
        cv2.putText(display, f"{display_fps:.0f} FPS",
                    (10, 228),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        timeline.append(active_model)
        bar_y = FRAME_H - 20
        bar_h = 15
        cv2.rectangle(display, (0, bar_y), (FRAME_W, bar_y + bar_h), (30, 30, 30), -1)
        if len(timeline) > 1:
            n_tl = len(timeline)
            step = max(1, n_tl // FRAME_W)
            for i in range(0, n_tl, step):
                x_start = int(i / n_tl * FRAME_W)
                x_end = int((i + step) / n_tl * FRAME_W)
                cv2.rectangle(display, (x_start, bar_y), (x_end, bar_y + bar_h),
                              MODEL_COLORS[timeline[i]], -1)

        if writer:
            writer.write(display)
        else:
            cv2.imshow("ECHO Energy-Aware Demo", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # ── Cleanup ──
        stop_event.set()
        cpu_thread.join(timeout=3)
        cap.release()
        if writer:
            writer.release()
            print(f"\nSaved to {save_path}", flush=True)
        else:
            cv2.destroyAllWindows()

    # ── Summary ──
    total_processed = len(timeline)
    print(f"\n{'=' * 50}")
    print(f"  EDEMO SUMMARY")
    print(f"{'=' * 50}")
    print(f"  Power mode:      {power_mode}  (jetson_clocks pinned: {clocks_pinned})")
    print(f"  Controller:      min_gain  mg_ns={controller.mg_ns:.3f}  "
          f"mg_sm={controller.mg_sm:.3f}"
          + ("  [DEFAULTS — not fold-tuned]"
             if (mg_ns is None or mg_sm is None) else ""))
    print(f"  Frames:          {total_processed}")
    print(f"  YOLO decisions:  {n_decisions}")
    print(f"  Feature frames:  {n_feat_frames}  (features run once per ~1fps subsample)")

    energy_echo_system = energy_echo + energy_feat_total
    energy_always_med_system = energy_always_medium
    savings_pct_system = ((1 - energy_echo_system / energy_always_med_system) * 100
                          if energy_always_med_system > 0 else 0.0)

    if not energy_available:
        print(f"  Energy: UNAVAILABLE — no on-device power measurement "
              f"(sensor/calibration missing); energy not reported.")
    else:
        print(f"  Energy source:   {energy_source_label}")
        print(f"  Idle baseline:   {idle_mw:.0f} mW (measured)")
        print(f"  Feature extr.:   {FEAT_ENERGY_MJ:.1f} mJ/frame (measured, VDD_IN)"
              f"  x {n_feat_frames} = {energy_feat_total / 1000:.1f} J")
        print(f"  Per-tier energy (measured | VDD_IN mJ/inf | CPU_GPU mJ | "
              f"SOC mJ | ms/inf):")
        for t in (0, 1, 2):
            cg = ENERGY_CPU_GPU_MJ_MEASURED.get(t)
            soc = ENERGY_SOC_MJ_MEASURED.get(t)
            cg_str = f"{cg:6.1f}" if cg is not None else "   n/a"
            soc_str = f"{soc:6.1f}" if soc is not None else "   n/a"
            print(f"    {MODEL_NAMES[t]:6s}: {ENERGY_MJ_MEASURED[t]:6.1f} | "
                  f"{cg_str} | {soc_str} | {LATENCY_MS_MEASURED[t]:5.1f}")
        print(f"  Three-rail mean power (mW) by phase:")
        run_mean = ({r: run_rail_sum[r] / run_rail_n for r in run_rail_sum}
                    if run_rail_n else {})
        phases = [("idle", rail_power["idle"]), ("feat-only", rail_power["feat"]),
                  ("nano", rail_power[0]), ("small", rail_power[1]),
                  ("medium", rail_power[2]), ("live-run", run_mean)]
        for label, rd in phases:
            print(f"    {label:9s}: {_fmt_rails(rd) if rd else 'n/a'}")
        print(f"  Energy (ECHO,        total board):       {energy_echo / 1000:7.1f} J")
        print(f"  Energy (Always Med., total board):       {energy_always_medium / 1000:7.1f} J")
        print(f"  Savings (total board):                        {savings_pct:5.1f}%")
        print(f"  Energy (ECHO,        YOLO-incremental):  {energy_echo_inc / 1000:7.1f} J")
        print(f"  Energy (Always Med., YOLO-incremental):  {energy_always_medium_inc / 1000:7.1f} J")
        print(f"  Savings (YOLO-incremental):                   {savings_pct_inc:5.1f}%")
        print(f"  Energy (ECHO, system incl. feature extraction):        "
              f"{energy_echo_system / 1000:7.1f} J")
        print(f"  Energy (Always Med., system incl. feature extraction): "
              f"{energy_always_med_system / 1000:7.1f} J")
        print(f"  Savings (system, incl. feature extraction):   {savings_pct_system:5.1f}%")
        print(f"  Note: feature extraction is charged ONLY to ECHO; always-medium runs")
        print(f"        no features (YOLO-only), matching the offline analysis convention.")
        print(f"        This is the honest, conservative end-to-end comparison.")

    model_counts = {0: 0, 1: 0, 2: 0}
    for m in timeline:
        model_counts[m] += 1
    for m in [0, 1, 2]:
        pct = model_counts[m] / total_processed * 100 if total_processed else 0
        print(f"  {MODEL_NAMES[m]:8s}: {model_counts[m]:4d} frames ({pct:.1f}%)")

    # ── Per-decision tier CSV ──
    if save_path:
        csv_path = Path(save_path).with_suffix("").as_posix() + "_decisions.csv"
    else:
        csv_path = Path(video_path).with_suffix("").as_posix() + "_echo_decisions.csv"
    try:
        with open(csv_path, "w") as f:
            f.write(f"# power_mode={power_mode}\n")
            f.write(f"# jetson_clocks_pinned={clocks_pinned}\n")
            f.write(f"# energy_available={energy_available}\n")
            f.write(f"# energy_source={energy_source_label}\n")
            f.write(f"# mg_ns={controller.mg_ns:.4f} mg_sm={controller.mg_sm:.4f}"
                    f" defaults={mg_ns is None or mg_sm is None}\n")
            f.write(f"# n_decisions={n_decisions}\n")
            f.write(f"# n_feat_frames={n_feat_frames}\n")
            if energy_available:
                f.write(f"# idle_mw={idle_mw:.1f} (measured)\n")
                f.write(f"# feat_energy_mj_per_frame={FEAT_ENERGY_MJ:.3f}\n")
                f.write(f"# per_tier_energy_mj_vdd_in="
                        + ",".join(f"{t}:{ENERGY_MJ_MEASURED[t]:.2f}"
                                   for t in (0, 1, 2)) + "\n")
                f.write(f"# system_energy_j_echo={energy_echo_system / 1000:.3f}\n")
                f.write(f"# system_energy_j_always_medium="
                        f"{energy_always_med_system / 1000:.3f}\n")
                f.write(f"# system_savings_pct={savings_pct_system:.2f}\n")
            f.write("frame_idx,tier\n")
            for fidx, tier in decision_log:
                f.write(f"{fidx},{tier}\n")
        print(f"  Per-decision CSV: {csv_path}  ({n_decisions} rows)")
    except Exception as e:
        print(f"  WARNING: could not write decision CSV: {e!r}")


# ── Main ──

def main():
    default_features = (Path(__file__).resolve().parent
                        / "results" / "filtered_k40" / "selected_features.txt")

    parser = argparse.ArgumentParser(description="ECHO Energy-Aware Demo")
    sub = parser.add_subparsers(dest="mode")

    train_p = sub.add_parser("train", help="Train LSTM (delegates to live_echo_trt)")
    train_p.add_argument("--csv", required=True)
    train_p.add_argument("--output", default="echo_model")
    train_p.add_argument("--features", type=Path, default=default_features)
    train_p.add_argument("--seed", type=int, default=42)

    demo_p = sub.add_parser("demo", help="Run energy-aware live demo")
    demo_p.add_argument("--video", required=True)
    demo_p.add_argument("--model", default="echo_model")
    demo_p.add_argument("--features", type=Path, default=default_features)
    demo_p.add_argument("--mg-ns", type=float, default=None,
                        help="Min predicted recovery n->s to escalate (default: 0.02)")
    demo_p.add_argument("--mg-sm", type=float, default=None,
                        help="Min predicted recovery s->m to escalate (default: 0.10)")
    demo_p.add_argument("--start", type=float, default=0,
                        help="Start time in minutes (default: 0)")
    demo_p.add_argument("--end", type=float, default=None,
                        help="Stop time in minutes (default: run to end of video)")
    demo_p.add_argument("--save", type=str, default=None,
                        help="Save output to video file instead of displaying")
    demo_p.add_argument("--detect-every", type=int, default=3,
                        help="Run YOLO every N frames (default: 3)")
    demo_p.add_argument("--engines-dir", type=str, default=None,
                        help="Directory holding yolo11{n,s,m}_fp16.engine "
                             "(default: --model dir, falls back to CWD)")
    demo_p.add_argument("--pin-cores", action="store_true",
                        help="Pin CPU feature thread to core 0 and GPU inference "
                             "thread to core 1 (Jetson only; default: off)")

    args = parser.parse_args()
    if args.mode == "train":
        features = load_features(args.features)
        train_and_export(args.csv, args.output, features, args.seed)
    elif args.mode == "demo":
        features = load_features(args.features)
        run_demo(args.video, args.model, features,
                 args.mg_ns, args.mg_sm,
                 args.start, args.end, args.save, args.detect_every,
                 engines_dir=args.engines_dir, pin_cores=args.pin_cores)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
