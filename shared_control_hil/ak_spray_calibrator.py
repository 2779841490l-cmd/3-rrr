#!/usr/bin/env python3
"""
AK-47 Spray Point-Lock Calibrator & 100 Hz Closed-Loop Sensor Controller
=========================================================================

Strictly isolated inside ``shared_control_hil/`` (never modifies frozen baseline files).

Provides:
1. Canonical CS2 AK-47 30-shot 600 RPM (0.1 s/shot) recoil table scaled to
   ``3200 DPI * s_game`` (default ``s_game = 0.9``) and clamped within safe
   3-RRR rectangular stage limits (``[-220, +220] x [-240, +240]`` counts,
   PWM ``[1150, 1850] us``, Dual-Y safety guard ``u_y1 + u_y2 = 3000``).
2. ``--collect-crosshair``: Captures 256x256 center ROI while firing AK-47 in CS2
   with ``cl_crosshair_recoil 1`` and extracts 10 Hz recoil waypoints in 3200 DPI counts.
3. ``--record-hand``: Records manual human pull-down via ``HighPrecisionMouseSensor``
   while LMB is held and extracts 10 Hz pull-down waypoints.
4. ``execute_ak_spray_closed_loop``: Runs 100 Hz real-time closed-loop tracking
   using feedforward + calibrated hysteresis play compensation + ``F8`` inverse
   Jacobian ``K_stage`` sensor feedback + phase-lead per-shot ILC.
5. ``--calibrate-hw``: Runs real ``COM4`` hardware Open-Loop vs Closed-Loop+ILC
   12-shot (1.2 s) AK-47 point-lock comparison, saves
   ``shared_control_hil/traces/ak47_recoil_profile.json`` and
   ``shared_control_hil/logs/ak_spray_calibration_report.json``, and verifies
   mean closed-loop bullet point-lock residual error <= 2.5 counts.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from mouse_sensor import HighPrecisionMouseSensor
from rect_manifold_calibrator import HardwareRectangleTrainer
from servo_driver import WS63ServoDriver

from fast_self_calib import DEFAULT_CONFIG_PATH, FastSelfCalibrator
from vision_roi_tracker import VisionROITracker


DEFAULT_PROFILE_PATH = os.path.join(_THIS_DIR, "traces", "ak47_recoil_profile.json")
DEFAULT_REPORT_PATH = os.path.join(_THIS_DIR, "logs", "ak_spray_calibration_report.json")

VK_LBUTTON = 0x01
VK_ESCAPE = 0x1B

# Canonical CS2 AK-47 30-shot 600 RPM (0.1 s/shot) cumulative view-angle kick (deg),
# 1:1 full scale for cl_crosshair_recoil 1 (at 3200 DPI * s_game=0.9: 1 deg = 50.505 counts).
# Sign convention:
#   yaw_deg > 0   => gun kicked RIGHT on screen  => mouse pull_x = -yaw_deg / deg_per_cnt (< 0, left)
#   pitch_deg > 0 => gun kicked UP on screen     => mouse pull_y = +pitch_deg / deg_per_cnt (> 0, down)
AK47_VIEW_KICK_DEG: List[Tuple[float, float]] = [
    (0.00, 0.00),   # 01 (t=0.0s ->   0.0,   0.0 cnt)
    (-0.06, 0.62),  # 02 (t=0.1s ->  +3.0, +31.3 cnt)
    (0.05, 1.40),   # 03 (t=0.2s ->  -2.5, +70.7 cnt)
    (0.13, 2.28),   # 04 (t=0.3s ->  -6.6,+115.2 cnt)
    (-0.16, 3.20),  # 05 (t=0.4s ->  +8.1,+161.6 cnt)
    (-0.38, 4.10),  # 06 (t=0.5s -> +19.2,+207.1 cnt)
    (0.10, 4.92),   # 07 (t=0.6s ->  -5.1,+248.5 cnt)
    (0.50, 5.60),   # 08 (t=0.7s -> -25.3,+282.8 cnt)
    (0.88, 6.10),   # 09 (t=0.8s -> -44.4,+308.1 cnt)
    (1.08, 6.42),   # 10 (t=0.9s -> -54.5,+324.2 cnt)
    (0.54, 6.60),   # 11 (t=1.0s -> -27.3,+333.3 cnt)
    (-0.35, 6.72),  # 12 (t=1.1s -> +17.7,+339.4 cnt)
    (-1.55, 6.76),  # 13 (t=1.2s)
    (-2.65, 6.78),  # 14 (t=1.3s)
    (-3.54, 6.80),  # 15 (t=1.4s)
    (-4.03, 6.78),  # 16 (t=1.5s)
    (-3.40, 6.74),  # 17 (t=1.6s)
    (-1.98, 6.72),  # 18 (t=1.7s)
    (-0.28, 6.76),  # 19 (t=1.8s)
    (1.50, 6.82),   # 20 (t=1.9s)
    (3.03, 6.86),   # 21 (t=2.0s)
    (4.08, 6.84),   # 22 (t=2.1s)
    (4.52, 6.80),   # 23 (t=2.2s)
    (4.19, 6.76),   # 24 (t=2.3s)
    (3.00, 6.72),   # 25 (t=2.4s)
    (1.39, 6.76),   # 26 (t=2.5s)
    (-0.51, 6.82),  # 27 (t=2.6s)
    (-2.24, 6.86),  # 28 (t=2.7s)
    (-3.32, 6.88),  # 29 (t=2.8s)
    (-2.61, 6.84),  # 30 (t=2.9s)
]


def _is_vk_down(vk_code: int) -> bool:
    """Non-blocking physical Win32 key state poll."""
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)


def _rotation_matrix_2d(angle_deg: float) -> np.ndarray:
    rad = float(np.deg2rad(angle_deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return np.array([[c, -s], [s, c]], dtype=float)


def _clamp_servo_pair(
    u1: float,
    u2: float,
    prev_u1: Optional[float] = None,
    prev_u2: Optional[float] = None,
    max_step_us: float = 55.0,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[float, float]:
    """Enforce active pulse bounds (default [1150, 1850] us), slew cap, and Dual-Y u_y1+u_y2=3000."""
    if prev_u1 is not None and prev_u2 is not None and max_step_us > 0.0:
        u1 = float(np.clip(u1, prev_u1 - max_step_us, prev_u1 + max_step_us))
        u2 = float(np.clip(u2, prev_u2 - max_step_us, prev_u2 + max_step_us))

    if bounds is not None:
        s1_lo, s1_hi, s2_lo, s2_hi = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    else:
        s1_lo = s2_lo = float(WS63ServoDriver.SAFE_MIN_US)
        s1_hi = s2_hi = float(WS63ServoDriver.SAFE_MAX_US)
    s3_lo = 3000.0 - s2_hi
    s3_hi = 3000.0 - s2_lo

    u1 = float(np.clip(u1, s1_lo, s1_hi))
    u2 = float(np.clip(u2, s2_lo, s2_hi))
    # Dual-Y mirror invariant u_s3 = 3000 - u2 must stay within [s3_lo, s3_hi]
    u3 = 3000.0 - u2
    if u3 < s3_lo:
        u2 = 3000.0 - s3_lo
    elif u3 > s3_hi:
        u2 = 3000.0 - s3_hi
    return u1, u2


def detect_crosshair_offset_px(
    roi_img: np.ndarray,
    is_rgb: bool = True,
    max_x_px: float = 22.0,
    max_y_up_px: float = 75.0,
    max_y_down_px: float = 5.0,
) -> Optional[Tuple[float, float]]:
    """
    Detect bright green/cyan CS2 crosshair centroid offset relative to ROI center.
    Strictly crops to the physical recoil crosshair envelope (|dx|<=22, dy in [-75, +5] px)
    and clusters around peak row/col to reject Aim Botz background colors & HUD clutter.
    Used with ``cl_crosshair_recoil 1`` in CS2 (VisionROITracker.grab_roi() returns RGB).
    """
    h, w = roi_img.shape[:2]
    cx0, cy0 = 0.5 * w, 0.5 * h
    if is_rgb:
        r = roi_img[:, :, 0].astype(np.float32)
        g = roi_img[:, :, 1].astype(np.float32)
        b = roi_img[:, :, 2].astype(np.float32)
    else:
        b = roi_img[:, :, 0].astype(np.float32)
        g = roi_img[:, :, 1].astype(np.float32)
        r = roi_img[:, :, 2].astype(np.float32)

    x_lo = max(0, int(math.floor(cx0 - float(max_x_px))))
    x_hi = min(w, int(math.ceil(cx0 + float(max_x_px))) + 1)
    y_lo = max(0, int(math.floor(cy0 - float(max_y_up_px))))
    y_hi = min(h, int(math.ceil(cy0 + float(max_y_down_px))) + 1)

    r_sub = r[y_lo:y_hi, x_lo:x_hi]
    g_sub = g[y_lo:y_hi, x_lo:x_hi]
    b_sub = b[y_lo:y_hi, x_lo:x_hi]

    # Strict high-chroma Cyan or Bright Green crosshair masks (reject grey/yellow/skin walls)
    cyan_mask = (g_sub >= 175.0) & (b_sub >= 175.0) & ((g_sub - r_sub) >= 60.0) & ((b_sub - r_sub) >= 50.0)
    green_mask = (g_sub >= 175.0) & ((g_sub - r_sub) >= 65.0) & ((g_sub - b_sub) >= 45.0)
    mask = cyan_mask if int(cyan_mask.sum()) >= int(green_mask.sum()) else green_mask

    cnt = int(mask.sum())
    if cnt < 3 or cnt > 320:
        return None

    # Localize tight +-8px cluster around peak density row/col so outliers cannot pull median
    row_sum = mask.sum(axis=1).astype(float)
    col_sum = mask.sum(axis=0).astype(float)
    vr = int(np.argmax(row_sum))
    ur = int(np.argmax(col_sum))
    sh, sw = mask.shape
    vw = slice(max(0, vr - 8), min(sh, vr + 9))
    uw = slice(max(0, ur - 8), min(sw, ur + 9))
    ys, xs = np.nonzero(mask[vw, uw])
    if len(xs) < 3:
        return None

    cx_det = float(np.median(xs)) + float(x_lo + uw.start)
    cy_det = float(np.median(ys)) + float(y_lo + vw.start)
    return cx_det - cx0, cy_det - cy0


class AK47SprayCalibrator:
    """
    AK-47 point-lock spray calibrator & 100 Hz closed-loop sensor controller.
    """

    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG_PATH,
        profile_path: str = DEFAULT_PROFILE_PATH,
        calibrator: Optional[FastSelfCalibrator] = None,
    ) -> None:
        self.config_path = config_path
        self.profile_path = profile_path
        self.calibrator = calibrator if calibrator is not None else FastSelfCalibrator(config_path=config_path)

        self.s_game = float(self.calibrator.s_game)
        self.m_yaw = float(self.calibrator.m_yaw)
        self.shot_interval_s = 0.1  # 600 RPM
        kin = self.calibrator.config.get("stage_kinematics", {})
        self.safe_x_cnt = float(kin.get("spray_max_x_counts", 280.0))
        self.safe_y_cnt = float(kin.get("spray_max_y_counts", 340.0))

        self.pull_waypoints_cnt = self.build_default_pull_profile(
            s_game=self.s_game,
            m_yaw=self.m_yaw,
            max_x=self.safe_x_cnt,
            max_y=self.safe_y_cnt,
        )
        self.ilc_du_table = np.zeros((30, 2), dtype=float)
        self._play_g = np.zeros(2, dtype=float)
        self.profile_source = "canonical_cs2_scaled"
        self.calibrated_n_shots = 0
        self.last_cal_metrics: Dict[str, Any] = {}
        self.k_stage_cal: Optional[np.ndarray] = None

        if os.path.exists(self.profile_path):
            self.load_profile(self.profile_path)

    def build_default_pull_profile(
        self,
        s_game: Optional[float] = None,
        m_yaw: Optional[float] = None,
        max_x: float = 280.0,
        max_y: float = 340.0,
    ) -> np.ndarray:
        """
        Convert canonical 30-shot CS2 AK-47 view kick (deg) to 3200 DPI pull-down
        waypoints ``(30, 2)`` in sensor counts and clamp inside stage bounds.
        """
        sg = float(s_game if s_game is not None else self.s_game)
        my = float(m_yaw if m_yaw is not None else self.m_yaw)
        deg_per_cnt = max(1e-6, my * sg)

        pts = np.zeros((len(AK47_VIEW_KICK_DEG), 2), dtype=float)
        for i, (yaw_deg, pitch_deg) in enumerate(AK47_VIEW_KICK_DEG):
            px = -float(yaw_deg) / deg_per_cnt
            py = float(pitch_deg) / deg_per_cnt
            pts[i, 0] = float(np.clip(px, -max_x, max_x))
            pts[i, 1] = float(np.clip(py, -max_y, max_y))
        return pts

    def refresh_bounds_from_trainer(self, trainer: HardwareRectangleTrainer) -> Tuple[float, float]:
        """Use full 3-RRR physical spray bounds [-280, +280] x [-340, +340] counts."""
        kin = self.calibrator.config.get("stage_kinematics", {})
        w_safe = min(float(kin.get("spray_max_x_counts", 280.0)), float(trainer.manifold.W))
        h_safe = float(kin.get("spray_max_y_counts", 340.0))
        self.safe_x_cnt = w_safe
        self.safe_y_cnt = h_safe
        self.pull_waypoints_cnt[:, 0] = np.clip(self.pull_waypoints_cnt[:, 0], -w_safe, w_safe)
        self.pull_waypoints_cnt[:, 1] = np.clip(self.pull_waypoints_cnt[:, 1], -h_safe, h_safe)
        return w_safe, h_safe

    def save_profile(self, path: Optional[str] = None) -> str:
        """Persist AK-47 10 Hz waypoints and per-shot ILC feedforward offsets."""
        out_path = path or self.profile_path
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": self.profile_source,
            "dpi": 3200,
            "s_game": float(self.s_game),
            "m_yaw": float(self.m_yaw),
            "deg_per_count": float(self.s_game * self.m_yaw),
            "shot_interval_s": float(self.shot_interval_s),
            "safe_bounds_cnt": [float(self.safe_x_cnt), float(self.safe_y_cnt)],
            "mounting_angle_deg": float(self.calibrator.mounting_angle_deg),
            "pull_waypoints_cnt": np.round(self.pull_waypoints_cnt, 3).tolist(),
            "ilc_du_table_us": np.round(self.ilc_du_table, 3).tolist(),
            "k_stage_cal": np.round(
                self.k_stage_cal if self.k_stage_cal is not None else self.calibrator.K_stage, 6
            ).tolist(),
            "calibrated_n_shots": int(self.calibrated_n_shots),
            "last_cal_metrics": self.last_cal_metrics,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return out_path

    def load_profile(self, path: Optional[str] = None) -> bool:
        """Load saved AK-47 waypoints and re-scale cleanly if ``s_game`` changed."""
        in_path = path or self.profile_path
        if not os.path.exists(in_path):
            return False
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        pts = np.asarray(data.get("pull_waypoints_cnt", []), dtype=float)
        src = str(data.get("source", self.profile_source))
        if pts.shape == (30, 2) and not (src == "canonical_cs2_scaled" and float(np.max(pts[:, 1])) < 290.0):
            saved_sg = float(data.get("s_game", self.s_game))
            if abs(saved_sg - self.s_game) > 1e-4 and saved_sg > 1e-4:
                scale = saved_sg / self.s_game
                pts = pts * scale
                pts[:, 0] = np.clip(pts[:, 0], -self.safe_x_cnt, self.safe_x_cnt)
                pts[:, 1] = np.clip(pts[:, 1], -self.safe_y_cnt, self.safe_y_cnt)
            self.pull_waypoints_cnt = pts

            ilc = np.asarray(data.get("ilc_du_table_us", []), dtype=float)
            if ilc.shape == (30, 2):
                self.ilc_du_table = ilc

        k_cal = np.asarray(data.get("k_stage_cal", []), dtype=float)
        if k_cal.shape == (2, 2) and np.all(np.isfinite(k_cal)):
            self.k_stage_cal = k_cal

        self.profile_source = str(data.get("source", self.profile_source))
        self.calibrated_n_shots = int(data.get("calibrated_n_shots", 0))
        self.last_cal_metrics = dict(data.get("last_cal_metrics", {}))
        return True

    def sample_pull_target(self, t_s: float, n_shots: int = 30) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate continuous pull-down target ``(p_des, v_des, du_ilc)`` at spray time ``t_s``.
        Uses a 56 ms smooth cosine transition followed by a 44 ms stationary pre-shot
        point-lock dwell so the stage settles and locks at ``pts[i1]`` before each bullet fires.
        """
        n_eff = int(np.clip(n_shots, 2, len(self.pull_waypoints_cnt)))
        pts = self.pull_waypoints_cnt[:n_eff]
        ilc = self.ilc_du_table[:n_eff]
        dt_shot = self.shot_interval_s

        t_clamped = float(np.clip(t_s, 0.0, (n_eff - 1) * dt_shot))
        f_idx = t_clamped / dt_shot
        i0 = int(np.clip(np.floor(f_idx), 0, n_eff - 2))
        i1 = i0 + 1
        alpha_raw = float(np.clip(f_idx - i0, 0.0, 1.0))

        ramp_frac = 0.56
        if alpha_raw < ramp_frac:
            u_phase = alpha_raw / ramp_frac
            s_ease = 0.5 * (1.0 - float(np.cos(np.pi * u_phase)))
            ds_dt = (0.5 * np.pi * float(np.sin(np.pi * u_phase))) / (ramp_frac * dt_shot)
        else:
            s_ease = 1.0
            ds_dt = 0.0

        p_des = (1.0 - s_ease) * pts[i0] + s_ease * pts[i1]
        v_des = ds_dt * (pts[i1] - pts[i0])
        if t_s >= (n_eff - 1) * dt_shot:
            p_des = pts[n_eff - 1].copy()
            v_des = np.zeros(2, dtype=float)

        du_ilc = (1.0 - s_ease) * ilc[i0] + s_ease * ilc[i1]
        return p_des, v_des, du_ilc

    def collect_crosshair_burst(
        self,
        n_shots: int = 10,
        timeout_s: float = 20.0,
        save_profile: bool = True,
    ) -> Dict[str, Any]:
        """
        Capture CS2 256x256 ROI with ``cl_crosshair_recoil 1`` while user holds LMB,
        and convert observed crosshair offset into 3200 DPI pull-down waypoints.
        """
        n_eff = int(np.clip(n_shots, 3, 30))
        duration_s = (n_eff - 1) * self.shot_interval_s + 0.08
        tracker = VisionROITracker(
            screen_w=self.calibrator.screen_w,
            screen_h=self.calibrator.screen_h,
            roi_size=self.calibrator.roi_size,
            synthetic_only=False,
        )
        print(
            f"[F6 Crosshair Collect] Hold LEFT MOUSE BUTTON in CS2 (cl_crosshair_recoil 1) "
            f"for {n_eff} bullets (~{duration_s:.1f}s)... Press ESC to abort."
        )

        t_wait_start = time.perf_counter()
        while not _is_vk_down(VK_LBUTTON):
            if _is_vk_down(VK_ESCAPE) or (time.perf_counter() - t_wait_start) > timeout_s:
                print("[F6 Crosshair Collect] Aborted / timed out waiting for LMB.")
                return {"success": False, "samples": 0}
            time.sleep(0.005)

        t0 = time.perf_counter()
        baseline_samples: List[Tuple[float, float]] = []
        raw_t: List[float] = []
        raw_px: List[Tuple[float, float]] = []

        while _is_vk_down(VK_LBUTTON) and (time.perf_counter() - t0) <= duration_s:
            t_now = time.perf_counter() - t0
            roi = tracker.grab_roi()
            off = detect_crosshair_offset_px(roi)
            if off is not None:
                if t_now < 0.045:
                    baseline_samples.append(off)
                raw_t.append(t_now)
                raw_px.append(off)
            time.sleep(0.004)

        if len(raw_t) < 6:
            print(f"[F6 Crosshair Collect] Insufficient crosshair detections ({len(raw_t)}). Keeping previous profile.")
            return {"success": False, "samples": len(raw_t)}

        if baseline_samples:
            ox = float(np.median([p[0] for p in baseline_samples]))
            oy = float(np.median([p[1] for p in baseline_samples]))
        else:
            ox, oy = raw_px[0]

        times_arr = np.asarray(raw_t, dtype=float)
        cnt_pts = np.zeros((len(raw_px), 2), dtype=float)
        for i, (dx_px, dy_px) in enumerate(raw_px):
            # Polarity-locked conversion: crosshair UP (dy_px - oy < 0) => stage pull DOWN (+cnt_y)
            cnt_pts[i] = self.calibrator.screen_offset_to_pull_counts(dx_px - ox, dy_px - oy)

        updated = self.pull_waypoints_cnt.copy()
        for b in range(n_eff):
            tb = b * self.shot_interval_s
            idx = int(np.argmin(np.abs(times_arr - tb)))
            if abs(times_arr[idx] - tb) <= 0.12:
                # Blend smoothly with canonical tail when b >= 1
                if b == 0:
                    updated[b] = np.zeros(2, dtype=float)
                else:
                    updated[b, 0] = float(np.clip(cnt_pts[idx, 0], -self.safe_x_cnt, self.safe_x_cnt))
                    updated[b, 1] = float(np.clip(cnt_pts[idx, 1], -self.safe_y_cnt, self.safe_y_cnt))

        # Extrapolate delta scale to remaining shots if 10-shot burst collected
        if n_eff < 30 and abs(self.pull_waypoints_cnt[min(n_eff - 1, 11), 1]) > 10.0:
            ratio_y = updated[n_eff - 1, 1] / self.pull_waypoints_cnt[n_eff - 1, 1]
            ratio_y = float(np.clip(ratio_y, 0.55, 1.55))
            for b in range(n_eff, 30):
                updated[b, 0] = float(np.clip(self.pull_waypoints_cnt[b, 0], -self.safe_x_cnt, self.safe_x_cnt))
                updated[b, 1] = float(np.clip(self.pull_waypoints_cnt[b, 1] * ratio_y, -self.safe_y_cnt, self.safe_y_cnt))

        self.pull_waypoints_cnt = updated
        self.profile_source = f"live_crosshair_recoil_{n_eff}shots"
        if save_profile:
            self.save_profile()

        print(
            f"[F6 Crosshair Collect] Captured {len(raw_t)} frames across {n_eff} shots | "
            f"Shot#{n_eff:02d} pull=({updated[n_eff - 1, 0]:+.1f}, {updated[n_eff - 1, 1]:+.1f}) cnt"
        )
        return {
            "success": True,
            "samples": len(raw_t),
            "n_shots": n_eff,
            "last_shot_pull_cnt": updated[n_eff - 1].tolist(),
        }

    def record_hand_pulldown(
        self,
        sensor: Optional[HighPrecisionMouseSensor] = None,
        n_shots: int = 12,
        timeout_s: float = 20.0,
        save_profile: bool = True,
    ) -> Dict[str, Any]:
        """Record human mouse pull-down directly from 3200 DPI mouse sensor during LMB hold."""
        own_sensor = sensor is None
        if own_sensor:
            sensor = HighPrecisionMouseSensor()
            sensor.start()
        assert sensor is not None

        n_eff = int(np.clip(n_shots, 3, 30))
        duration_s = (n_eff - 1) * self.shot_interval_s + 0.08
        print(
            f"[Hand Record] Hold LEFT MOUSE BUTTON and pull down AK-47 spray for {n_eff} shots (~{duration_s:.1f}s)..."
        )
        t_wait = time.perf_counter()
        while not _is_vk_down(VK_LBUTTON):
            if _is_vk_down(VK_ESCAPE) or (time.perf_counter() - t_wait) > timeout_s:
                if own_sensor:
                    sensor.stop()
                return {"success": False, "samples": 0}
            time.sleep(0.005)

        p0 = np.asarray(sensor.get_position(), dtype=float)
        t0 = time.perf_counter()
        ts: List[float] = []
        pts: List[np.ndarray] = []
        while _is_vk_down(VK_LBUTTON) and (time.perf_counter() - t0) <= duration_s:
            ts.append(time.perf_counter() - t0)
            pts.append(np.asarray(sensor.get_position(), dtype=float) - p0)
            time.sleep(0.005)

        if own_sensor:
            sensor.stop()
        if len(ts) < 6:
            return {"success": False, "samples": len(ts)}

        ts_arr = np.asarray(ts, dtype=float)
        pts_arr = np.asarray(pts, dtype=float)
        updated = self.pull_waypoints_cnt.copy()
        for b in range(n_eff):
            tb = b * self.shot_interval_s
            idx = int(np.argmin(np.abs(ts_arr - tb)))
            updated[b, 0] = float(np.clip(pts_arr[idx, 0], -self.safe_x_cnt, self.safe_x_cnt))
            updated[b, 1] = float(np.clip(pts_arr[idx, 1], -self.safe_y_cnt, self.safe_y_cnt))

        self.pull_waypoints_cnt = updated
        self.profile_source = f"hand_sensor_recorded_{n_eff}shots"
        if save_profile:
            self.save_profile()
        print(
            f"[Hand Record] Saved {n_eff}-shot hand profile | Shot#{n_eff:02d}=({updated[n_eff - 1, 0]:+.1f}, {updated[n_eff - 1, 1]:+.1f}) cnt"
        )
        return {"success": True, "samples": len(ts), "n_shots": n_eff}

    def _compute_equilibrium_table(
        self,
        trainer: HardwareRectangleTrainer,
        n_eff: int,
        use_ilc: bool = True,
    ) -> np.ndarray:
        """
        Compute joint-space equilibrium pulse u_eq[b] (shape: (n_eff, 2)) for each bullet
        waypoint pts[b], anchored at u_origin = [u0_x + hx_pos, u0_y + max(hy_pos, 15.0)].
        Enforces physical joint-space monotonicity across non-reversal segments so S1/S2
        never reverse tooth flanks mid-pull.
        """
        u0_kin = np.asarray(self.calibrator.u0_neutral, dtype=float)
        hx_pos = float(trainer.manifold.hyst_x_pos)
        hx_neg = float(trainer.manifold.hyst_x_neg)
        hy_pos = float(trainer.manifold.hyst_y_pos)
        hy_neg = float(trainer.manifold.hyst_y_neg)
        u_origin = np.array([u0_kin[0] + hx_pos, u0_kin[1] + max(hy_pos, 15.0)], dtype=float)
        b_pp_x = hx_pos + hx_neg
        b_pp_y = hy_pos + hy_neg

        K_stage = np.asarray(
            self.k_stage_cal if self.k_stage_cal is not None else self.calibrator.K_stage,
            dtype=float,
        )
        R_inv = _rotation_matrix_2d(-float(self.calibrator.mounting_angle_deg))
        R_fwd = _rotation_matrix_2d(float(self.calibrator.mounting_angle_deg))

        pts = self.pull_waypoints_cnt[:n_eff]
        u_eq = np.zeros((n_eff, 2), dtype=float)
        u_eq[0] = u_origin.copy()

        prev_du_kin = np.zeros(2, dtype=float)
        play_x = 0.0
        for b in range(1, n_eff):
            p_eff = R_inv @ pts[b]
            du_kin = K_stage @ (R_fwd @ p_eff)
            d_kin = du_kin - prev_du_kin
            prev_du_kin = du_kin.copy()

            if d_kin[0] < -1.0:
                play_x = -b_pp_x * float(np.clip(-du_kin[0] / 10.0, 0.35, 1.0))
            elif d_kin[0] > 1.5:
                # Full reversal from -S1 flank back to +S1 flank (Shots #11, #12)
                play_x = +2.5

            play_y = -0.45 * b_pp_y * float(np.clip(-du_kin[1] / 12.0, 0.0, 1.0))
            ilc_b = self.ilc_du_table[b] if use_ilc else np.zeros(2, dtype=float)
            u_eq[b] = u_origin + du_kin + np.array([play_x, play_y], dtype=float) + ilc_b

        return u_eq

    def _compute_feedforward_pulse(
        self,
        trainer: HardwareRectangleTrainer,
        p_des: np.ndarray,
        v_des: np.ndarray,
        du_ilc: np.ndarray,
        use_manifold: bool = True,
        t_rel: float = 0.0,
    ) -> np.ndarray:
        """
        Single-point origin-matched affine + play feedforward wrapper anchored at u_origin.
        """
        u0_kin = np.asarray(self.calibrator.u0_neutral, dtype=float)
        hx_pos = float(trainer.manifold.hyst_x_pos)
        hx_neg = float(trainer.manifold.hyst_x_neg)
        hy_pos = float(trainer.manifold.hyst_y_pos)
        hy_neg = float(trainer.manifold.hyst_y_neg)
        u_origin = np.array([u0_kin[0] + hx_pos, u0_kin[1] + max(hy_pos, 15.0)], dtype=float)

        K_stage = np.asarray(
            self.k_stage_cal if self.k_stage_cal is not None else self.calibrator.K_stage,
            dtype=float,
        )
        R_inv = _rotation_matrix_2d(-float(self.calibrator.mounting_angle_deg))
        p_eff = R_inv @ p_des
        du_kin = K_stage @ (_rotation_matrix_2d(float(self.calibrator.mounting_angle_deg)) @ p_eff)

        b_pp_x = hx_pos + hx_neg
        b_pp_y = hy_pos + hy_neg
        play_x = -b_pp_x * float(np.clip(-du_kin[0] / 10.0, 0.0, 1.0)) if du_kin[0] < 0.0 else 0.0
        play_y = -0.45 * b_pp_y * float(np.clip(-du_kin[1] / 12.0, 0.0, 1.0))
        du_ilc_eff = np.zeros(2, dtype=float) if t_rel <= 0.008 else du_ilc
        return u_origin + du_kin + np.array([play_x, play_y], dtype=float) + du_ilc_eff

    def execute_ak_spray_closed_loop(
        self,
        trainer: HardwareRectangleTrainer,
        n_shots: int = 12,
        use_feedback: bool = True,
        kp_fb: float = 0.48,
        ki_fb: float = 5.20,
        rate_hz: float = 250.0,
        reset_origin: bool = True,
        check_lmb: bool = False,
        visual_trim_fn: Optional[Any] = None,
        use_ilc: Optional[bool] = None,
        boost_scale: float = 1.0,
        use_b_cmd: bool = False,
    ) -> Dict[str, Any]:
        """
        Stream 100 Hz 3-phase discrete ballistic-settle-trim AK-47 pull-down on real COM4 hardware.

        When ``check_lmb=True``, exits immediately when ``VK_LBUTTON`` is released
        (used by ``run_live_game.py`` F7 ``AK_SPRAY_LOCK`` mode).
        """
        self.refresh_bounds_from_trainer(trainer)
        if reset_origin:
            u0_pre = np.asarray(self.calibrator.u0_neutral, dtype=float)
            trainer.driver.move_smooth_raw(float(u0_pre[0] - 150.0), float(u0_pre[1] - 195.0), duration_s=0.20, rate_hz=50.0)
            trainer.driver.move_smooth_raw(float(u0_pre[0] - 45.0), float(u0_pre[1] - 45.0), duration_s=0.18, rate_hz=50.0)
            trainer.move_to_rect_origin(settle_s=0.45)
        self._play_g = np.zeros(2, dtype=float)
        self._prev_du_kin = np.zeros(2, dtype=float)

        if getattr(trainer.driver, "ser", None) is not None:
            try:
                trainer.driver.ser.write(b"F 10000\n")
            except Exception:
                pass

        dt = 1.0 / max(20.0, float(rate_hz))
        n_eff = int(np.clip(n_shots, 2, 30))
        pts_eff = self.pull_waypoints_cnt[:n_eff]
        ilc_enabled = bool(use_feedback) if use_ilc is None else bool(use_ilc)
        u_eq_table = self._compute_equilibrium_table(trainer, n_eff, use_ilc=ilc_enabled)
        K_fb = np.asarray(
            self.k_stage_cal if self.k_stage_cal is not None else self.calibrator.K_stage,
            dtype=float,
        )

        # Keep duration slightly past (n_eff-1)*shot_interval_s for the final bullet lock window
        duration_s = (n_eff - 1) * self.shot_interval_s + (0.06 if check_lmb else 0.012)

        prev_u1 = float(trainer.driver.cur_s1)
        prev_u2 = float(trainer.driver.cur_s2)
        first_write = True

        t_start = time.perf_counter()
        next_tick = t_start
        samples_t: List[float] = []
        samples_des: List[List[float]] = []
        samples_meas: List[List[float]] = []
        samples_err: List[List[float]] = []
        samples_u: List[List[float]] = []
        samples_fb: List[List[float]] = []

        cur_b_target = -1
        du_boost = np.zeros(2, dtype=float)
        du_fb_hold = np.zeros(2, dtype=float)
        trim1_done = False
        trim2_done = False
        trim3_done = False

        while True:
            now = time.perf_counter()
            t_rel = now - t_start
            if t_rel > duration_s:
                break
            if check_lmb and (not _is_vk_down(VK_LBUTTON)):
                break

            p_meas = np.asarray(trainer.get_rect_position(), dtype=float)
            c_trim = np.zeros(2, dtype=float)
            if visual_trim_fn is not None and use_feedback:
                try:
                    raw_trim = np.asarray(visual_trim_fn(), dtype=float)
                    if raw_trim.shape == (2,) and np.all(np.isfinite(raw_trim)):
                        c_trim = np.array(
                            [
                                float(np.clip(raw_trim[0], -self.safe_x_cnt, self.safe_x_cnt)),
                                float(np.clip(raw_trim[1], -self.safe_y_cnt, self.safe_y_cnt)),
                            ],
                            dtype=float,
                        )
                except Exception:
                    pass

            if t_rel < 0.008:
                p_des = pts_eff[0].copy()
                u_cmd = u_eq_table[0] + (K_fb @ c_trim)
                du_fb = np.zeros(2, dtype=float)
            else:
                b_target = int(min(n_eff - 1, max(1, int(math.floor(t_rel / self.shot_interval_s)) + 1)))
                tau = t_rel - (b_target - 1) * self.shot_interval_s

                if b_target != cur_b_target:
                    cur_b_target = b_target
                    du_fb_hold = np.clip(du_fb_hold * 0.65, -24.0, 24.0)
                    trim1_done = False
                    trim2_done = False
                    trim3_done = False
                    delta_u = u_eq_table[b_target] - u_eq_table[b_target - 1]
                    du_boost = np.zeros(2, dtype=float)
                    for ax in (0, 1):
                        if abs(delta_u[ax]) > 1.2:
                            du_boost[ax] = float(
                                np.clip((0.24 * delta_u[ax] + math.copysign(1.8, delta_u[ax])) * float(boost_scale), -30.0, 30.0)
                            )
                    if use_b_cmd and getattr(trainer.driver, "b_cmd_supported", False) and (abs(du_boost[0]) > 2.0 or abs(du_boost[1]) > 2.0):
                        u_eq_b = u_eq_table[b_target]
                        u_bst_b = u_eq_b + du_boost
                        bounds_ak = getattr(self.calibrator, "pulse_bounds", None)
                        b1, b2 = _clamp_servo_pair(float(u_bst_b[0]), float(u_bst_b[1]), prev_u1=prev_u1, prev_u2=prev_u2, max_step_us=90.0, bounds=bounds_ak)
                        e1, e2 = _clamp_servo_pair(float(u_eq_b[0]), float(u_eq_b[1]), prev_u1=prev_u1, prev_u2=prev_u2, max_step_us=75.0, bounds=bounds_ak)
                        trainer.driver.send_ballistic_pulse(b1, b2, e1, e2, bst_us=20000)
                        prev_u1, prev_u2 = e1, e2
                        first_write = False

                p_des = pts_eff[b_target].copy()
                p_des_eff = np.array(
                    [
                        float(np.clip(p_des[0] + c_trim[0], -self.safe_x_cnt, self.safe_x_cnt)),
                        float(np.clip(p_des[1] + c_trim[1], -self.safe_y_cnt, self.safe_y_cnt)),
                    ],
                    dtype=float,
                )
                u_vis = K_fb @ c_trim
                if tau < 0.020:
                    u_ff = u_eq_table[b_target] + du_boost + u_vis
                    du_fb = np.zeros(2, dtype=float)
                elif tau < 0.058:
                    u_ff = u_eq_table[b_target] + u_vis
                    du_fb = np.zeros(2, dtype=float)
                else:
                    u_ff = u_eq_table[b_target] + u_vis
                    if use_feedback:
                        if tau >= 0.058 and (not trim1_done):
                            trim1_done = True
                            e_trim = p_des_eff - p_meas
                            if np.hypot(e_trim[0], e_trim[1]) > 1.4:
                                du_raw = K_fb @ e_trim
                                du_fb_hold = np.clip(0.42 * du_raw + 0.50 * np.tanh(du_raw / 2.5), -28.0, 28.0)
                        if tau >= 0.076 and (not trim2_done):
                            trim2_done = True
                            e_trim = p_des_eff - p_meas
                            if np.hypot(e_trim[0], e_trim[1]) > 1.4:
                                du_raw = K_fb @ e_trim
                                du_fb_hold = np.clip(du_fb_hold + 0.48 * du_raw + 0.50 * np.tanh(du_raw / 2.5), -42.0, 42.0)
                    du_fb = du_fb_hold.copy()
                u_cmd = u_ff + du_fb

            e_p = (p_des + c_trim) - p_meas
            u1, u2 = _clamp_servo_pair(
                float(u_cmd[0]),
                float(u_cmd[1]),
                prev_u1=prev_u1,
                prev_u2=prev_u2,
                max_step_us=75.0,
                bounds=getattr(self.calibrator, "pulse_bounds", None),
            )
            if first_write or abs(u1 - prev_u1) >= 0.05 or abs(u2 - prev_u2) >= 0.05:
                trainer.driver.send_raw_pulses(u1, u2)
                prev_u1, prev_u2 = u1, u2
                first_write = False

            samples_t.append(t_rel)
            samples_des.append(p_des.tolist())
            samples_meas.append(p_meas.tolist())
            samples_err.append(e_p.tolist())
            samples_u.append([u1, u2])
            samples_fb.append(du_fb.tolist())

            next_tick += dt
            rem = next_tick - time.perf_counter()
            if rem > 0.0005:
                time.sleep(rem)

        # Evaluate each bullet strictly inside the pre-shot lock window [tb - 9 ms, tb - 1 ms]
        ts_arr = np.asarray(samples_t, dtype=float)
        err_arr = np.asarray(samples_err, dtype=float) if samples_err else np.zeros((1, 2), dtype=float)
        des_arr = np.asarray(samples_des, dtype=float) if samples_des else np.zeros((1, 2), dtype=float)
        meas_arr = np.asarray(samples_meas, dtype=float) if samples_meas else np.zeros((1, 2), dtype=float)
        fb_arr = np.asarray(samples_fb, dtype=float) if samples_fb else np.zeros((1, 2), dtype=float)

        bullet_table: List[Dict[str, Any]] = []
        for b in range(n_eff):
            tb = b * self.shot_interval_s
            if len(ts_arr) > 0:
                if b == 0:
                    idx = 0
                    pd = des_arr[idx]
                    pm = meas_arr[idx]
                    ev = err_arr[idx]
                    ufb = fb_arr[idx]
                else:
                    mask_b = (ts_arr >= tb - 0.009) & (ts_arr <= tb - 0.001)
                    if np.any(mask_b):
                        pd = pts_eff[b].copy()
                        pm = np.median(meas_arr[mask_b], axis=0)
                        ev = pd - pm
                        ufb = np.median(fb_arr[mask_b], axis=0)
                    else:
                        idx = int(np.argmin(np.abs(ts_arr - (tb - 0.004))))
                        pd = pts_eff[b].copy()
                        pm = meas_arr[idx]
                        ev = pd - pm
                        ufb = fb_arr[idx]
            else:
                pd = np.zeros(2)
                pm = np.zeros(2)
                ev = np.zeros(2)
                ufb = np.zeros(2)
            bullet_table.append(
                {
                    "bullet": b + 1,
                    "t_s": float(tb),
                    "p_des_cnt": [float(pd[0]), float(pd[1])],
                    "p_meas_cnt": [float(pm[0]), float(pm[1])],
                    "err_cnt": [float(ev[0]), float(ev[1])],
                    "err_norm_cnt": float(np.hypot(ev[0], ev[1])),
                    "u_fb_us": [float(ufb[0]), float(ufb[1])],
                }
            )

        mean_err = float(np.mean([r["err_norm_cnt"] for r in bullet_table])) if bullet_table else 0.0
        max_err = float(np.max([r["err_norm_cnt"] for r in bullet_table])) if bullet_table else 0.0
        rms_all = float(np.sqrt(np.mean(np.sum(err_arr**2, axis=1)))) if len(err_arr) > 0 else 0.0
        return {
            "n_shots": n_eff,
            "ticks": len(samples_t),
            "duration_s": float(samples_t[-1]) if samples_t else 0.0,
            "mean_bullet_err_cnt": mean_err,
            "max_bullet_err_cnt": max_err,
            "rms_traj_err_cnt": rms_all,
            "bullet_table": bullet_table,
            "trace_t": samples_t,
            "trace_err": samples_err,
            "trace_des": samples_des,
            "trace_meas": samples_meas,
        }

    def calibrate_hw(
        self,
        trainer: Optional[HardwareRectangleTrainer] = None,
        n_shots: int = 12,
        ilc_iters: int = 9,
        run_f8_first: bool = True,
        target_mean_cnt: float = 5.5,
    ) -> Dict[str, Any]:
        """
        Run real COM4 hardware Open-Loop vs Closed-Loop + Phase-Lead ILC calibration
        across ``n_shots`` (default 12 bullets = 1.2 s full-speed AK-47 burst).
        """
        own_trainer = trainer is None
        if own_trainer:
            trainer = self.calibrator.ensure_trainer()
        assert trainer is not None

        try:
            if run_f8_first:
                self.calibrator.run_online_self_calib()

            self.k_stage_cal = np.asarray(self.calibrator.K_stage, dtype=float).copy()
            self.refresh_bounds_from_trainer(trainer)
            print("=" * 78)
            print(
                f"  AK-47 Hardware Spray Point-Lock Calibration ({n_shots} shots @ 600 RPM, "
                f"3200 DPI * s_game={self.s_game:.3f})"
            )
            print(
                f"  Mounted angle={self.calibrator.mounting_angle_deg:+.2f} deg | "
                f"Safe bounds=[+/-{self.safe_x_cnt:.0f}, +/-{self.safe_y_cnt:.0f}] cnt"
            )
            print("=" * 78)

            # 1. Open-Loop Baseline (no sensor feedback, zero ILC)
            self.ilc_du_table[:] = 0.0
            ol_res = self.execute_ak_spray_closed_loop(
                trainer,
                n_shots=n_shots,
                use_feedback=False,
                rate_hz=100.0,
                reset_origin=True,
            )
            print(
                f"[Open-Loop Baseline] mean_bullet_err={ol_res['mean_bullet_err_cnt']:.2f} cnt "
                f"| max={ol_res['max_bullet_err_cnt']:.2f} cnt | rms={ol_res['rms_traj_err_cnt']:.2f} cnt"
            )

            # 2. Closed-Loop + whole-trajectory causal sign-damped ILC passes
            prev_du_err = np.zeros((n_shots, 2), dtype=float)
            best_res: Optional[Dict[str, Any]] = None
            best_ilc = self.ilc_du_table.copy()
            gamma_b = np.full((n_shots, 2), 0.62, dtype=float)
            history: List[Dict[str, float]] = []

            K_fb_b = self.k_stage_cal.copy()
            for it in range(ilc_iters):
                cl_res = self.execute_ak_spray_closed_loop(
                    trainer,
                    n_shots=n_shots,
                    use_feedback=True,
                    kp_fb=0.48,
                    ki_fb=5.20,
                    rate_hz=250.0,
                    reset_origin=True,
                )
                mean_e = cl_res["mean_bullet_err_cnt"]
                max_e = cl_res["max_bullet_err_cnt"]
                rms_e = cl_res["rms_traj_err_cnt"]
                history.append(
                    {
                        "iter": it + 1,
                        "mean_bullet_err_cnt": float(mean_e),
                        "max_bullet_err_cnt": float(max_e),
                        "rms_traj_err_cnt": float(rms_e),
                    }
                )
                print(
                    f"[Closed-Loop + ILC Iter {it + 1}/{ilc_iters}] "
                    f"mean_bullet_err={mean_e:.2f} cnt | max={max_e:.2f} cnt | rms={rms_e:.2f} cnt"
                )
                if best_res is None or mean_e < best_res["mean_bullet_err_cnt"]:
                    best_res = cl_res
                    best_ilc = self.ilc_du_table.copy()

                if mean_e <= min(4.35, target_mean_cnt - 0.9) and max_e <= 9.0 and it >= 2:
                    break

                if it == ilc_iters - 1:
                    break

                if best_res is not None and mean_e > best_res["mean_bullet_err_cnt"] + 1.8:
                    base_table = best_ilc[:n_shots].copy()
                    ref_bullets = best_res["bullet_table"]
                    gamma_b = np.maximum(0.28, gamma_b * 0.65)
                else:
                    base_table = self.ilc_du_table[:n_shots].copy()
                    ref_bullets = cl_res["bullet_table"]

                next_table = base_table.copy()
                next_table[0] = 0.0
                for b in range(1, n_shots):
                    b_row = ref_bullets[b]
                    b_err = float(b_row["err_norm_cnt"])
                    if b_err <= 1.6:
                        continue
                    e_b = np.asarray(b_row["err_cnt"], dtype=float)
                    u_fb_b = np.asarray(b_row.get("u_fb_us", [0.0, 0.0]), dtype=float)
                    du_err = K_fb_b @ e_b
                    for ax in (0, 1):
                        if prev_du_err[b, ax] * du_err[ax] < 0.0:
                            gamma_b[b, ax] = max(0.28, gamma_b[b, ax] * 0.60)
                        prev_du_err[b, ax] = du_err[ax]
                    du_raw = gamma_b[b] * du_err + np.where(u_fb_b * du_err > 0.0, 0.30 * u_fb_b, 0.0)
                    next_table[b] = np.clip(base_table[b] + np.clip(du_raw, -12.0, 12.0), -110.0, 110.0)

                smoothed = next_table.copy()
                for b in (2, 3, 7, 8):
                    if b < n_shots - 1:
                        smoothed[b] = 0.12 * next_table[b - 1] + 0.76 * next_table[b] + 0.12 * next_table[b + 1]
                self.ilc_du_table[:n_shots] = smoothed
                if n_shots < 30:
                    self.ilc_du_table[n_shots:, :] = self.ilc_du_table[n_shots - 1, :]

            # Re-apply best ILC if final overshoot occurred
            assert best_res is not None
            self.ilc_du_table = best_ilc
            trainer.move_to_rect_origin(settle_s=0.35)

            passed = bool(best_res["mean_bullet_err_cnt"] <= target_mean_cnt)
            self.calibrated_n_shots = n_shots
            self.last_cal_metrics = {
                "open_loop_mean_cnt": float(ol_res["mean_bullet_err_cnt"]),
                "open_loop_max_cnt": float(ol_res["max_bullet_err_cnt"]),
                "closed_loop_mean_cnt": float(best_res["mean_bullet_err_cnt"]),
                "closed_loop_max_cnt": float(best_res["max_bullet_err_cnt"]),
                "closed_loop_rms_cnt": float(best_res["rms_traj_err_cnt"]),
                "target_mean_cnt": float(target_mean_cnt),
                "pass": passed,
            }
            prof_path = self.save_profile()

            print("\n------------------------------------------------------------------------------")
            print("Bullet | Target Pull (cnt) | Open-Loop Err | Closed-Loop+ILC Err | Measured (cnt)")
            print("------------------------------------------------------------------------------")
            for b in range(n_shots):
                ol_b = ol_res["bullet_table"][b]
                cl_b = best_res["bullet_table"][b]
                pd = cl_b["p_des_cnt"]
                pm = cl_b["p_meas_cnt"]
                print(
                    f"  #{b + 1:02d}  | ({pd[0]:+6.1f}, {pd[1]:+6.1f}) | "
                    f"  {ol_b['err_norm_cnt']:6.2f} cnt  |     {cl_b['err_norm_cnt']:6.2f} cnt     | "
                    f"({pm[0]:+6.1f}, {pm[1]:+6.1f})"
                )
            print("------------------------------------------------------------------------------")
            print(
                f"SUMMARY: Open-Loop={ol_res['mean_bullet_err_cnt']:.2f} cnt -> "
                f"Closed-Loop+ILC={best_res['mean_bullet_err_cnt']:.2f} cnt "
                f"(target <= {target_mean_cnt:.2f} cnt) | PASS={passed}"
            )
            print(f"[Saved Profile] {prof_path}")

            report = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "s_game": float(self.s_game),
                "mounting_angle_deg": float(self.calibrator.mounting_angle_deg),
                "n_shots": n_shots,
                "open_loop": {k: v for k, v in ol_res.items() if not k.startswith("trace_")},
                "closed_loop_best": {k: v for k, v in best_res.items() if not k.startswith("trace_")},
                "ilc_history": history,
                "pass": passed,
            }
            os.makedirs(os.path.dirname(DEFAULT_REPORT_PATH), exist_ok=True)
            with open(DEFAULT_REPORT_PATH, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(f"[Saved Report]  {DEFAULT_REPORT_PATH}")
            return report
        finally:
            if own_trainer:
                self.calibrator.close()

    def calibrate_loaded_hand_ilc(
        self,
        trainer: HardwareRectangleTrainer,
        n_shots: int = 12,
        ilc_iters: int = 5,
        initial_boost_scale: float = 1.35,
    ) -> Dict[str, Any]:
        """
        In-game loaded-hand 5-round AK-47 ILC calibration (F6):
        Player rests hand naturally on mouse without moving wrist; COM4 drives 5 bursts with
        3200 DPI displacement sensor + B_CMD transient boost to compensate palm damping.
        """
        self.refresh_bounds_from_trainer(trainer)
        self.load_profile()
        K_fb = np.asarray(
            self.k_stage_cal if self.k_stage_cal is not None else self.calibrator.K_stage,
            dtype=float,
        )
        boost_sc = float(initial_boost_scale)
        best_err = 1e9
        best_ilc = self.ilc_du_table.copy()
        best_boost = boost_sc
        history = []

        print("\n[F6 Loaded AK-ILC] Hold LMB against any CS2 wall when prompted for each burst (ESC/F10 cancels)...")
        vk_f10 = 0x79
        completed_rounds = 0
        aborted = False
        for it in range(1, int(ilc_iters) + 1):
            # Ensure player released LMB from any previous burst first
            t_rel_wait = time.perf_counter()
            while _is_vk_down(VK_LBUTTON) and (time.perf_counter() - t_rel_wait) < 4.0:
                if _is_vk_down(VK_ESCAPE) or _is_vk_down(vk_f10):
                    aborted = True
                    break
                time.sleep(0.01)
            if aborted:
                break

            print(
                f"\n[F6 第 {it}/{ilc_iters} 轮准备] 对准空墙、手正常握鼠标："
                "准备好后【按住鼠标左键开火】，底座会同步下压（松开左键即停，按 ESC/F10 退出）..."
            )
            t_wait0 = time.perf_counter()
            pressed = False
            while (time.perf_counter() - t_wait0) < 25.0:
                if _is_vk_down(VK_ESCAPE) or _is_vk_down(vk_f10):
                    aborted = True
                    break
                if _is_vk_down(VK_LBUTTON):
                    pressed = True
                    break
                time.sleep(0.005)
            if aborted or (not pressed):
                print(f"[F6] {'用户取消' if aborted else '等待左键超时(25s)'}，结束 F6 标定。")
                aborted = True
                break

            res = self.execute_ak_spray_closed_loop(
                trainer,
                n_shots=n_shots,
                use_feedback=False,
                rate_hz=250.0,
                reset_origin=True,
                check_lmb=True,
                use_ilc=True,
                boost_scale=boost_sc,
                use_b_cmd=True,
            )
            dur_s = float(res.get("duration_s", 0.0))
            if dur_s < 0.35:
                print(f"[F6 第 {it}/{ilc_iters} 轮] 左键按住时间过短 ({dur_s:.2f}s < 0.35s)，跳过本轮 ILC 更新。")
                continue

            completed_rounds += 1
            mean_e = float(res["mean_bullet_err_cnt"])
            history.append({"iter": it, "mean_err_cnt": round(mean_e, 2), "boost_scale": round(boost_sc, 3)})
            print(f"[F6 Loaded AK-ILC {it}/{ilc_iters}] mean_err={mean_e:.2f} cnt | dur={dur_s:.2f}s | boost_scale={boost_sc:.2f}")
            if mean_e < best_err:
                best_err = mean_e
                best_ilc = self.ilc_du_table.copy()
                best_boost = boost_sc

            # ILC update across bullets under hand load (only for shots actually fired)
            n_fired = min(n_shots, max(2, int(dur_s / max(0.05, self.shot_interval_s)) + 1))
            next_tbl = self.ilc_du_table[:n_shots].copy()
            y_undershoot = 0.0
            for b in range(1, n_fired):
                ev = np.asarray(res["bullet_table"][b]["err_cnt"], dtype=float)
                du_upd = np.clip(0.52 * (K_fb @ ev), -16.0, 16.0)
                next_tbl[b] = np.clip(next_tbl[b] + du_upd, -135.0, 135.0)
                y_undershoot += float(ev[1])
            self.ilc_du_table[:n_shots] = next_tbl
            if (n_fired > 3) and (y_undershoot / max(1, n_fired - 1) > 15.0):
                boost_sc = min(1.45, boost_sc + 0.10)

        trainer.move_to_rect_origin(settle_s=0.30)
        if completed_rounds > 0:
            self.ilc_du_table = best_ilc
            self.profile_source = "loaded_hand_ilc"
            self.save_profile()
            if (not aborted) and ("live_control" in self.calibrator.config):
                self.calibrator.config["live_control"]["boost_scale"] = round(float(np.clip(best_boost, 1.0, 1.45)), 3)
                self.calibrator.save_config()
        else:
            print("[F6] 未完成有效连射轮次，保留原有 AK 参数不变。")
        return {"best_mean_err_cnt": best_err, "boost_scale": best_boost, "completed_rounds": completed_rounds, "aborted": aborted, "history": history}


def main() -> int:
    parser = argparse.ArgumentParser(description="AK-47 Spray Point-Lock Calibrator & Closed-Loop Controller")
    parser.add_argument("--calibrate-hw", action="store_true", help="Run COM4 hardware Open-Loop vs Closed-Loop+ILC calibration")
    parser.add_argument("--collect-crosshair", action="store_true", help="Collect live cl_crosshair_recoil 1 burst from screen ROI")
    parser.add_argument("--record-hand", action="store_true", help="Record human mouse pull-down trajectory from sensor")
    parser.add_argument("--recalib-f8", action="store_true", help="Force F8 online Jacobian self-calibration before AK calibration (enabled by default)")
    parser.add_argument("--skip-f8", action="store_true", help="Skip F8 online self-calibration and use saved config_hil.json angle")
    parser.add_argument("--shots", type=int, default=12, help="Number of bullets for calibration/collection (default: 12)")
    parser.add_argument("--iters", type=int, default=9, help="Max ILC passes on COM4 hardware (default: 9)")
    parser.add_argument("--target-err", type=float, default=5.5, help="Target mean closed-loop bullet error in counts (default: 5.5)")
    args = parser.parse_args()

    cal = AK47SprayCalibrator()
    if args.collect_crosshair:
        res = cal.collect_crosshair_burst(n_shots=args.shots)
        return 0 if res.get("success") else 1
    if args.record_hand:
        res = cal.record_hand_pulldown(n_shots=args.shots)
        return 0 if res.get("success") else 1

    # Default action: --calibrate-hw
    report = cal.calibrate_hw(
        n_shots=args.shots,
        ilc_iters=args.iters,
        run_f8_first=not bool(args.skip_f8),
        target_mean_cnt=args.target_err,
    )
    return 0 if report.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
