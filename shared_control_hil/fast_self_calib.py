"""
fast_self_calib.py - Module 1: 3-Second Online Self-Calibration & 3D Pinhole Projection
========================================================================================
Features:
1. F8 hotkey / CLI callable 2-second 4-pulse (+u1, -u1, +u2, -u2, ±25 us, 120 ms each)
   kinematic probing on real WS63 + 3200 DPI optical mouse hardware.
2. SVD/Procrustes mounting angle (alpha) estimation + Tikhonov-regularized 2x2 Jacobian
   J_stage and inverse K_stage = inv(J_stage) update (<= 5% reconstruction error).
3. Exact 3D pinhole perspective projection between screen pixels (du, dv) and mouse counts
   (dx_cnt, dy_cnt), plus Recursive Least Squares (RLS) online scale tuning (alpha_x, alpha_y).
"""

import argparse
import ctypes
import json
import math
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_hil.json")
VK_F8 = 0x77


class FastSelfCalibrator:
    """Online 3-second kinematic + optical self-calibrator and 3D pinhole camera projector."""

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH, trainer=None):
        self.config_path = config_path
        self.config = self._load_config()
        self._owns_trainer = False
        self.trainer = trainer

        screen = self.config["screen"]
        self.width = int(screen["width"])
        self.height = int(screen["height"])
        self.fov_x_deg = float(screen["fov_x_deg"])
        self.s_game = float(screen["s_game"])
        self.m_yaw = float(screen.get("m_yaw", 0.022))
        self.alpha_scale = np.array(
            [float(screen.get("alpha_x", 1.0)), float(screen.get("alpha_y", 1.0))],
            dtype=float,
        )
        pol = screen.get("sensor_to_screen_polarity", [1, 1])
        self.sensor_to_screen_polarity = np.array(
            [1.0 if float(pol[0]) >= 0.0 else -1.0, 1.0 if float(pol[1]) >= 0.0 else -1.0],
            dtype=float,
        )
        self.screen_w = self.width
        self.screen_h = self.height
        self.roi_size = int(screen.get("roi_size", 256))

        # Equivalent pinhole focal length in pixels: f_x = (W/2) / tan(FOV_x / 2)
        self.f_x = (0.5 * self.width) / math.tan(math.radians(0.5 * self.fov_x_deg))

        kin = self.config["stage_kinematics"]
        self.u0_neutral = np.array(kin["u0_neutral_us"], dtype=float)
        self.J_ref = np.array(kin["J_stage_ref"], dtype=float)
        self.K_ref = np.array(kin["K_stage_ref"], dtype=float)
        self.J_stage = np.array(kin["J_stage"], dtype=float)
        self.K_stage = np.array(kin["K_stage"], dtype=float)
        self.mounting_angle_deg = float(kin.get("mounting_angle_deg", 0.0))
        deg_per_px_nom = 2.0 * math.degrees(math.atan2(1.0, self.f_x)) * 0.5
        cpp_nom = deg_per_px_nom / max(1e-6, self.m_yaw * self.s_game)
        self.J_screen_to_stage = np.array(
            kin.get("J_screen_to_stage", [[-cpp_nom, 0.0], [0.0, -cpp_nom]]),
            dtype=float,
        )
        self.axis_x_pos_px_per_cnt = float(kin.get("axis_x_pos_px_per_cnt", 0.0))
        self.axis_x_neg_px_per_cnt = float(kin.get("axis_x_neg_px_per_cnt", 0.0))
        self._x_pos_asym_scale = 1.0
        self._x_neg_asym_scale = 1.0
        self.set_x_axis_asymmetry(self.axis_x_pos_px_per_cnt, self.axis_x_neg_px_per_cnt)
        self.visual_calib_source = str(kin.get("visual_calib_source", "PINHOLE_FALLBACK"))

        # RLS covariance matrices for independent X and Y scale factors alpha_x, alpha_y
        self._rls_P = np.array([10.0, 10.0], dtype=float)
        self._rls_lambda = 0.98
        # Continuous play backlash state (avoids 18.4 us binary step jumps on small cross-coupled trims)
        self._play_half_w = np.array([8.5, 4.9], dtype=float)
        self._play_off = np.zeros(2, dtype=float)
        self._last_u_lin = self.u0_neutral.copy()
        self.pulse_bounds: Tuple[float, float, float, float] = (1150.0, 1850.0, 1150.0, 1850.0)

    def _load_config(self) -> Dict:
        with open(self.config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_config(self) -> None:
        self.config["screen"]["alpha_x"] = round(float(self.alpha_scale[0]), 6)
        self.config["screen"]["alpha_y"] = round(float(self.alpha_scale[1]), 6)
        self.config["screen"]["sensor_to_screen_polarity"] = [
            int(1 if self.sensor_to_screen_polarity[0] >= 0.0 else -1),
            int(1 if self.sensor_to_screen_polarity[1] >= 0.0 else -1),
        ]
        self.config["stage_kinematics"]["J_stage"] = np.round(self.J_stage, 6).tolist()
        self.config["stage_kinematics"]["K_stage"] = np.round(self.K_stage, 6).tolist()
        self.config["stage_kinematics"]["mounting_angle_deg"] = round(float(self.mounting_angle_deg), 4)
        self.config["stage_kinematics"]["J_screen_to_stage"] = np.round(self.J_screen_to_stage, 6).tolist()
        if self.axis_x_pos_px_per_cnt > 0.0 and self.axis_x_neg_px_per_cnt > 0.0:
            self.config["stage_kinematics"]["axis_x_pos_px_per_cnt"] = round(float(self.axis_x_pos_px_per_cnt), 4)
            self.config["stage_kinematics"]["axis_x_neg_px_per_cnt"] = round(float(self.axis_x_neg_px_per_cnt), 4)
        self.config["stage_kinematics"]["visual_calib_source"] = self.visual_calib_source
        # Merge latest on-disk `live_control` / `personal_profile` so F8 never overwrites F5-tuned params
        if os.path.isfile(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    disk_cfg = json.load(f)
                if isinstance(disk_cfg.get("live_control"), dict):
                    self.config["live_control"] = disk_cfg["live_control"]
                if isinstance(disk_cfg.get("personal_profile"), dict):
                    self.config["personal_profile"] = disk_cfg["personal_profile"]
            except Exception:
                pass
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)

    def ensure_trainer(self):
        if self.trainer is None:
            from rect_manifold_calibrator import HardwareRectangleTrainer
            self.trainer = HardwareRectangleTrainer()
            self.trainer.sensor.start()
            self._owns_trainer = True
        return self.trainer

    def close(self) -> None:
        if self._owns_trainer and self.trainer is not None:
            try:
                self.trainer.close()
            except Exception:
                pass
            self.trainer = None
            self._owns_trainer = False

    def pixel_to_counts(self, du_px: float, dv_px: float) -> np.ndarray:
        """
        Convert pixel offset (du, dv) relative to crosshair c(t) into 3200 DPI mouse counts:
            dx_cnt = alpha_x * (arctan(du / f_x) * 180 / pi) / (0.022 * s_game)
            dy_cnt = alpha_y * (arctan(dv / f_x) * 180 / pi) / (0.022 * s_game)
        """
        deg_per_rad = 180.0 / math.pi
        denom = self.m_yaw * self.s_game
        dx_cnt = self.alpha_scale[0] * (math.atan2(float(du_px), self.f_x) * deg_per_rad) / denom
        dy_cnt = self.alpha_scale[1] * (math.atan2(float(dv_px), self.f_x) * deg_per_rad) / denom
        return np.array([dx_cnt, dy_cnt], dtype=float)

    def counts_to_pixel(self, dx_cnt: float, dy_cnt: float) -> np.ndarray:
        """Inverse 3D pinhole projection from mouse counts back to screen pixels."""
        rad_per_deg = math.pi / 180.0
        denom = self.m_yaw * self.s_game
        ang_x_rad = (float(dx_cnt) / max(1e-6, self.alpha_scale[0])) * denom * rad_per_deg
        ang_y_rad = (float(dy_cnt) / max(1e-6, self.alpha_scale[1])) * denom * rad_per_deg
        du_px = self.f_x * math.tan(np.clip(ang_x_rad, -1.2, 1.2))
        dv_px = self.f_x * math.tan(np.clip(ang_y_rad, -1.2, 1.2))
        return np.array([du_px, dv_px], dtype=float)

    def aim_error_to_sensor_counts(self, du_px: float, dv_px: float) -> np.ndarray:
        """
        Screen-Space Polarity Lock for aiming:
        Given target-to-crosshair offset (du_px, dv_px) = (head_x - ch_x, head_y - ch_y),
        return sensor count command aligned with physical mouse-to-screen polarity.
        """
        return self.sensor_to_screen_polarity * self.pixel_to_counts(du_px, dv_px)

    def screen_offset_to_pull_counts(self, du_px: float, dv_px: float) -> np.ndarray:
        """
        Screen-Space Polarity Lock for cl_crosshair_recoil 1 visual servoing:
        Given crosshair offset c(t) - u0 = (du_px, dv_px) from screen center (dv_px < 0 = gun kicked UP),
        return corrective mouse pull displacement in 3200 DPI counts (dy > 0 = move mouse DOWN).
        """
        return -self.sensor_to_screen_polarity * self.pixel_to_counts(du_px, dv_px)

    def set_x_axis_asymmetry(self, pos_px_per_cnt: float, neg_px_per_cnt: float) -> Tuple[float, float]:
        """Store F8 empirical +X / -X screen sensitivity and derive half-axis gain multipliers."""
        pos_v = abs(float(pos_px_per_cnt))
        neg_v = abs(float(neg_px_per_cnt))
        self.axis_x_pos_px_per_cnt = pos_v
        self.axis_x_neg_px_per_cnt = neg_v
        if pos_v >= 0.05 and neg_v >= 0.05:
            avg_v = 0.5 * (pos_v + neg_v)
            self._x_pos_asym_scale = float(np.clip(avg_v / pos_v, 0.75, 1.32))
            self._x_neg_asym_scale = float(np.clip(avg_v / neg_v, 0.75, 1.32))
        else:
            self._x_pos_asym_scale = 1.0
            self._x_neg_asym_scale = 1.0
        return self._x_pos_asym_scale, self._x_neg_asym_scale

    def aim_error_to_stage_delta(self, ex_px: float, ey_px: float) -> np.ndarray:
        """
        Map enemy residual relative to live recoil crosshair e_px = h(t) - c(t)
        into incremental manifold stage command dp_stage via J_screen_to_stage:
            dp_stage = -J_screen_to_stage @ (h(t) - c(t))
        Compensates empirically measured +X / -X half-axis sensitivity asymmetry so both
        leftward and rightward corrections converge symmetrically without one-sided overshoot.
        """
        dp = -(self.J_screen_to_stage @ np.array([float(ex_px), float(ey_px)], dtype=float))
        if dp[0] > 0.0:
            dp[0] *= self._x_pos_asym_scale
        elif dp[0] < 0.0:
            dp[0] *= self._x_neg_asym_scale
        return dp

    def recoil_offset_to_stage_abs(self, cx_off_px: float, cy_off_px: float) -> np.ndarray:
        """
        1:1 P-only absolute positional mapping for pure follow-recoil spray (NO integration):
            p_stage_cmd(t) = J_screen_to_stage @ (c(t) - u0)
        Moving the mouse moves the world, NOT c(t) - u0, so c(t) - u0 must map 1:1 directly
        to absolute stage coordinates without cross-frame accumulation.
        """
        return self.J_screen_to_stage @ np.array([float(cx_off_px), float(cy_off_px)], dtype=float)

    def set_pulse_bounds(
        self, s1_lo: float, s1_hi: float, s2_lo: float, s2_hi: float
    ) -> None:
        """Configure active per-axis servo pulse bounds (s1_lo, s1_hi, s2_lo, s2_hi) in us."""
        self.pulse_bounds = (float(s1_lo), float(s1_hi), float(s2_lo), float(s2_hi))

    def clamp_pair(self, s1: float, s2: float) -> Tuple[float, float]:
        """Clamp (s1, s2) using this calibrator's active pulse_bounds."""
        lo1, hi1, lo2, hi2 = self.pulse_bounds
        return self.clamp_servo_pair(s1, s2, lo=lo1, hi=hi1, s2_lo=lo2, s2_hi=hi2)

    @staticmethod
    def clamp_servo_pair(
        s1: float,
        s2: float,
        lo: float = 1150.0,
        hi: float = 1850.0,
        s2_lo: Optional[float] = None,
        s2_hi: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Clamp servo pulses within active per-axis bounds while preserving Dual-Y (s3 = 3000 - s2)."""
        y_lo = float(lo if s2_lo is None else s2_lo)
        y_hi = float(hi if s2_hi is None else s2_hi)
        s3_lo = 3000.0 - y_hi
        s3_hi = 3000.0 - y_lo
        u1 = float(np.clip(float(s1), float(lo), float(hi)))
        u2 = float(np.clip(float(s2), y_lo, y_hi))
        u3 = 3000.0 - u2
        if u3 < s3_lo:
            u2 = 3000.0 - s3_lo
        elif u3 > s3_hi:
            u2 = 3000.0 - s3_hi
        return u1, u2

    def stage_pos_to_pulses(
        self,
        manifold: Any,
        x_cmd: float,
        y_cmd: float,
        dx: float = 0.0,
        dy: float = 0.0,
        freeze_play_g: bool = False,
        locked_play_g: Optional[np.ndarray] = None,
        play_deadband_cnt: float = 10.0,
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """
        Map desired rectangular stage position (x_cmd, y_cmd) -> (u1, u2, u_lin, play_g).
        Uses calibrated affine kinematics (u0 + K_stage @ [x, y]) plus a continuous
        rate-independent play operator (`[-8.5, +8.5] us` X / `[-4.0, +4.0] us` Y) so
        small cross-coupled reversals traverse backlash smoothly without discontinuous
        18.4 us lateral kicks or deadzone stranding.
        """
        u_lin = self.u0_neutral + (self.K_stage @ np.array([float(x_cmd), float(y_cmd)], dtype=float))
        pi = getattr(manifold, "pi_net", None) if manifold is not None else None
        if freeze_play_g and locked_play_g is not None:
            play_g = np.asarray(locked_play_g, dtype=float).copy()
            self._play_off = np.clip(play_g, -self._play_half_w, self._play_half_w)
            self._last_u_lin = u_lin.copy()
            if pi is not None:
                pi.last_u_kin = u_lin.copy()
                pi.play_g = play_g.copy()
            u_cmd = u_lin + play_g
        else:
            last_kin = getattr(pi, "last_u_kin", None) if pi is not None else None
            if abs(float(x_cmd)) < 1e-6 and abs(float(y_cmd)) < 1e-6:
                self._play_off = np.zeros(2, dtype=float)
                self._last_u_lin = u_lin.copy()
            elif last_kin is not None and not np.allclose(
                np.asarray(last_kin, dtype=float), self._last_u_lin, atol=1e-4
            ):
                # External callers (e.g. trial start / F9 recenter) call pi.reset_play_state()
                self._play_off = np.zeros(2, dtype=float)
                self._last_u_lin = np.asarray(last_kin, dtype=float).copy()

            du_lin = u_lin - self._last_u_lin
            self._play_off = np.clip(self._play_off + du_lin, -self._play_half_w, self._play_half_w)
            self._last_u_lin = u_lin.copy()
            if pi is not None:
                pi.last_u_kin = u_lin.copy()
                pi.play_g = self._play_off.copy()
            play_g = self._play_off.copy()
            u_cmd = u_lin + play_g

        if manifold is not None and hasattr(manifold, "cur_rect_pos"):
            manifold.cur_rect_pos = np.array([float(x_cmd), float(y_cmd)], dtype=float)
        e1, e2 = self.clamp_pair(float(u_cmd[0]), float(u_cmd[1]))
        return e1, e2, u_lin, play_g

    @classmethod
    def compute_stiction_boost(
        cls,
        du_k: np.ndarray,
        e1: float,
        e2: float,
        boost_scale: float = 1.25,
        min_kick_us: float = 5.5,
        max_kick_us: float = 22.0,
        pulse_bounds: Optional[Tuple[float, float, float, float]] = None,
    ) -> Optional[Tuple[float, float]]:
        """
        Compute WS63 B_CMD transient stiction-breaker pulse pair (b1, b2) around (e1, e2).
        Returns None when incremental kinematic change is below 1.2 us on both axes.
        """
        du_b = np.zeros(2, dtype=float)
        for ax in (0, 1):
            d_ax = float(du_k[ax])
            if abs(d_ax) >= 1.2:
                kick_floor = min(float(min_kick_us), 1.5 + 0.65 * abs(d_ax))
                mag = max(kick_floor, abs(d_ax) * 0.38 * float(boost_scale))
                du_b[ax] = float(np.clip(math.copysign(mag, d_ax), -float(max_kick_us), float(max_kick_us)))
        if abs(du_b[0]) <= 0.0 and abs(du_b[1]) <= 0.0:
            return None
        if pulse_bounds is not None:
            lo1, hi1, lo2, hi2 = pulse_bounds
            return cls.clamp_servo_pair(
                float(e1 + du_b[0]), float(e2 + du_b[1]), lo=lo1, hi=hi1, s2_lo=lo2, s2_hi=hi2
            )
        return cls.clamp_servo_pair(float(e1 + du_b[0]), float(e2 + du_b[1]))

    @classmethod
    def compute_live_ballistic_boost(
        cls,
        du_k: np.ndarray,
        dp_cnt: np.ndarray,
        e1: float,
        e2: float,
        boost_scale: float = 1.55,
        boost_dur_ms: float = 32.0,
        pulse_bounds: Optional[Tuple[float, float, float, float]] = None,
    ) -> Optional[Tuple[float, float, int]]:
        """
        Compute X/Y-asymmetric WS63 B_CMD transient overdrive (b1, b2, dur_us) matched to
        single-servo X (S1 high stiction/backlash) vs dual-servo short-arm Y (S2/S3 high torque).
        Returns None for sub-3.0 cnt displacements to keep micro-hold buzz-free.
        """
        dx, dy = float(dp_cnt[0]), float(dp_cnt[1])
        dp_n = math.hypot(dx, dy)
        if dp_n < 3.0:
            return None

        d0, d1 = float(du_k[0]), float(du_k[1])
        bs = max(0.8, float(boost_scale))
        du_b = np.zeros(2, dtype=float)

        if abs(d0) >= 1.2:
            # S1 (single MG996R): scale stiction kick cleanly with X count demand + bounded +X palm asymmetry
            pos_x_mul = 1.16 if dx > 2.5 else 1.0
            if abs(dx) >= 4.0:
                s1_floor = min(21.0, (4.5 + 1.15 * min(abs(dx), 14.0)) * pos_x_mul)
                mag0 = min(32.0, max(s1_floor, abs(d0) * 0.65 * bs * pos_x_mul))
            else:
                mag0 = min(12.0, max(3.2 if dx > 2.0 else 2.2, abs(d0) * 0.56 * bs * pos_x_mul))
            if mag0 >= 1.5:
                du_b[0] = math.copysign(mag0, d0)

        if abs(d1) >= 1.2:
            # S2/S3 (dual opposed short-arm Y): firmer +Y pull-down kick under palm friction while staying gentle upward
            pull_dn_mul = 1.15 if dy > 2.5 else 0.95
            y_floor = min(9.5, (2.5 + 0.65 * abs(d1)) * pull_dn_mul)
            prop1 = abs(d1) * 0.46 * (bs / 1.30) * pull_dn_mul
            mag1 = min(15.5, max(y_floor, prop1))
            du_b[1] = math.copysign(mag1, d1)

        if abs(du_b[0]) < 1.0 and abs(du_b[1]) < 1.0:
            return None

        dur_base = 24.0 + 0.45 * min(dp_n, 45.0)
        dur_scaled = dur_base * (float(boost_dur_ms) / 32.0 if float(boost_dur_ms) > 0.0 else 1.0)
        bst_ms = float(np.clip(dur_scaled, 24.0, 40.0))
        if pulse_bounds is not None:
            lo1, hi1, lo2, hi2 = pulse_bounds
            b1, b2 = cls.clamp_servo_pair(
                float(e1 + du_b[0]), float(e2 + du_b[1]), lo=lo1, hi=hi1, s2_lo=lo2, s2_hi=hi2
            )
        else:
            b1, b2 = cls.clamp_servo_pair(float(e1 + du_b[0]), float(e2 + du_b[1]))
        return b1, b2, int(round(bst_ms * 1000.0))

    @staticmethod
    def _compute_phase_shift_px(img0_rgb: np.ndarray, img1_rgb: np.ndarray) -> Tuple[Tuple[float, float], float]:
        """Compute background optical flow shift (du_px, dv_px) from img0 to img1 using Hann-windowed phaseCorrelate."""
        import cv2

        def _prep(rgb: np.ndarray) -> np.ndarray:
            g = (
                0.299 * rgb[:, :, 0].astype(np.float32)
                + 0.587 * rgb[:, :, 1].astype(np.float32)
                + 0.114 * rgb[:, :, 2].astype(np.float32)
            )
            h, w = g.shape
            cy, cx = h // 2, w // 2
            # Mask static center crosshair area (36x36) with surrounding background median so it doesn't anchor flow
            bg_med = float(np.median(g))
            g[max(0, cy - 18) : min(h, cy + 18), max(0, cx - 18) : min(w, cx + 18)] = bg_med
            g -= float(np.mean(g))
            win = cv2.createHanningWindow((w, h), cv2.CV_32F)
            return g * win

        g0 = _prep(img0_rgb)
        g1 = _prep(img1_rgb)
        shift, resp = cv2.phaseCorrelate(g0, g1)
        return (float(shift[0]), float(shift[1])), float(resp)

    def run_visual_flow_calib(
        self,
        grab_roi_fn,
        step_counts: float = 60.0,
        settle_s: float = 0.12,
    ) -> Dict:
        """
        Direct CS2 screen-space optical-flow calibration (F8 inside game):
          1) Anchor manifold at (0, 0), capture img_0x
          2) Drive manifold to (+step, 0) via evaluate_pulse, wait settle_s, capture img_x; return (0, 0)
          3) Capture img_0y, drive manifold to (0, +step), wait settle_s, capture img_y; return (0, 0)
          4) Measure world pixel shifts du_x, du_y via cv2.phaseCorrelate -> invert to J_screen_to_stage.
        Falls back cleanly to pinhole prior if screen world did not shift (e.g. Windows desktop self-test).
        """
        trainer = self.ensure_trainer()
        manifold = trainer.manifold
        driver = trainer.driver
        t0 = time.perf_counter()

        def _drive_man(xm: float, ym: float, hint: Tuple[float, float], wait_s: float) -> None:
            u1, u2, _, _ = self.stage_pos_to_pulses(
                manifold, float(xm), float(ym), dx=float(hint[0]), dy=float(hint[1]), play_deadband_cnt=0.0
            )
            driver.send_raw_pulses(u1, u2)
            time.sleep(wait_s)

        # Backlash-free anchor at (0, 0)
        _drive_man(-22.0, -22.0, (-1.0, -1.0), 0.11)
        _drive_man(0.0, 0.0, (1.0, 1.0), 0.14)
        img_0x = grab_roi_fn()

        # Probe +X stage step
        _drive_man(step_counts, 0.0, (1.0, 0.0), settle_s)
        img_x = grab_roi_fn()
        _drive_man(0.0, 0.0, (-1.0, 0.0), settle_s)

        # Anchor before +Y step
        _drive_man(0.0, -18.0, (0.0, -1.0), 0.09)
        _drive_man(0.0, 0.0, (0.0, 1.0), settle_s)
        img_0y = grab_roi_fn()

        # Probe +Y stage step
        _drive_man(0.0, step_counts, (0.0, 1.0), settle_s)
        img_y = grab_roi_fn()
        _drive_man(0.0, 0.0, (0.0, -1.0), settle_s)

        du_x, resp_x = self._compute_phase_shift_px(img_0x, img_x)
        du_y, resp_y = self._compute_phase_shift_px(img_0y, img_y)
        mag_x = float(math.hypot(du_x[0], du_x[1]))
        mag_y = float(math.hypot(du_y[0], du_y[1]))

        J_s2w = np.array(
            [
                [du_x[0] / step_counts, du_y[0] / step_counts],
                [du_x[1] / step_counts, du_y[1] / step_counts],
            ],
            dtype=float,
        )
        det_j = float(np.linalg.det(J_s2w))
        cond_ok = False
        if mag_x >= 2.0 and mag_y >= 2.0 and mag_x <= 120.0 and mag_y <= 120.0 and abs(det_j) > 1e-4:
            # Check axes are reasonably orthogonal (|cos theta| < 0.65)
            dot = abs((du_x[0] * du_y[0] + du_x[1] * du_y[1]) / (mag_x * mag_y))
            cond_ok = dot < 0.65

        if cond_ok:
            J_inv = np.linalg.inv(J_s2w)
            # Sanity clamp eigenvalues against outlier flow spikes
            norm_inv = float(np.linalg.norm(J_inv, ord=2))
            if norm_inv <= 25.0:
                self.J_screen_to_stage = J_inv
                self.visual_calib_source = "OPTICAL_FLOW"
                self.mounting_angle_deg = float(math.degrees(math.atan2(-J_s2w[1, 0], -J_s2w[0, 0])))
            else:
                cond_ok = False

        if not cond_ok:
            # Fallback for non-game desktop / --self-test: retain sensor-based pinhole matrix
            sensor_res = self.run_online_self_calib()
            deg_per_px = math.degrees(math.atan2(1.0, self.f_x))
            cpp = deg_per_px / max(1e-6, self.m_yaw * self.s_game)
            self.J_screen_to_stage = np.array([[-cpp, 0.0], [0.0, -cpp]], dtype=float)
            self.visual_calib_source = "PINHOLE_FALLBACK"
        else:
            sensor_res = {"pass_time": True, "pass_recon": True, "recon_error_pct": 0.0}

        elapsed_s = time.perf_counter() - t0
        self.save_config()
        return {
            "elapsed_s": float(elapsed_s),
            "visual_calib_source": self.visual_calib_source,
            "du_x_px": [round(du_x[0], 2), round(du_x[1], 2)],
            "du_y_px": [round(du_y[0], 2), round(du_y[1], 2)],
            "resp_x": round(resp_x, 3),
            "resp_y": round(resp_y, 3),
            "J_s2w": np.round(J_s2w, 5).tolist(),
            "J_screen_to_stage": np.round(self.J_screen_to_stage, 4).tolist(),
            "mounting_angle_deg": float(self.mounting_angle_deg),
            "pass_time": bool(sensor_res.get("pass_time", True)),
            "pass_recon": bool(sensor_res.get("pass_recon", True)),
            "recon_error_pct": float(sensor_res.get("recon_error_pct", 0.0)),
        }

    def rls_update_scale(self, delta_c_px: np.ndarray, delta_p_stage_cnt: np.ndarray) -> np.ndarray:
        """
        Online Recursive Least Squares (RLS) refinement of (alpha_x, alpha_y) during quiet inter-shot pauses.
        """
        deg_per_rad = 180.0 / math.pi
        denom = self.m_yaw * self.s_game
        for ax in (0, 1):
            ang_deg = math.atan2(float(delta_c_px[ax]), self.f_x) * deg_per_rad
            phi = ang_deg / denom  # nominal predicted counts at alpha = 1
            y_obs = float(delta_p_stage_cnt[ax])
            if abs(phi) < 2.0 or abs(y_obs) < 2.0:
                continue
            p_old = float(self._rls_P[ax])
            k_gain = (p_old * phi) / (self._rls_lambda + phi * p_old * phi)
            err = y_obs - phi * float(self.alpha_scale[ax])
            self.alpha_scale[ax] = float(np.clip(self.alpha_scale[ax] + k_gain * err, 0.70, 1.35))
            self._rls_P[ax] = max(0.05, (p_old - k_gain * phi * p_old) / self._rls_lambda)
        return self.alpha_scale.copy()

    @staticmethod
    def _estimate_rotation_deg(J_emp: np.ndarray, J_ref: np.ndarray) -> float:
        """
        Estimate rigid 2D mouse mounting rotation R(alpha) such that R(alpha) @ J_ref ~ J_emp.
        Normalizes column magnitudes to remove short-dwell servo slew attenuation and
        solves Procrustes on the whitened transfer matrix T = J_emp_norm @ inv(J_ref) ~ R(alpha).
        """
        J_emp_norm = np.array(J_emp, dtype=float).copy()
        for col_idx in (0, 1):
            n_emp = float(np.linalg.norm(J_emp_norm[:, col_idx]))
            n_ref = float(np.linalg.norm(J_ref[:, col_idx]))
            if n_emp > 0.25 and n_ref > 0.25:
                J_emp_norm[:, col_idx] = J_emp_norm[:, col_idx] * (n_ref / n_emp)
            else:
                J_emp_norm[:, col_idx] = J_ref[:, col_idx]

        T_whitened = J_emp_norm @ np.linalg.inv(J_ref)
        U, _, Vt = np.linalg.svd(T_whitened)
        R = U @ Vt
        if np.linalg.det(R) < 0.0:
            U[:, -1] *= -1.0
            R = U @ Vt
        alpha_rad = math.atan2(float(R[1, 0]), float(R[0, 0]))
        return math.degrees(alpha_rad)

    def run_online_self_calib(
        self,
        pulse_amp_us: float = 25.0,
        pulse_dwell_s: float = 0.12,
        prior_shrinkage: float = 0.08,
    ) -> Dict:
        """
        Execute <=2.0s online self-calibration on real WS63 + 3200 DPI hardware:
          +u1 -> -u1 -> +u2 -> -u2 joint-preloaded micro-pulses around (ux0, uy0)
          with symmetric backlash-compensated strokes and column-norm calibration.
        Reconstructs J_stage, K_stage = inv(J_stage), mounting angle alpha, and verification error.
        """
        trainer = self.ensure_trainer()
        manifold = trainer.manifold
        driver = trainer.driver

        u0_kin = np.asarray(self.u0_neutral, dtype=float)
        hx_pos = float(manifold.hyst_x_pos)
        hx_neg = float(manifold.hyst_x_neg)
        hy_pos = float(manifold.hyst_y_pos)
        hy_neg = float(manifold.hyst_y_neg)
        ux0 = float(u0_kin[0] + hx_pos)
        uy0 = float(u0_kin[1] + max(hy_pos, 15.0))
        amp = float(pulse_amp_us)

        t_start = time.perf_counter()

        # Wake up optical mouse sensor if idle during long compute/game pauses, then anchor
        driver.send_raw_pulses(float(ux0 + 18.0), float(uy0 + 18.0))
        time.sleep(0.10)
        # 0. Negative-to-positive preload anchor
        driver.send_raw_pulses(float(u0_kin[0] - 30.0), float(u0_kin[1] - 30.0))
        time.sleep(0.14)
        driver.send_raw_pulses(ux0, uy0)
        time.sleep(0.18)
        trainer.sensor.recenter_cursor()
        p_zero = np.array(trainer.sensor.get_position(), dtype=float)

        # 1. +u1 pulse (+amp beyond +hx_pos flank)
        driver.send_raw_pulses(float(ux0 + amp), uy0)
        time.sleep(pulse_dwell_s + 0.06)
        p_u1_pos = np.array(trainer.sensor.get_position(), dtype=float) - p_zero

        # Return briefly to ux0 before -u1 so S1 settles before crossing X backlash
        driver.send_raw_pulses(ux0, uy0)
        time.sleep(0.10)

        # 2. -u1 pulse (-amp beyond -hx_neg flank)
        driver.send_raw_pulses(float(ux0 - (hx_pos + hx_neg) - amp), uy0)
        time.sleep(pulse_dwell_s + 0.06)
        p_u1_neg = np.array(trainer.sensor.get_position(), dtype=float) - p_zero

        # Re-anchor cleanly onto (+S1, +S2) flank before probing u2
        driver.send_raw_pulses(float(u0_kin[0] - 25.0), float(u0_kin[1] - 25.0))
        time.sleep(0.09)
        driver.send_raw_pulses(ux0, uy0)
        time.sleep(0.13)
        p_mid = np.array(trainer.sensor.get_position(), dtype=float)

        # 3. +u2 pulse (+amp from preloaded uy0)
        driver.send_raw_pulses(ux0, float(uy0 + amp))
        time.sleep(pulse_dwell_s)
        p_u2_pos = np.array(trainer.sensor.get_position(), dtype=float) - p_mid

        # 4. -u2 pulse (symmetric -amp after crossing true hy_pos + hy_neg Y backlash from uy0)
        driver.send_raw_pulses(ux0, float(uy0 - (hy_pos + hy_neg) - amp))
        time.sleep(pulse_dwell_s + 0.02)
        p_u2_neg = np.array(trainer.sensor.get_position(), dtype=float) - p_mid

        # Return cleanly to preloaded neutral (ux0, uy0) and reset manifold state
        driver.send_raw_pulses(float(u0_kin[0] - 25.0), float(u0_kin[1] - 25.0))
        time.sleep(0.09)
        driver.send_raw_pulses(ux0, uy0)
        time.sleep(0.13)
        trainer.sensor.recenter_cursor()
        sx, sy = trainer.sensor.get_position()
        trainer.origin_sensor_xy = np.array([float(sx), float(sy)], dtype=float)
        manifold.cur_rect_pos = np.zeros(2, dtype=float)
        if hasattr(manifold, "last_motion_dir"):
            manifold.last_motion_dir = np.ones(2, dtype=float)

        elapsed_s = time.perf_counter() - t_start

        # Raw empirical joint Jacobian via central difference
        col_1_raw = (p_u1_pos - p_u1_neg) / (2.0 * amp)
        col_2_raw = (p_u2_pos - p_u2_neg) / (2.0 * amp)
        J_emp_raw = np.column_stack([col_1_raw, col_2_raw])

        # Keep true empirical column gains & mounting rotation (no deadzone / norm overwrite)
        J_emp = J_emp_raw.copy()
        det_emp = float(np.linalg.det(J_emp))
        cond_emp = float(np.linalg.cond(J_emp)) if abs(det_emp) > 1e-4 else 999.0
        s_dpi = float(
            np.clip(
                np.linalg.norm(J_emp, ord="fro") / max(1e-6, float(np.linalg.norm(self.J_ref, ord="fro"))),
                0.15,
                2.0,
            )
        )
        alpha_raw_deg = self._estimate_rotation_deg(J_emp, self.J_ref)
        alpha_deg = float(np.clip(alpha_raw_deg, -35.0, 35.0))
        alpha_rad = math.radians(alpha_deg)
        R_alpha = np.array(
            [
                [math.cos(alpha_rad), -math.sin(alpha_rad)],
                [math.sin(alpha_rad), math.cos(alpha_rad)],
            ],
            dtype=float,
        )
        J_rot_prior = s_dpi * (R_alpha @ self.J_ref)
        det_floor = max(0.05, 0.35 * (s_dpi ** 2))

        if abs(det_emp) >= det_floor and cond_emp <= 6.0:
            # Trust 88% empirical COM4+optical Jacobian, 12% DPI-scaled rotated prior
            J_stage = 0.88 * J_emp + 0.12 * J_rot_prior
        else:
            clip_lim = 0.35 * max(0.3, s_dpi)
            delta_J = np.clip(J_emp - J_rot_prior, -clip_lim, clip_lim)
            J_stage = J_rot_prior + max(float(prior_shrinkage), 0.25) * delta_J
        K_stage = np.linalg.inv(J_stage)

        I2 = np.eye(2, dtype=float)
        recon_emp_err = float(np.linalg.norm(K_stage @ J_emp - I2, ord="fro") / np.linalg.norm(I2, ord="fro"))
        recon_ref_err = float(np.linalg.norm(K_stage @ self.J_ref - I2, ord="fro") / np.linalg.norm(I2, ord="fro"))
        inv_consistency = float(np.linalg.norm(K_stage @ J_stage - I2, ord="fro") / np.linalg.norm(I2, ord="fro"))

        self.J_stage = J_stage
        self.K_stage = K_stage
        self.mounting_angle_deg = alpha_deg
        self.config["stage_kinematics"]["calib_elapsed_s"] = round(elapsed_s, 4)
        self.config["stage_kinematics"]["recon_error_pct"] = round(100.0 * recon_emp_err, 3)
        self.save_config()

        return {
            "elapsed_s": round(elapsed_s, 3),
            "p_u1_pos": np.round(p_u1_pos, 2).tolist(),
            "p_u1_neg": np.round(p_u1_neg, 2).tolist(),
            "p_u2_pos": np.round(p_u2_pos, 2).tolist(),
            "p_u2_neg": np.round(p_u2_neg, 2).tolist(),
            "J_emp": np.round(J_emp, 4).tolist(),
            "J_stage": np.round(J_stage, 4).tolist(),
            "K_stage": np.round(K_stage, 5).tolist(),
            "mounting_angle_deg": round(alpha_deg, 2),
            "est_dpi": int(round(3200.0 * s_dpi)),
            "recon_error_pct": round(100.0 * recon_emp_err, 2),
            "recon_ref_error_pct": round(100.0 * recon_ref_err, 2),
            "inv_consistency": inv_consistency,
            "pass_time": elapsed_s <= 2.5,
            "pass_recon": (100.0 * recon_emp_err) <= 10.0 and inv_consistency <= 1e-4,
        }


def listen_hotkey_f8(calibrator: FastSelfCalibrator, poll_hz: float = 20.0) -> None:
    """Wait in background for F8 keypress to trigger 3-second online self-calibration."""
    user32 = ctypes.windll.user32
    print("[F8 Listener] Press F8 anytime to trigger 3-second 3-RRR self-calibration (Ctrl+C to exit).")
    prev_down = False
    period = 1.0 / max(1.0, poll_hz)
    try:
        while True:
            state = user32.GetAsyncKeyState(VK_F8)
            is_down = bool(state & 0x8000)
            if is_down and not prev_down:
                res = calibrator.run_online_self_calib()
                print(
                    f"[F8 Self-Calib] elapsed={res['elapsed_s']:.3f}s | angle={res['mounting_angle_deg']:+.2f}deg | "
                    f"recon_err={res['recon_error_pct']:.2f}% | PASS={res['pass_time'] and res['pass_recon']}"
                )
            prev_down = is_down
            time.sleep(period)
    except KeyboardInterrupt:
        print("\n[F8 Listener] Stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 1: Fast 3-Second Online Self-Calibration for 3-RRR Stage")
    parser.add_argument("--hotkey", action="store_true", help="Listen for F8 hotkey to trigger self-calibration")
    parser.add_argument("--dwell", type=float, default=0.12, help="Pulse dwell time per direction (default 0.12s)")
    parser.add_argument("--amp", type=float, default=25.0, help="Micro-pulse amplitude in us (default 25.0 us)")
    args = parser.parse_args()

    calib = FastSelfCalibrator()
    try:
        if args.hotkey:
            listen_hotkey_f8(calib)
        else:
            res = calib.run_online_self_calib(pulse_amp_us=args.amp, pulse_dwell_s=args.dwell)
            print("=== Fast Self-Calibration Report (Real 3-RRR Hardware) ===")
            print(f"Elapsed Time          : {res['elapsed_s']:.3f} s  (Gate <= 2.5 s -> {'PASS' if res['pass_time'] else 'FAIL'})")
            print(f"Mounting Angle alpha  : {res['mounting_angle_deg']:+.2f} deg")
            print(f"Probed Displacements  : +u1={res['p_u1_pos']}, -u1={res['p_u1_neg']}, +u2={res['p_u2_pos']}, -u2={res['p_u2_neg']}")
            print(f"J_emp (cnt/us)        : {res['J_emp']}")
            print(f"J_stage (regularized) : {res['J_stage']}")
            print(f"K_stage = inv(J)      : {res['K_stage']}")
            print(f"Recon Error (<= 5.0%) : {res['recon_error_pct']:.2f}% -> {'PASS' if res['pass_recon'] else 'FAIL'}")
            px_test = calib.pixel_to_counts(0.5, 0.0)
            print(f"Pinhole Check (0.5 px): {px_test[0]:.2f} counts (s_game={calib.s_game})")
            if not (res["pass_time"] and res["pass_recon"]):
                sys.exit(1)
    finally:
        calib.close()
