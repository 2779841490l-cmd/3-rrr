"""
macro_micro_moving_controller.py - Phase-Gated Dual-Latency Macro-Micro Moving-Target Controller
================================================================================================
Standalone, hardware-agnostic controller module addressing the 4 quantified root causes found in
the 349-engagement CS2 blind A/B autopsy (`shared_control_hil/logs/live_engagements.jsonl`):

  1. Pre-click deadlock on moving targets (`v_hand <= 65 cnt/s` never satisfied while tracking)
     -> Replaced with a 4-state submovement phase parser (`IDLE`, `BALLISTIC_FLICK`,
        `DECEL_LANDING`, `PURSUIT_TRACK`) gated on relative velocity match |v_hand - v_target|.
  2. Saccadic recenter pollution (`shot1_eh` worsened by +29.2 cnt, p=0.0039)
     -> Recentering is strictly forbidden while a target is active; allowed only during explicit
        inter-trial blank windows or after target loss quiet time, with bounded stroke budget.
  3. Insufficient dual-latency lead & ignoring human pursuit velocity (842 lag / 177 conflict faults)
     -> Unified net-velocity residual law at t + tau_eff:
            e_net = (p_tgt - p_cur) + clip(g_lead * tau_eff * (v_tgt - v_hand), -26, 26) - dp_inflight
        active both pre-click and during tracking, paired with immediate conflict-aware yielding.
  4. Actuator asymmetry & hard-wall saturation
     -> Exposes calibrated positive/negative X-axis gain compensation hook and realistic
        `PhysicalStagePlantSim` (C1 S-curve lag, backlash play, asymmetric X gain, hard limit).
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

import numpy as np


PHASE_IDLE = "IDLE"
PHASE_BALLISTIC_FLICK = "BALLISTIC_FLICK"
PHASE_DECEL_LANDING = "DECEL_LANDING"
PHASE_PURSUIT_TRACK = "PURSUIT_TRACK"


@dataclass
class MovingTargetState:
    target_id: int
    pos_px: np.ndarray
    vel_px_s: np.ndarray
    radius_px: float


@dataclass
class MacroMicroObs:
    t_s: float
    dt_s: float
    cursor_px: np.ndarray
    target: Optional[MovingTargetState]
    hand_vel_px_s: np.ndarray
    hand_acc_px_s2: np.ndarray
    stage_pos_px: np.ndarray
    click_down: bool
    in_inter_trial_blank: bool


@dataclass
class MacroMicroCmd:
    stage_target_px: np.ndarray
    dp_cmd_px: np.ndarray
    phase: str
    gate: str
    e_raw_px: np.ndarray
    e_net_px: np.ndarray
    conflict_detected: bool
    recenter_active: bool


def _eval_scurve_history(
    cmd_hist: Deque[Tuple[float, np.ndarray]],
    t_now: float,
    lag_s: float,
) -> np.ndarray:
    """Evaluate C1 smoothstep superposition of command deltas matching 3-RRR deadtime + settling."""
    if not cmd_hist:
        return np.zeros(2, dtype=float)
    if lag_s <= 0.008:
        return cmd_hist[-1][1].copy()
    t_start = 0.38 * lag_s
    t_span = max(0.015, 1.24 * lag_s)
    t_end = t_start + t_span
    prev_p = np.zeros(2, dtype=float)
    vis = np.zeros(2, dtype=float)
    for t_c, p_c in cmd_hist:
        dp = p_c - prev_p
        prev_p = p_c
        dt_c = float(t_now) - float(t_c)
        if dt_c <= t_start:
            continue
        if dt_c >= t_end:
            vis = vis + dp
        else:
            s = (dt_c - t_start) / t_span
            vis = vis + (s * s * (3.0 - 2.0 * s)) * dp
    return vis


def _clip_vec_mag(vec: np.ndarray, max_mag: float) -> np.ndarray:
    mag = float(np.hypot(vec[0], vec[1]))
    if mag <= max_mag or mag < 1e-9:
        return vec.copy()
    return vec * (max_mag / mag)


class PhysicalStagePlantSim:
    """
    Simulated 2-DOF micro-stage plant in screen pixels:
      - C1 S-curve deadtime + settling response (`lag_s = 0.085` s matches physical 3-RRR)
      - Rate-independent backlash play operator (`backlash_px`)
      - Optional asymmetric X-axis gain (`pos_scale`, `neg_scale`)
      - Hard mechanical stroke limit (`hard_limit_px`)
    """

    def __init__(
        self,
        lag_s: float = 0.085,
        backlash_px: float = 1.2,
        pos_x_scale: float = 1.0,
        neg_x_scale: float = 1.0,
        hard_limit_px: float = 65.0,
    ) -> None:
        self.lag_s = float(lag_s)
        self.backlash_px = float(backlash_px)
        self.pos_x_scale = float(pos_x_scale)
        self.neg_x_scale = float(neg_x_scale)
        self.hard_limit_px = float(hard_limit_px)

        self._cmd_hist: Deque[Tuple[float, np.ndarray]] = deque(maxlen=256)
        self._last_cmd = np.zeros(2, dtype=float)
        self._play_off = np.zeros(2, dtype=float)
        self._pos = np.zeros(2, dtype=float)
        self._vel = np.zeros(2, dtype=float)
        self._last_t: Optional[float] = None
        self.saturated_any = False

    def reset(self) -> None:
        self._cmd_hist.clear()
        self._last_cmd[:] = 0.0
        self._play_off[:] = 0.0
        self._pos[:] = 0.0
        self._vel[:] = 0.0
        self._last_t = None
        self.saturated_any = False

    @property
    def pos_px(self) -> np.ndarray:
        return self._pos.copy()

    @property
    def vel_px_s(self) -> np.ndarray:
        return self._vel.copy()

    def apply_command(self, t_s: float, stage_target_px: np.ndarray) -> None:
        raw = np.asarray(stage_target_px, dtype=float).copy()
        if abs(raw[0]) >= 0.99 * self.hard_limit_px or abs(raw[1]) >= 0.99 * self.hard_limit_px:
            self.saturated_any = True
        clamped = np.clip(raw, -self.hard_limit_px, self.hard_limit_px)

        # Apply backlash play loss on incremental reversals
        du = clamped - self._last_cmd
        if np.hypot(du[0], du[1]) > 1e-6:
            # Asymmetric X-axis gain distortion if uncalibrated
            if du[0] > 0.0:
                du[0] *= self.pos_x_scale
            elif du[0] < 0.0:
                du[0] *= self.neg_x_scale
            half_b = 0.5 * self.backlash_px
            if half_b > 1e-6:
                prev_play = self._play_off.copy()
                self._play_off = np.clip(self._play_off + du, -half_b, half_b)
                effective_du = du - (self._play_off - prev_play)
            else:
                effective_du = du
            prev_eff = self._cmd_hist[-1][1] if self._cmd_hist else np.zeros(2, dtype=float)
            next_eff = np.clip(prev_eff + effective_du, -self.hard_limit_px, self.hard_limit_px)
            self._cmd_hist.append((float(t_s), next_eff))
            self._last_cmd = clamped.copy()

    def step(self, t_s: float) -> Tuple[np.ndarray, np.ndarray]:
        prev_pos = self._pos.copy()
        if not self._cmd_hist:
            new_pos = np.zeros(2, dtype=float)
        else:
            new_pos = _eval_scurve_history(self._cmd_hist, t_s, self.lag_s)
            new_pos = np.clip(new_pos, -self.hard_limit_px, self.hard_limit_px)
        dt = max(1e-4, float(t_s) - self._last_t) if self._last_t is not None else 1.0 / 144.0
        self._last_t = float(t_s)
        self._pos = new_pos
        self._vel = (new_pos - prev_pos) / dt
        return self._pos.copy(), self._vel.copy()


class PhaseGatedMovingController:
    """
    Proposed phase-gated dual-latency macro-micro controller:
      - 4-state submovement phase parser (`IDLE`, `BALLISTIC_FLICK`, `DECEL_LANDING`, `PURSUIT_TRACK`)
      - Net-velocity dual-latency lead `e_net = e_raw + clip(g*tau_eff*(v_tgt - v_hand)) - dp_inflight`
      - Immediate conflict-aware yielding with quiet cooldown
      - Zero-pollution recentering strictly outside active target windows
      - Bounded per-axis stroke budget to eliminate hard-wall saturation
    """

    def __init__(
        self,
        tau_eff_s: float = 0.095,
        max_stage_px: float = 55.0,
        min_cmd_interval_s: float = 0.075,
        deadband_frac: float = 0.22,
        v_flick_px_s: float = 420.0,
        v_match_px_s: float = 190.0,
        v_conflict_px_s: float = 110.0,
        conflict_quiet_s: float = 0.085,
        lead_gain: float = 1.0,
        gain_landing: float = 0.82,
        gain_pursuit: float = 0.65,
        recenter_quiet_s: float = 0.20,
        max_lead_px: float = 26.0,
        x_pos_calib_scale: float = 1.0,
        x_neg_calib_scale: float = 1.0,
    ) -> None:
        self.tau_eff_s = float(tau_eff_s)
        self.max_stage_px = float(max_stage_px)
        self.min_cmd_interval_s = float(min_cmd_interval_s)
        self.deadband_frac = float(deadband_frac)
        self.v_flick_px_s = float(v_flick_px_s)
        self.v_match_px_s = float(v_match_px_s)
        self.v_conflict_px_s = float(v_conflict_px_s)
        self.conflict_quiet_s = float(conflict_quiet_s)
        self.lead_gain = float(lead_gain)
        self.gain_landing = float(gain_landing)
        self.gain_pursuit = float(gain_pursuit)
        self.recenter_quiet_s = float(recenter_quiet_s)
        self.max_lead_px = float(max_lead_px)
        self.x_pos_calib_scale = float(x_pos_calib_scale)
        self.x_neg_calib_scale = float(x_neg_calib_scale)

        self._cmd_hist: Deque[Tuple[float, np.ndarray]] = deque(maxlen=256)
        self._stage_cmd = np.zeros(2, dtype=float)
        self._last_cmd_t = -1e9
        self._conflict_until = -1e9
        self._last_target_seen_t = -1e9
        self._last_target_id: Optional[int] = None
        self._v_mag_smooth = 0.0
        self._prev_v_mag_smooth = 0.0
        self._v_peak_recent = 0.0
        self._last_flick_t = -1e9

    def reset(self) -> None:
        self._cmd_hist.clear()
        self._stage_cmd[:] = 0.0
        self._last_cmd_t = -1e9
        self._conflict_until = -1e9
        self._last_target_seen_t = -1e9
        self._last_target_id = None
        self._v_mag_smooth = 0.0
        self._prev_v_mag_smooth = 0.0
        self._v_peak_recent = 0.0
        self._last_flick_t = -1e9

    def _classify_phase(self, obs: MacroMicroObs, v_hand: np.ndarray, v_tgt: np.ndarray) -> str:
        dt = max(1e-4, float(obs.dt_s))
        v_mag = float(np.hypot(v_hand[0], v_hand[1]))
        alpha = min(1.0, dt / 0.018)
        self._prev_v_mag_smooth = self._v_mag_smooth
        self._v_mag_smooth = (1.0 - alpha) * self._v_mag_smooth + alpha * v_mag
        dv_mag_dt = (self._v_mag_smooth - self._prev_v_mag_smooth) / dt
        self._v_peak_recent = max(self._v_mag_smooth, self._v_peak_recent * math.exp(-dt / 0.14))

        tgt_speed = float(np.hypot(v_tgt[0], v_tgt[1]))
        v_rel_mag = float(np.hypot(v_hand[0] - v_tgt[0], v_hand[1] - v_tgt[1]))

        # 1. Ballistic flick (high speed or strong initial acceleration) -> dormant
        if self._v_mag_smooth > self.v_flick_px_s or (self._v_mag_smooth > 220.0 and dv_mag_dt > 1200.0):
            self._last_flick_t = obs.t_s
            return PHASE_BALLISTIC_FLICK

        # 2. Moving target pursuit match -> allow pre-click & tracking refinement even when v_hand != 0!
        if obs.target is not None and tgt_speed > 25.0 and v_rel_mag <= self.v_match_px_s:
            return PHASE_PURSUIT_TRACK

        # 3. Decelerating landing window right after a ballistic throw
        if self._v_peak_recent > 160.0 and dv_mag_dt < -150.0 and self._v_mag_smooth <= self.v_flick_px_s:
            return PHASE_DECEL_LANDING

        # 4. Quiet idle near target
        if self._v_mag_smooth < 35.0:
            return PHASE_IDLE

        # Default fallback: if hand slowed well below flick threshold post-peak, allow landing trim
        if self._v_peak_recent > 120.0 and (obs.t_s - self._last_flick_t) < 0.25 and dv_mag_dt <= 0.0:
            return PHASE_DECEL_LANDING

        return PHASE_PURSUIT_TRACK if (obs.target is not None and tgt_speed > 25.0 and v_rel_mag <= 1.25 * self.v_match_px_s) else PHASE_BALLISTIC_FLICK

    def step(self, obs: MacroMicroObs) -> MacroMicroCmd:
        t_s = float(obs.t_s)
        dt = max(1e-4, float(obs.dt_s))
        v_hand = np.asarray(obs.hand_vel_px_s, dtype=float)
        v_tgt = np.asarray(obs.target.vel_px_s, dtype=float) if obs.target is not None else np.zeros(2, dtype=float)

        if obs.target is not None:
            self._last_target_seen_t = t_s
            if self._last_target_id != obs.target.target_id:
                self._last_target_id = obs.target.target_id
                self._conflict_until = -1e9

        phase = self._classify_phase(obs, v_hand, v_tgt)

        # Zero-pollution recentering: strictly ONLY in inter-trial blank or after target-loss quiet window
        can_recenter = obs.in_inter_trial_blank or (
            obs.target is None and (t_s - self._last_target_seen_t) >= self.recenter_quiet_s
        )
        if can_recenter:
            mag = float(np.hypot(self._stage_cmd[0], self._stage_cmd[1]))
            if mag > 0.5:
                decay = math.exp(-dt / 0.065)
                next_cmd = self._stage_cmd * decay
                if float(np.hypot(next_cmd[0], next_cmd[1])) < 0.5:
                    next_cmd[:] = 0.0
                dp_cmd = next_cmd - self._stage_cmd
                self._stage_cmd = next_cmd
                self._cmd_hist.append((t_s, self._stage_cmd.copy()))
                return MacroMicroCmd(
                    stage_target_px=self._stage_cmd.copy(),
                    dp_cmd_px=dp_cmd,
                    phase=phase,
                    gate="RECENTER_BLANK",
                    e_raw_px=np.zeros(2, dtype=float),
                    e_net_px=np.zeros(2, dtype=float),
                    conflict_detected=False,
                    recenter_active=True,
                )
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=phase,
                gate="RECENTER_IDLE",
                e_raw_px=np.zeros(2, dtype=float),
                e_net_px=np.zeros(2, dtype=float),
                conflict_detected=False,
                recenter_active=False,
            )

        if obs.target is None:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=phase,
                gate="NO_TARGET_HOLD",
                e_raw_px=np.zeros(2, dtype=float),
                e_net_px=np.zeros(2, dtype=float),
                conflict_detected=False,
                recenter_active=False,
            )

        # Dual-latency net-velocity residual prediction (active BOTH pre-click and during tracking)
        e_raw = np.asarray(obs.target.pos_px, dtype=float) - np.asarray(obs.cursor_px, dtype=float)
        v_net = v_tgt - v_hand
        lead_vec = np.clip(self.lead_gain * self.tau_eff_s * v_net, -self.max_lead_px, self.max_lead_px)
        p_vis_est = _eval_scurve_history(self._cmd_hist, t_s, self.tau_eff_s)
        dp_in_flight = self._stage_cmd - p_vis_est
        e_net = e_raw + lead_vec - dp_in_flight

        # Immediate conflict-aware yielding: human actively pulling opposite to raw target error
        # (checked only outside flick/flick-tail deceleration so decelerating landings are never blocked)
        v_h_mag = float(np.hypot(v_hand[0], v_hand[1]))
        e_r_mag = float(np.hypot(e_raw[0], e_raw[1]))
        e_n_mag = float(np.hypot(e_net[0], e_net[1]))
        if (
            (t_s - self._last_flick_t) >= 0.030
            and self.v_conflict_px_s < v_h_mag <= self.v_flick_px_s
            and e_r_mag > 3.0
        ):
            if float(np.dot(v_hand, e_raw)) < -0.25 * v_h_mag * e_r_mag:
                self._conflict_until = t_s + self.conflict_quiet_s
                return MacroMicroCmd(
                    stage_target_px=self._stage_cmd.copy(),
                    dp_cmd_px=np.zeros(2, dtype=float),
                    phase=phase,
                    gate="CONFLICT_YIELD",
                    e_raw_px=e_raw,
                    e_net_px=e_net,
                    conflict_detected=True,
                    recenter_active=False,
                )

        # Do not intervene mid-ballistic flick (preserves natural human throw feel)
        if phase == PHASE_BALLISTIC_FLICK:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=phase,
                gate="FLICK_DORMANT",
                e_raw_px=e_raw,
                e_net_px=e_net,
                conflict_detected=False,
                recenter_active=False,
            )

        if t_s < self._conflict_until:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=phase,
                gate="CONFLICT_QUIET",
                e_raw_px=e_raw,
                e_net_px=e_net,
                conflict_detected=False,
                recenter_active=False,
            )

        # Only engage micro-stage once cursor is within acquisition capture zone
        capture_radius = max(110.0, 2.0 * self.max_stage_px)
        if float(np.hypot(e_raw[0], e_raw[1])) > capture_radius:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=phase,
                gate="OUT_OF_CAPTURE",
                e_raw_px=e_raw,
                e_net_px=e_net,
                conflict_detected=False,
                recenter_active=False,
            )

        deadband_px = float(np.clip(self.deadband_frac * obs.target.radius_px, 1.5, 4.0))
        if e_n_mag <= deadband_px:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=phase,
                gate="IN_DEADBAND",
                e_raw_px=e_raw,
                e_net_px=e_net,
                conflict_detected=False,
                recenter_active=False,
            )

        if (t_s - self._last_cmd_t) < self.min_cmd_interval_s:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=phase,
                gate="INTERVAL_WAIT",
                e_raw_px=e_raw,
                e_net_px=e_net,
                conflict_detected=False,
                recenter_active=False,
            )

        gain = self.gain_pursuit if phase == PHASE_PURSUIT_TRACK else self.gain_landing
        dp_cmd = gain * e_net

        # Damp overshoot reversals ONLY on stationary targets; preserve full signed lead on moving targets
        tgt_speed = float(np.hypot(v_tgt[0], v_tgt[1]))
        if tgt_speed <= 25.0:
            for ax in (0, 1):
                if abs(e_raw[ax]) > 1e-3 and (e_raw[ax] * e_net[ax]) <= 0.0:
                    dp_cmd[ax] = 0.0

        # Apply optional calibrated X-axis asymmetry compensation
        if dp_cmd[0] > 0.0:
            dp_cmd[0] *= self.x_pos_calib_scale
        elif dp_cmd[0] < 0.0:
            dp_cmd[0] *= self.x_neg_calib_scale

        # Bound single-step kick and total stage envelope
        # On 85ms hardware targeting stationary points, cap landing kick to <=24 px to limit double-correction stacking
        step_cap = 24.0 if (self.tau_eff_s >= 0.05 and tgt_speed <= 25.0) else 42.0
        dp_cmd = _clip_vec_mag(dp_cmd, step_cap)
        next_cmd = np.clip(self._stage_cmd + dp_cmd, -self.max_stage_px, self.max_stage_px)
        actual_dp = next_cmd - self._stage_cmd
        if float(np.hypot(actual_dp[0], actual_dp[1])) < 0.8:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=phase,
                gate="STROKE_SATURATED",
                e_raw_px=e_raw,
                e_net_px=e_net,
                conflict_detected=False,
                recenter_active=False,
            )

        self._stage_cmd = next_cmd
        self._last_cmd_t = t_s
        self._cmd_hist.append((t_s, self._stage_cmd.copy()))
        gate = "PURSUIT_TRIM" if phase == PHASE_PURSUIT_TRACK else "LANDING_SNAP"
        return MacroMicroCmd(
            stage_target_px=self._stage_cmd.copy(),
            dp_cmd_px=actual_dp,
            phase=phase,
            gate=gate,
            e_raw_px=e_raw,
            e_net_px=e_net,
            conflict_detected=False,
            recenter_active=False,
        )


class LegacyMovingBaselineController:
    """
    Faithful ablation baseline replicating the 3 moving-target defects observed in `run_live_game.py`:
      - Pre-click gate requires `|v_hand| <= 45 px/s` (`PRE_MOVING` deadlock on moving targets)
      - Zero pre-click lead; click-only lead `0.068 * v_target` capped at +/-10.5 px WITHOUT subtracting v_hand
      - `45 ms` trim interval (< 85 ms physical plant) causing overlapping over-corrections
      - `tau = 65 ms` saccadic recenter bleed during high-speed hand flicks (`|v_hand| > 260 px/s`)
    """

    def __init__(
        self,
        max_stage_px: float = 65.0,
        min_cmd_interval_s: float = 0.045,
        pre_v_thresh_px_s: float = 45.0,
        flick_recenter_thresh_px_s: float = 260.0,
    ) -> None:
        self.max_stage_px = float(max_stage_px)
        self.min_cmd_interval_s = float(min_cmd_interval_s)
        self.pre_v_thresh_px_s = float(pre_v_thresh_px_s)
        self.flick_recenter_thresh_px_s = float(flick_recenter_thresh_px_s)
        self._stage_cmd = np.zeros(2, dtype=float)
        self._last_cmd_t = -1e9

    def reset(self) -> None:
        self._stage_cmd[:] = 0.0
        self._last_cmd_t = -1e9

    def step(self, obs: MacroMicroObs) -> MacroMicroCmd:
        t_s = float(obs.t_s)
        dt = max(1e-4, float(obs.dt_s))
        v_hand = np.asarray(obs.hand_vel_px_s, dtype=float)
        v_h_mag = float(np.hypot(v_hand[0], v_hand[1]))
        e_raw = (
            np.asarray(obs.target.pos_px, dtype=float) - np.asarray(obs.cursor_px, dtype=float)
            if obs.target is not None
            else np.zeros(2, dtype=float)
        )

        # Bug #2: Saccadic recenter bleed during fast hand flicks even while target is visible
        if (not obs.click_down) and v_h_mag > self.flick_recenter_thresh_px_s and float(np.hypot(self._stage_cmd[0], self._stage_cmd[1])) > 6.0:
            decay = math.exp(-dt / 0.065)
            next_cmd = self._stage_cmd * decay
            dp_cmd = next_cmd - self._stage_cmd
            self._stage_cmd = next_cmd
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=dp_cmd,
                phase=PHASE_BALLISTIC_FLICK,
                gate="LEGACY_SACCADE_RECENTER",
                e_raw_px=e_raw,
                e_net_px=e_raw,
                conflict_detected=False,
                recenter_active=True,
            )

        if obs.target is None:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=PHASE_IDLE,
                gate="NO_TARGET",
                e_raw_px=e_raw,
                e_net_px=e_raw,
                conflict_detected=False,
                recenter_active=False,
            )

        # Bug #1: Pre-click requires near-zero hand velocity -> deadlocks on moving targets
        if (not obs.click_down) and v_h_mag > self.pre_v_thresh_px_s:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=PHASE_PURSUIT_TRACK,
                gate="PRE_MOVING_BLOCK",
                e_raw_px=e_raw,
                e_net_px=e_raw,
                conflict_detected=False,
                recenter_active=False,
            )

        # Bug #3: Zero pre-click lead; insufficient click-only lead ignoring v_hand
        lead_vec = np.zeros(2, dtype=float)
        if obs.click_down:
            lead_vec = np.clip(0.068 * np.asarray(obs.target.vel_px_s, dtype=float), -10.5, 10.5)
        e_cmd = e_raw + lead_vec

        if float(np.hypot(e_raw[0], e_raw[1])) > 120.0:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=PHASE_IDLE,
                gate="OUT_OF_RANGE",
                e_raw_px=e_raw,
                e_net_px=e_cmd,
                conflict_detected=False,
                recenter_active=False,
            )

        if (t_s - self._last_cmd_t) < self.min_cmd_interval_s:
            return MacroMicroCmd(
                stage_target_px=self._stage_cmd.copy(),
                dp_cmd_px=np.zeros(2, dtype=float),
                phase=PHASE_IDLE,
                gate="COOLDOWN",
                e_raw_px=e_raw,
                e_net_px=e_cmd,
                conflict_detected=False,
                recenter_active=False,
            )

        dp_cmd = _clip_vec_mag(0.62 * e_cmd, 48.0)
        next_cmd = np.clip(self._stage_cmd + dp_cmd, -self.max_stage_px, self.max_stage_px)
        actual_dp = next_cmd - self._stage_cmd
        self._stage_cmd = next_cmd
        self._last_cmd_t = t_s
        return MacroMicroCmd(
            stage_target_px=self._stage_cmd.copy(),
            dp_cmd_px=actual_dp,
            phase=PHASE_IDLE,
            gate="LEGACY_TRIM",
            e_raw_px=e_raw,
            e_net_px=e_cmd,
            conflict_detected=False,
            recenter_active=False,
        )
