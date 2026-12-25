"""
dynamic_pointing_bench.py - 144 Hz ISO 9241-9 Dynamic Fitts' Law Benchmark (Sim & Live Dual-Mouse)
==================================================================================================
Evaluates rapid static & moving-target acquisition across 4 arms:
  1. HUMAN_ONLY         : Pure human visuomotor control (no micro-stage assistance)
  2. LEGACY_CONTINUOUS  : Reproduces the moving-target defects found in run_live_game.py
  3. PROPOSED_IDEAL_0MS : PhaseGatedMovingController upper bound with near-zero actuator delay
  4. PROPOSED_HW_85MS   : PhaseGatedMovingController driving an 85 ms delayed physical 3-RRR stage

Modes:
  --mode sim_eval  : Paired seeded Monte Carlo evaluation with delayed 2-phase human simulator,
                     saves CSV, JSON summary, and 300-DPI 3-panel comparison figure.
  --mode live      : Interactive 144 Hz OpenCV dark testbench window with blind randomized blocks.
                     Supports `--hw sim` (single-mouse + simulated 85 ms micro-stage) and
                     `--hw ws63` (real dual-mouse RawInput + WS63 COM4 micro-stage).
"""

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import math
import os
import sys
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from shared_control_hil.macro_micro_moving_controller import (
    LegacyMovingBaselineController,
    MacroMicroObs,
    MovingTargetState,
    PHASE_BALLISTIC_FLICK,
    PhaseGatedMovingController,
    PhysicalStagePlantSim,
)

LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

ARMS_ALL = ("HUMAN_ONLY", "LEGACY_CONTINUOUS", "PROPOSED_IDEAL_0MS", "PROPOSED_HW_85MS")
SCENARIOS = ("STATIC", "MOVING_UNIFORM", "MOVING_SINUSOID", "MOVING_STRAFE_FLIP")

ARENA_W = 1280
ARENA_H = 720
ARENA_MARGIN = 110.0


def _min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def _min_jerk_vel(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return 30.0 * s * s * (1.0 - s) * (1.0 - s)


def _make_trial_spec(trial_idx: int, rng: np.random.Generator) -> Dict:
    scenario = SCENARIOS[trial_idx % len(SCENARIOS)]
    center = np.array([0.5 * ARENA_W, 0.5 * ARENA_H], dtype=float)
    dist_px = float(rng.uniform(140.0, 320.0))
    # Bias angles primarily horizontal/diagonal like real aiming tasks
    if scenario == "STATIC":
        angle = float(rng.uniform(-math.pi, math.pi))
    else:
        base_ang = 0.0 if rng.random() < 0.5 else math.pi
        angle = base_ang + float(rng.uniform(-0.55, 0.55))
    radius_px = float(rng.uniform(12.0, 18.0))
    start_pos = center.copy()
    tgt_start = start_pos + dist_px * np.array([math.cos(angle), math.sin(angle)], dtype=float)
    tgt_start[0] = float(np.clip(tgt_start[0], ARENA_MARGIN + 60.0, ARENA_W - ARENA_MARGIN - 60.0))
    tgt_start[1] = float(np.clip(tgt_start[1], ARENA_MARGIN + 40.0, ARENA_H - ARENA_MARGIN - 40.0))
    true_dist = float(np.hypot(tgt_start[0] - start_pos[0], tgt_start[1] - start_pos[1]))
    id_bits = math.log2(true_dist / (2.0 * radius_px) + 1.0)

    speed = float(rng.uniform(110.0, 240.0))
    move_dir = 1.0 if rng.random() < 0.5 else -1.0
    if scenario == "MOVING_UNIFORM":
        diag_vy = float(rng.uniform(-0.35, 0.35)) * speed
        v0 = np.array([move_dir * speed, diag_vy], dtype=float)
        amp = 0.0
        omega = 0.0
        flip_t = 999.0
    elif scenario == "MOVING_SINUSOID":
        peak_v = float(rng.uniform(160.0, 260.0))
        omega = float(rng.uniform(2.8, 4.2))
        amp = peak_v / omega
        v0 = np.array([move_dir * peak_v, 0.0], dtype=float)
        flip_t = 999.0
    elif scenario == "MOVING_STRAFE_FLIP":
        v0 = np.array([move_dir * speed, 0.0], dtype=float)
        amp = 0.0
        omega = 0.0
        flip_t = float(rng.uniform(0.26, 0.36))
    else:
        v0 = np.zeros(2, dtype=float)
        amp = 0.0
        omega = 0.0
        flip_t = 999.0

    # Paired human motor noise draw (identical across arms for fair comparison)
    sigma_flick = 0.08 * true_dist + 14.0
    flick_noise = rng.normal(0.0, sigma_flick, size=2)
    # Also draw slight carry-over offset to test recenter pollution realistically on consecutive trials
    prev_stage_carry = np.array([float(rng.uniform(-42.0, 42.0)), float(rng.uniform(-22.0, 22.0))], dtype=float)
    corr_noise_1 = rng.normal(0.0, 5.5, size=2)
    corr_noise_2 = rng.normal(0.0, 3.5, size=2)
    pursuit_gain = float(rng.uniform(0.68, 0.78))
    return {
        "trial_idx": trial_idx,
        "scenario": scenario,
        "is_moving": scenario != "STATIC",
        "start_pos": start_pos,
        "tgt_start": tgt_start,
        "dist_px": true_dist,
        "radius_px": radius_px,
        "id_bits": id_bits,
        "v0": v0,
        "amp": amp,
        "omega": omega,
        "move_dir": move_dir,
        "flip_t": flip_t,
        "flick_noise": flick_noise,
        "corr_noise_1": corr_noise_1,
        "corr_noise_2": corr_noise_2,
        "pursuit_gain": pursuit_gain,
    }


class TargetTrajectory:
    """Deterministic target kinematics matching ISO 9241-9 dynamic scenarios."""

    def __init__(self, spec: Dict) -> None:
        self.spec = spec
        self.pos = spec["tgt_start"].copy()
        self.vel = spec["v0"].copy()
        self.flipped = False
        self.sin_phase = 0.0
        self.sin_center = spec["tgt_start"].copy()

    def step(self, t_trial: float, dt: float) -> MovingTargetState:
        sc = self.spec["scenario"]
        if sc == "MOVING_UNIFORM":
            self.pos += self.vel * dt
            if self.pos[0] < ARENA_MARGIN or self.pos[0] > ARENA_W - ARENA_MARGIN:
                self.vel[0] *= -1.0
                self.pos[0] = float(np.clip(self.pos[0], ARENA_MARGIN, ARENA_W - ARENA_MARGIN))
            if self.pos[1] < ARENA_MARGIN or self.pos[1] > ARENA_H - ARENA_MARGIN:
                self.vel[1] *= -1.0
                self.pos[1] = float(np.clip(self.pos[1], ARENA_MARGIN, ARENA_H - ARENA_MARGIN))
        elif sc == "MOVING_SINUSOID":
            self.sin_phase += self.spec["omega"] * dt
            d = self.spec["move_dir"]
            amp = self.spec["amp"]
            om = self.spec["omega"]
            self.pos[0] = float(np.clip(self.sin_center[0] + d * amp * math.sin(self.sin_phase), ARENA_MARGIN, ARENA_W - ARENA_MARGIN))
            self.vel[0] = d * amp * om * math.cos(self.sin_phase)
            self.vel[1] = 0.0
        elif sc == "MOVING_STRAFE_FLIP":
            if (not self.flipped) and t_trial >= self.spec["flip_t"]:
                self.vel[0] *= -1.0
                self.flipped = True
            self.pos += self.vel * dt
            if self.pos[0] < ARENA_MARGIN or self.pos[0] > ARENA_W - ARENA_MARGIN:
                self.vel[0] *= -1.0
                self.pos[0] = float(np.clip(self.pos[0], ARENA_MARGIN, ARENA_W - ARENA_MARGIN))
        else:
            self.vel[:] = 0.0

        return MovingTargetState(
            target_id=int(self.spec["trial_idx"]),
            pos_px=self.pos.copy(),
            vel_px_s=self.vel.copy(),
            radius_px=float(self.spec["radius_px"]),
        )


def _make_arm(arm: str) -> Tuple[Optional[object], Optional[PhysicalStagePlantSim]]:
    if arm == "HUMAN_ONLY":
        return None, None
    if arm == "LEGACY_CONTINUOUS":
        return (
            LegacyMovingBaselineController(max_stage_px=65.0, min_cmd_interval_s=0.045),
            PhysicalStagePlantSim(lag_s=0.085, backlash_px=1.2, pos_x_scale=0.82, neg_x_scale=1.18, hard_limit_px=65.0),
        )
    if arm == "PROPOSED_IDEAL_0MS":
        return (
            PhaseGatedMovingController(
                tau_eff_s=0.006,
                max_stage_px=55.0,
                min_cmd_interval_s=0.016,
                gain_landing=0.80,
                gain_pursuit=0.65,
            ),
            PhysicalStagePlantSim(lag_s=0.004, backlash_px=0.0, hard_limit_px=65.0),
        )
    if arm == "PROPOSED_HW_85MS":
        return (
            PhaseGatedMovingController(
                tau_eff_s=0.095,
                max_stage_px=55.0,
                min_cmd_interval_s=0.085,
                gain_landing=0.42,
                gain_pursuit=0.58,
                lead_gain=1.0,
            ),
            PhysicalStagePlantSim(lag_s=0.085, backlash_px=1.2, pos_x_scale=1.0, neg_x_scale=1.0, hard_limit_px=65.0),
        )
    raise ValueError(f"Unknown arm: {arm}")


def simulate_trial(spec: Dict, arm: str, carry_vec: np.ndarray, human_regime: str = "naive") -> Dict:
    """
    Simulate one paired trial at 144 Hz with a delayed two-phase human visuomotor model:
      - 185 ms visual perception delay + Miall & Wolpert efference copy of own hand motion
      - Phase 1: open-loop minimum-jerk ballistic flick (~160 ms) + signal-dependent noise
      - Phase 2: pursuit velocity tracking (gain ~0.72) + delayed corrective submovements
      - `human_regime="naive"`     : unaware user launches CORR #1 before micro-stage becomes visible
      - `human_regime="coadapted"` : practiced user trusts landing snap and waits until t>=flick+195ms
                                     before adding any redundant correction (identical for HUMAN_ONLY)
    """
    dt = 1.0 / 144.0
    vis_delay_s = 0.185
    max_t = 1.35
    flick_dur = 0.160
    corr_dur = 0.110

    ctrl, plant = _make_arm(arm)
    traj = TargetTrajectory(spec)

    # Seed realistic pre-trial stage carry-over offset (mimics ending the previous engagement off-center)
    init_carry = carry_vec.copy() if plant is not None else np.zeros(2, dtype=float)
    if plant is not None and ctrl is not None and float(np.hypot(init_carry[0], init_carry[1])) > 1.0:
        if arm == "LEGACY_CONTINUOUS":
            ctrl._stage_cmd = init_carry.copy()
            plant._last_cmd = init_carry.copy()
            plant._cmd_hist.append((-1.0, init_carry.copy()))
            plant._pos = init_carry.copy()
        else:
            # Proposed controller cleanly recentered during the prior inter-trial blank window
            blank_t = -0.35
            ctrl._stage_cmd = init_carry.copy()
            plant._last_cmd = init_carry.copy()
            plant._cmd_hist.append((blank_t, init_carry.copy()))
            plant._pos = init_carry.copy()
            while blank_t < 0.0:
                b_obs = MacroMicroObs(
                    t_s=blank_t,
                    dt_s=dt,
                    cursor_px=spec["start_pos"].copy(),
                    target=None,
                    hand_vel_px_s=np.zeros(2, dtype=float),
                    hand_acc_px_s2=np.zeros(2, dtype=float),
                    stage_pos_px=plant.pos_px,
                    click_down=False,
                    in_inter_trial_blank=True,
                )
                b_cmd = ctrl.step(b_obs)
                plant.apply_command(blank_t, b_cmd.stage_target_px)
                plant.step(blank_t)
                blank_t += dt

    # Offset initial hand so total cursor starts cleanly at arena center
    stage0 = plant.pos_px if plant is not None else np.zeros(2, dtype=float)
    hand_pos = spec["start_pos"].copy() - stage0
    hand_vel = np.zeros(2, dtype=float)
    prev_hand_vel = np.zeros(2, dtype=float)

    # Human flick target: aim at target start + partial open-loop extrapolation + paired motor noise
    flick_goal = spec["tgt_start"] + 0.65 * flick_dur * spec["v0"] + spec["flick_noise"]
    flick_start_hand = hand_pos.copy()
    flick_delta = flick_goal - spec["start_pos"]

    vis_hist: Deque[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=128)
    # Pre-fill visual delay buffer with initial state (t, cursor_px, tgt_pos, tgt_vel, hand_pos)
    for k in range(int(math.ceil(vis_delay_s / dt)) + 2):
        tk = -vis_delay_s + k * dt
        vis_hist.append((tk, spec["start_pos"].copy(), spec["tgt_start"].copy(), spec["v0"].copy(), hand_pos.copy()))

    corr_active = False
    corr_t0 = 0.0
    corr_end_t = flick_dur
    corr_delta = np.zeros(2, dtype=float)
    corr_progress_prev = 0.0
    corr_count = 0
    click_t: Optional[float] = None
    click_err_px = 999.0
    lag_signed_px = 0.0
    hit = False
    conflict_steps = 0
    active_motion_steps = 0
    recenter_pollution_px = 0.0
    max_stage_px = 0.0
    stage_pos_prev = stage0.copy()

    n_steps = int(max_t / dt)
    for i in range(n_steps):
        t_s = i * dt
        tgt = traj.step(t_s, dt)

        # Retrieve delayed visual observation seen by the human brain (t - 185 ms)
        t_look = t_s - vis_delay_s
        p_cur_seen, p_tgt_seen, v_tgt_seen, hand_seen = vis_hist[0][1], vis_hist[0][2], vis_hist[0][3], vis_hist[0][4]
        for ts, pc, pt, vt, hp in reversed(vis_hist):
            if ts <= t_look:
                p_cur_seen, p_tgt_seen, v_tgt_seen, hand_seen = pc, pt, vt, hp
                break

        # Miall & Wolpert forward-model (efference copy): human knows own hand displacement;
        # micro-stage displacements only become visible after vis_delay_s (185 ms).
        p_cur_brain = p_cur_seen + (hand_pos - hand_seen)
        p_tgt_brain = p_tgt_seen + 0.60 * vis_delay_s * v_tgt_seen
        e_brain = p_tgt_brain - p_cur_brain
        e_brain_mag = float(np.hypot(e_brain[0], e_brain[1]))

        # Human hand kinematics
        if t_s < flick_dur:
            # Phase 1: open-loop minimum-jerk ballistic throw
            s = (t_s + 0.5 * dt) / flick_dur
            v_flick = flick_delta * (_min_jerk_vel(s) / flick_dur)
            hand_vel_cmd = v_flick
            in_flick = True
        else:
            in_flick = False
            # Phase 2: imperfect pursuit velocity tracking + delayed corrective submovements
            v_pursuit = spec["pursuit_gain"] * v_tgt_seen
            is_coadapted_assist = (human_regime == "coadapted") and (arm != "HUMAN_ONLY")
            corr_start_gate_s = flick_dur + (0.195 if is_coadapted_assist else 0.120)
            max_corr_sub = 2
            v_corr = np.zeros(2, dtype=float)
            if corr_active:
                s_c = (t_s - corr_t0 + dt) / corr_dur
                if s_c >= 1.0:
                    prog = 1.0
                    corr_active = False
                    corr_end_t = t_s
                else:
                    prog = _min_jerk(s_c)
                v_corr = corr_delta * ((prog - corr_progress_prev) / dt)
                corr_progress_prev = prog
            elif corr_count < max_corr_sub and t_s >= corr_start_gate_s and (t_s - corr_end_t) >= 0.110:
                if e_brain_mag > 0.90 * spec["radius_px"]:
                    noise_c = spec["corr_noise_1"] if corr_count == 0 else spec["corr_noise_2"]
                    corr_delta = 0.85 * e_brain + noise_c
                    corr_t0 = t_s
                    corr_progress_prev = 0.0
                    corr_active = True
                    corr_count += 1

            hand_vel_cmd = v_pursuit + v_corr

        prev_hand_vel = hand_vel.copy()
        hand_vel = hand_vel_cmd
        hand_acc = (hand_vel - prev_hand_vel) / dt
        hand_pos = hand_pos + hand_vel * dt

        stage_pos = plant.pos_px if plant is not None else np.zeros(2, dtype=float)
        cursor_px = hand_pos + stage_pos

        # Update efference-copy estimate with current frame's hand advance before checking click
        p_cur_brain = p_cur_seen + (hand_pos - hand_seen)
        e_brain = p_tgt_brain - p_cur_brain
        e_brain_mag = float(np.hypot(e_brain[0], e_brain[1]))

        # Record visual state for delayed perception
        vis_hist.append((t_s, cursor_px.copy(), tgt.pos_px.copy(), tgt.vel_px_s.copy(), hand_pos.copy()))

        # Realistic click commit rule after visual verification window
        click_down = False
        max_corr_click = 2
        click_timeout_s = 0.620
        if (not corr_active) and t_s >= flick_dur + 0.085 and (t_s - corr_end_t) >= 0.085:
            if e_brain_mag <= 0.90 * spec["radius_px"] or corr_count >= max_corr_click or t_s >= click_timeout_s:
                click_down = True
                click_t = t_s
                e_true_now = float(np.hypot(tgt.pos_px[0] - cursor_px[0], tgt.pos_px[1] - cursor_px[1]))
                click_err_px = e_true_now
                hit = e_true_now <= spec["radius_px"]
                if spec["is_moving"]:
                    v_norm = float(np.hypot(tgt.vel_px_s[0], tgt.vel_px_s[1]))
                    if v_norm > 1.0:
                        v_hat = tgt.vel_px_s / v_norm
                        lag_signed_px = float(np.dot(cursor_px - tgt.pos_px, -v_hat))

        # Step micro-stage controller & plant
        if ctrl is not None and plant is not None:
            obs = MacroMicroObs(
                t_s=t_s,
                dt_s=dt,
                cursor_px=cursor_px,
                target=tgt,
                hand_vel_px_s=hand_vel,
                hand_acc_px_s2=hand_acc,
                stage_pos_px=stage_pos,
                click_down=click_down,
                in_inter_trial_blank=False,
            )
            cmd = ctrl.step(obs)
            plant.apply_command(t_s, cmd.stage_target_px)
            stage_new, stage_vel = plant.step(t_s)
            dp_stg = stage_new - stage_pos_prev
            stage_pos_prev = stage_new.copy()
            max_stage_px = max(max_stage_px, float(max(abs(stage_new[0]), abs(stage_new[1]))))

            # Objective recenter pollution: stage motion caused by active recentering during a live target
            if cmd.recenter_active:
                recenter_pollution_px += float(np.hypot(dp_stg[0], dp_stg[1]))
            elif in_flick:
                vh_m_f = float(np.hypot(hand_vel[0], hand_vel[1]))
                vs_m_f = float(np.hypot(stage_vel[0], stage_vel[1]))
                if vh_m_f > 200.0 and vs_m_f > 25.0 and float(np.dot(hand_vel, stage_vel)) < -0.25 * vh_m_f * vs_m_f:
                    recenter_pollution_px += float(np.hypot(dp_stg[0], dp_stg[1]))

            # Objective conflict: opposing human & actual physical micro-stage velocities
            vh_m = float(np.hypot(hand_vel[0], hand_vel[1]))
            vs_m = float(np.hypot(stage_vel[0], stage_vel[1]))
            if vh_m > 100.0 and vs_m > 25.0:
                active_motion_steps += 1
                if float(np.dot(hand_vel, stage_vel)) < -0.25 * vh_m * vs_m:
                    conflict_steps += 1

        if click_down:
            break

    if click_t is None:
        click_t = max_t
        stage_pos = plant.pos_px if plant is not None else np.zeros(2, dtype=float)
        cursor_px = hand_pos + stage_pos
        click_err_px = float(np.hypot(traj.pos[0] - cursor_px[0], traj.pos[1] - cursor_px[1]))
        hit = click_err_px <= spec["radius_px"]

    tp_bps = float(spec["id_bits"]) / max(0.05, float(click_t))
    conflict_pct = (100.0 * conflict_steps / active_motion_steps) if active_motion_steps > 0 else 0.0
    sat_flag = bool(plant is not None and (plant.saturated_any or max_stage_px >= 0.95 * plant.hard_limit_px))
    return {
        "regime": human_regime,
        "trial_idx": int(spec["trial_idx"]),
        "scenario": spec["scenario"],
        "is_moving": bool(spec["is_moving"]),
        "arm": arm,
        "dist_px": round(float(spec["dist_px"]), 2),
        "radius_px": round(float(spec["radius_px"]), 2),
        "id_bits": round(float(spec["id_bits"]), 3),
        "hit": int(hit),
        "first_click_err_px": round(float(click_err_px), 3),
        "acq_time_ms": round(float(click_t) * 1000.0, 2),
        "throughput_bits_s": round(tp_bps, 3),
        "conflict_rate_pct": round(conflict_pct, 2),
        "had_conflict": int(conflict_steps > 0),
        "lag_signed_px": round(float(lag_signed_px), 3),
        "recenter_pollution_px": round(float(recenter_pollution_px), 3),
        "max_stage_px": round(float(max_stage_px), 2),
        "saturated": int(sat_flag),
    }


def _agg_group(rows: List[Dict]) -> Dict:
    if not rows:
        return {}
    errs = [r["first_click_err_px"] for r in rows]
    hits = [r["hit"] for r in rows]
    times = [r["acq_time_ms"] for r in rows]
    tps = [r["throughput_bits_s"] for r in rows]
    confs = [r["had_conflict"] for r in rows]
    lags = [r["lag_signed_px"] for r in rows if r["is_moving"]]
    polls = [r["recenter_pollution_px"] for r in rows]
    sats = [r["saturated"] for r in rows]
    max_s = [r["max_stage_px"] for r in rows]
    return {
        "n": len(rows),
        "hit_rate_pct": round(100.0 * float(np.mean(hits)), 2),
        "err_mean_px": round(float(np.mean(errs)), 2),
        "err_med_px": round(float(np.median(errs)), 2),
        "acq_time_ms": round(float(np.mean(times)), 1),
        "throughput_bits_s": round(float(np.mean(tps)), 2),
        "conflict_rate_pct": round(100.0 * float(np.mean(confs)), 2),
        "lag_signed_px": round(float(np.mean(lags)), 2) if lags else 0.0,
        "recenter_pollution_px": round(float(np.mean(polls)), 2),
        "max_stage_mean_px": round(float(np.mean(max_s)), 2),
        "saturation_rate_pct": round(100.0 * float(np.mean(sats)), 2),
    }


def _paired_wilcoxon(rows_a: List[Dict], rows_b: List[Dict], field: str) -> Dict:
    a = np.array([r[field] for r in rows_a], dtype=float)
    b = np.array([r[field] for r in rows_b], dtype=float)
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "med_diff": 0.0, "p_value": 1.0}
    try:
        res = stats.wilcoxon(a, b)
        p_val = float(res.pvalue)
    except Exception:
        p_val = 1.0
    return {
        "mean_diff": round(float(np.mean(diff)), 3),
        "med_diff": round(float(np.median(diff)), 3),
        "p_value": float(f"{p_val:.4e}"),
    }


def _plot_sim_comparison(summary: Dict, all_rows: List[Dict], out_path: str) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "grid.alpha": 0.30,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    })
    labels_short = {
        "HUMAN_ONLY": "Human\nOnly",
        "LEGACY_CONTINUOUS": "Legacy\nCont.",
        "PROPOSED_IDEAL_0MS": "Proposed\n(0 ms)",
        "PROPOSED_HW_85MS": "Proposed\n(HW 85 ms)",
    }
    x = np.arange(len(ARMS_ALL))
    w = 0.36
    c_naive = "#5dade2"
    c_coad = "#1b4f72"

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), constrained_layout=True)

    # Panel 1: Moving-target first-click mean error (Naive vs Co-Adapted)
    e_n = [summary["regimes"]["naive"]["moving"][a]["err_mean_px"] for a in ARMS_ALL]
    e_c = [summary["regimes"]["coadapted"]["moving"][a]["err_mean_px"] for a in ARMS_ALL]
    b1 = axes[0].bar(x - w / 2, e_n, width=w, color=c_naive, edgecolor="#154360", lw=0.7, label="Naive User")
    b2 = axes[0].bar(x + w / 2, e_c, width=w, color=c_coad, edgecolor="#0b2538", lw=0.7, label="Co-Adapted User")
    for b, v in zip(list(b1) + list(b2), e_n + e_c):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    axes[0].set_ylim(0, max(max(e_n), max(e_c)) * 1.25)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels_short[a] for a in ARMS_ALL], fontsize=7.9)
    axes[0].set_ylabel("First-Click Mean Error (px)")
    axes[0].set_title("(a) Moving-Target First-Click Error")
    axes[0].grid(True, axis="y")
    axes[0].legend(loc="upper right", fontsize=7.3)

    # Panel 2: Moving-target Hit Rate (%) (Naive vs Co-Adapted) + Co-Adapted Throughput (bits/s)
    h_n = [summary["regimes"]["naive"]["moving"][a]["hit_rate_pct"] for a in ARMS_ALL]
    h_c = [summary["regimes"]["coadapted"]["moving"][a]["hit_rate_pct"] for a in ARMS_ALL]
    tp_c = [summary["regimes"]["coadapted"]["moving"][a]["throughput_bits_s"] for a in ARMS_ALL]
    bh1 = axes[1].bar(x - w / 2, h_n, width=w, color="#76d7c4", edgecolor="#0e6251", lw=0.7, label="Hit% (Naive)")
    bh2 = axes[1].bar(x + w / 2, h_c, width=w, color="#117864", edgecolor="#0b3d33", lw=0.7, label="Hit% (Co-Adapted)")
    for b, v in zip(list(bh1) + list(bh2), h_n + h_c):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax1_r = axes[1].twinx()
    ax1_r.plot(x, tp_c, "-D", color="#8e44ad", lw=1.9, ms=5.2, label="TP bps (Co-Adapted)")
    axes[1].set_ylim(0, 120)
    ax1_r.set_ylim(0, max(tp_c) * 1.45 + 0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([labels_short[a] for a in ARMS_ALL], fontsize=7.9)
    axes[1].set_ylabel("Hit Rate (%)")
    ax1_r.set_ylabel("Effective Throughput (bits/s)", color="#8e44ad")
    axes[1].set_title("(b) Moving-Target Hit Rate & Throughput")
    axes[1].grid(True, axis="y")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9)

    # Panel 3: Conflict Rate (%) & Flick Recenter Pollution (px) — Co-Adapted Moving Targets
    confs = [summary["regimes"]["coadapted"]["moving"][a]["conflict_rate_pct"] for a in ARMS_ALL]
    polls = [summary["regimes"]["coadapted"]["moving"][a]["recenter_pollution_px"] for a in ARMS_ALL]
    bc = axes[2].bar(x - w / 2, confs, width=w, color="#e74c3c", alpha=0.88, edgecolor="#641e16", lw=0.7, label="Conflict Trials (%)")
    for b, v in zip(bc, confs):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2_r = axes[2].twinx()
    bp = ax2_r.bar(x + w / 2, polls, width=w, color="#f39c12", alpha=0.88, edgecolor="#7e5109", lw=0.7, label="Recenter Pollution (px)")
    for b, v in zip(bp, polls):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#7e5109", fontweight="bold")
    axes[2].set_ylim(0, max(max(confs), 20.0) * 1.32)
    ax2_r.set_ylim(0, max(max(polls), 5.0) * 1.35)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([labels_short[a] for a in ARMS_ALL], fontsize=7.9)
    axes[2].set_ylabel("Trials with Opposing Conflict (%)")
    ax2_r.set_ylabel("Flick Recenter Pollution (px)", color="#7e5109")
    axes[2].set_title("(c) Conflict & Flick Recenter Pollution")
    axes[2].grid(True, axis="y")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_sim_eval(trials: int, seed: int) -> int:
    os.makedirs(LOGS_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_per_arm = max(4, int(trials) // len(ARMS_ALL))
    specs = [_make_trial_spec(i, rng) for i in range(n_per_arm)]
    carries = [np.array([float(rng.uniform(-42.0, 42.0)), float(rng.uniform(-22.0, 22.0))], dtype=float) for _ in specs]

    all_rows: List[Dict] = []
    for regime in ("naive", "coadapted"):
        for arm in ARMS_ALL:
            for spec, carry in zip(specs, carries):
                all_rows.append(simulate_trial(spec, arm, carry, human_regime=regime))

    csv_path = os.path.join(LOGS_DIR, "dynamic_bench_sim_trials.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary: Dict = {
        "mode": "sim_eval",
        "seed": seed,
        "trials_per_regime": n_per_arm * len(ARMS_ALL),
        "trials_total": len(all_rows),
        "trials_per_arm": n_per_arm,
        "regimes": {},
    }
    for regime in ("naive", "coadapted"):
        reg_rows = [r for r in all_rows if r["regime"] == regime]
        reg_dict: Dict = {"overall": {}, "static": {}, "moving": {}, "paired_tests_moving": {}}
        for arm in ARMS_ALL:
            a_rows = [r for r in reg_rows if r["arm"] == arm]
            reg_dict["overall"][arm] = _agg_group(a_rows)
            reg_dict["static"][arm] = _agg_group([r for r in a_rows if not r["is_moving"]])
            reg_dict["moving"][arm] = _agg_group([r for r in a_rows if r["is_moving"]])
        hw_mv = [r for r in reg_rows if r["arm"] == "PROPOSED_HW_85MS" and r["is_moving"]]
        hu_mv = [r for r in reg_rows if r["arm"] == "HUMAN_ONLY" and r["is_moving"]]
        lg_mv = [r for r in reg_rows if r["arm"] == "LEGACY_CONTINUOUS" and r["is_moving"]]
        reg_dict["paired_tests_moving"] = {
            "HW_vs_HUMAN_err_px": _paired_wilcoxon(hw_mv, hu_mv, "first_click_err_px"),
            "HW_vs_HUMAN_tp_bps": _paired_wilcoxon(hw_mv, hu_mv, "throughput_bits_s"),
            "HW_vs_LEGACY_err_px": _paired_wilcoxon(hw_mv, lg_mv, "first_click_err_px"),
            "HW_vs_LEGACY_tp_bps": _paired_wilcoxon(hw_mv, lg_mv, "throughput_bits_s"),
            "HW_vs_LEGACY_poll_px": _paired_wilcoxon(hw_mv, lg_mv, "recenter_pollution_px"),
        }
        summary["regimes"][regime] = reg_dict

    json_path = os.path.join(LOGS_DIR, "dynamic_bench_sim_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig_path = os.path.join(LOGS_DIR, "dynamic_bench_sim_comparison.png")
    _plot_sim_comparison(summary, all_rows, fig_path)

    for regime in ("naive", "coadapted"):
        rd = summary["regimes"][regime]
        print(f"\n=== REGIME: {regime.upper()} ({n_per_arm * len(ARMS_ALL)} trials, {n_per_arm}/arm, seed={seed}) ===")
        for split in ("overall", "static", "moving"):
            print(f"\n[{regime.upper()} | {split.upper()}]")
            print(f"{'Arm':<20} {'Hit%':>6} {'ErrMean':>8} {'ErrMed':>7} {'TimeMs':>7} {'TP bps':>7} {'Conf%':>7} {'LagPx':>7} {'PollPx':>7} {'Sat%':>6}")
            for arm in ARMS_ALL:
                d = rd[split][arm]
                print(
                    f"{arm:<20} {d['hit_rate_pct']:6.1f} {d['err_mean_px']:8.2f} {d['err_med_px']:7.2f} "
                    f"{d['acq_time_ms']:7.1f} {d['throughput_bits_s']:7.2f} {d['conflict_rate_pct']:7.1f} "
                    f"{d['lag_signed_px']:7.2f} {d['recenter_pollution_px']:7.2f} {d['saturation_rate_pct']:6.1f}"
                )
        print(f"\n[{regime.upper()} | PAIRED WILCOXON - MOVING TARGETS]")
        for k, v in rd["paired_tests_moving"].items():
            print(f"  {k:<24}: mean_diff={v['mean_diff']:+.3f}, med_diff={v['med_diff']:+.3f}, p={v['p_value']:.4e}")
    print(f"\nSaved: {csv_path}\nSaved: {json_path}\nSaved: {fig_path}")
    return 0


def run_live_bench(
    blocks: int,
    trials_per_arm: int,
    arms_csv: str,
    hw_mode: str,
    smoke_frames: int,
    seed: int,
) -> int:
    os.makedirs(LOGS_DIR, exist_ok=True)
    arms = [a.strip() for a in arms_csv.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS_ALL:
            raise ValueError(f"Unsupported arm in --arms: {a}")

    from mouse_sensor import HighPrecisionMouseSensor

    win_name = "144 Hz Dynamic Fitts' Law Benchmark (ESC to exit)"
    rng = np.random.default_rng(seed)

    sensor = HighPrecisionMouseSensor(dpi=3200)
    sensor.start()
    use_ws63 = False
    calibrator = None
    if hw_mode == "ws63":
        try:
            from shared_control_hil.fast_self_calib import FastSelfCalibrator
            calibrator = FastSelfCalibrator()
            calibrator.ensure_trainer()
            use_ws63 = True
            print("[LIVE] WS63 COM4 connected — running physical dual-mouse mode.")
        except Exception as exc:
            print(f"[LIVE][WARN] WS63 unavailable ({exc}); falling back to --hw sim.")

    # Build blind randomized schedule across blocks
    schedule: List[Tuple[int, str, Dict]] = []
    tid_counter = 0
    for b in range(blocks):
        arm_order = list(arms)
        rng.shuffle(arm_order)
        for arm in arm_order:
            for _ in range(trials_per_arm):
                schedule.append((b, arm, _make_trial_spec(tid_counter, rng)))
                tid_counter += 1

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, ARENA_W, ARENA_H)

    # Mouse click state via OpenCV callback
    click_state = {"down": False, "pressed": False}

    def _on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_state["down"] = True
            click_state["pressed"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            click_state["down"] = False

    cv2.setMouseCallback(win_name, _on_mouse)

    results: List[Dict] = []
    frames_rendered = 0
    px_per_cnt = 0.25
    try:
        for idx, (blk, arm, spec) in enumerate(schedule):
            ctrl, plant = _make_arm(arm)
            traj = TargetTrajectory(spec)
            t_start = time.perf_counter()
            t_prev = t_start
            prev_hand_xy = np.array(
                sensor.get_hand_position() if use_ws63 and sensor.get_hand_event_count() > 0 else sensor.get_position(),
                dtype=float,
            )
            hand_pos = spec["start_pos"].copy()
            hand_vel = np.zeros(2, dtype=float)
            prev_hand_vel = np.zeros(2, dtype=float)
            in_blank = True
            blank_end = t_start + 0.35
            conflict_steps = 0
            active_motion_steps = 0
            recenter_pollution_px = 0.0
            max_stage_px = 0.0
            stage_prev = np.zeros(2, dtype=float)
            click_state["pressed"] = False

            while True:
                t_now = time.perf_counter()
                dt = max(1e-4, min(0.05, t_now - t_prev))
                t_prev = t_now
                t_trial = t_now - blank_end

                cur_hand_xy = np.array(
                    sensor.get_hand_position() if use_ws63 and sensor.get_hand_event_count() > 0 else sensor.get_position(),
                    dtype=float,
                )
                d_hand_px = (cur_hand_xy - prev_hand_xy) * px_per_cnt
                prev_hand_xy = cur_hand_xy
                prev_hand_vel = hand_vel.copy()
                alpha_v = min(1.0, dt / 0.014)
                hand_vel = (1.0 - alpha_v) * hand_vel + alpha_v * (d_hand_px / dt)
                hand_acc = (hand_vel - prev_hand_vel) / dt
                hand_pos = np.clip(hand_pos + d_hand_px, 20.0, np.array([ARENA_W - 20.0, ARENA_H - 20.0]))

                if t_now < blank_end:
                    in_blank = True
                    tgt_state = None
                    if ctrl is not None and plant is not None:
                        b_cmd = ctrl.step(
                            MacroMicroObs(
                                t_s=t_now - t_start,
                                dt_s=dt,
                                cursor_px=hand_pos + plant.pos_px,
                                target=None,
                                hand_vel_px_s=hand_vel,
                                hand_acc_px_s2=hand_acc,
                                stage_pos_px=plant.pos_px,
                                click_down=False,
                                in_inter_trial_blank=True,
                            )
                        )
                        plant.apply_command(t_now - t_start, b_cmd.stage_target_px)
                        plant.step(t_now - t_start)
                    cursor_px = hand_pos + (plant.pos_px if plant is not None else np.zeros(2, dtype=float))
                else:
                    in_blank = False
                    tgt_state = traj.step(max(0.0, t_trial), dt)
                    stage_pos = plant.pos_px if plant is not None else np.zeros(2, dtype=float)
                    cursor_px = hand_pos + stage_pos
                    if ctrl is not None and plant is not None:
                        cmd = ctrl.step(
                            MacroMicroObs(
                                t_s=t_now - t_start,
                                dt_s=dt,
                                cursor_px=cursor_px,
                                target=tgt_state,
                                hand_vel_px_s=hand_vel,
                                hand_acc_px_s2=hand_acc,
                                stage_pos_px=stage_pos,
                                click_down=click_state["down"],
                                in_inter_trial_blank=False,
                            )
                        )
                        plant.apply_command(t_now - t_start, cmd.stage_target_px)
                        stage_new, stage_vel = plant.step(t_now - t_start)
                        if use_ws63 and calibrator is not None and getattr(calibrator, "trainer", None) is not None:
                            p_cnt = calibrator.J_screen_to_stage @ (-stage_new)
                            try:
                                u1, u2, _, _ = calibrator.stage_pos_to_pulses(
                                    calibrator.trainer.manifold, float(p_cnt[0]), float(p_cnt[1])
                                )
                                calibrator.trainer.driver.send_raw_pulses(u1, u2)
                            except Exception:
                                pass
                        dp_stg = stage_new - stage_prev
                        stage_prev = stage_new.copy()
                        max_stage_px = max(max_stage_px, float(max(abs(stage_new[0]), abs(stage_new[1]))))
                        if cmd.recenter_active:
                            recenter_pollution_px += float(np.hypot(dp_stg[0], dp_stg[1]))
                        elif t_trial < 0.160:
                            vh_m_f = float(np.hypot(hand_vel[0], hand_vel[1]))
                            vs_m_f = float(np.hypot(stage_vel[0], stage_vel[1]))
                            if vh_m_f > 200.0 and vs_m_f > 25.0 and float(np.dot(hand_vel, stage_vel)) < -0.25 * vh_m_f * vs_m_f:
                                recenter_pollution_px += float(np.hypot(dp_stg[0], dp_stg[1]))
                        vh_m = float(np.hypot(hand_vel[0], hand_vel[1]))
                        vs_m = float(np.hypot(stage_vel[0], stage_vel[1]))
                        if vh_m > 100.0 and vs_m > 25.0:
                            active_motion_steps += 1
                            if float(np.dot(hand_vel, stage_vel)) < -0.25 * vh_m * vs_m:
                                conflict_steps += 1
                        cursor_px = hand_pos + stage_new

                # Render dark 144 Hz canvas (blinded: do NOT display arm name!)
                canvas = np.full((ARENA_H, ARENA_W, 3), 24, dtype=np.uint8)
                cv2.rectangle(canvas, (int(ARENA_MARGIN), int(ARENA_MARGIN)), (int(ARENA_W - ARENA_MARGIN), int(ARENA_H - ARENA_MARGIN)), (55, 55, 62), 1)
                if tgt_state is not None:
                    tx, ty = int(round(tgt_state.pos_px[0])), int(round(tgt_state.pos_px[1]))
                    tr = int(round(tgt_state.radius_px))
                    cv2.circle(canvas, (tx, ty), tr, (60, 145, 255), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (tx, ty), max(2, tr // 4), (255, 255, 255), -1, cv2.LINE_AA)
                cx, cy = int(round(cursor_px[0])), int(round(cursor_px[1]))
                cv2.line(canvas, (cx - 10, cy), (cx + 10, cy), (80, 255, 140), 1, cv2.LINE_AA)
                cv2.line(canvas, (cx, cy - 10), (cx, cy + 10), (80, 255, 140), 1, cv2.LINE_AA)
                hud = f"Block {blk+1}/{blocks} | Trial {idx+1}/{len(schedule)} | BLIND ARM | hw={hw_mode} | ESC=exit"
                cv2.putText(canvas, hud, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (210, 215, 220), 1, cv2.LINE_AA)
                cv2.imshow(win_name, canvas)
                frames_rendered += 1

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    raise KeyboardInterrupt
                if smoke_frames > 0 and frames_rendered >= smoke_frames:
                    print(f"[SMOKE] Rendered {frames_rendered} frames cleanly in --mode live --hw {hw_mode}.")
                    return 0

                if (not in_blank) and click_state["pressed"] and tgt_state is not None:
                    err_px = float(np.hypot(tgt_state.pos_px[0] - cursor_px[0], tgt_state.pos_px[1] - cursor_px[1]))
                    hit = err_px <= tgt_state.radius_px
                    acq_s = max(0.05, t_trial)
                    lag_px = 0.0
                    if spec["is_moving"] and np.hypot(tgt_state.vel_px_s[0], tgt_state.vel_px_s[1]) > 1.0:
                        v_hat = tgt_state.vel_px_s / float(np.hypot(tgt_state.vel_px_s[0], tgt_state.vel_px_s[1]))
                        lag_px = float(np.dot(cursor_px - tgt_state.pos_px, -v_hat))
                    results.append({
                        "trial_idx": int(spec["trial_idx"]),
                        "block": blk,
                        "arm": arm,
                        "scenario": spec["scenario"],
                        "is_moving": bool(spec["is_moving"]),
                        "id_bits": round(float(spec["id_bits"]), 3),
                        "hit": int(hit),
                        "first_click_err_px": round(err_px, 3),
                        "acq_time_ms": round(acq_s * 1000.0, 2),
                        "throughput_bits_s": round(float(spec["id_bits"]) / acq_s, 3),
                        "conflict_rate_pct": round((100.0 * conflict_steps / active_motion_steps) if active_motion_steps else 0.0, 2),
                        "had_conflict": int(conflict_steps > 0),
                        "lag_signed_px": round(lag_px, 3),
                        "recenter_pollution_px": round(recenter_pollution_px, 3),
                        "max_stage_px": round(max_stage_px, 2),
                        "saturated": int(max_stage_px >= 61.75),
                    })
                    break

                # Target 144 Hz frame pacing
                rem = (1.0 / 144.0) - (time.perf_counter() - t_now)
                if rem > 0.0005:
                    time.sleep(rem)
    except KeyboardInterrupt:
        print("\n[LIVE] Exited early via ESC / Ctrl+C.")
    finally:
        cv2.destroyAllWindows()
        sensor.stop()
        if calibrator is not None:
            calibrator.close()

    if results:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_p = os.path.join(LOGS_DIR, f"dynamic_bench_live_{ts}.csv")
        json_p = os.path.join(LOGS_DIR, f"dynamic_bench_live_{ts}.json")
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        summary = {"timestamp": ts, "hw_mode": hw_mode, "overall": {}, "moving": {}}
        for a in arms:
            summary["overall"][a] = _agg_group([r for r in results if r["arm"] == a])
            summary["moving"][a] = _agg_group([r for r in results if r["arm"] == a and r["is_moving"]])
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\n[LIVE] Saved {len(results)} blind trials -> {csv_p} | {json_p}")
        for a in arms:
            d = summary["overall"][a]
            if d:
                print(f"  {a:<20} n={d['n']:>3} hit={d['hit_rate_pct']:5.1f}% err={d['err_mean_px']:5.1f}px tp={d['throughput_bits_s']:.2f}bps conf={d['conflict_rate_pct']:4.1f}%")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="144 Hz Dynamic Fitts' Law Benchmark for Macro-Micro Shared Control")
    parser.add_argument("--mode", choices=["sim_eval", "live"], default="sim_eval")
    parser.add_argument("--trials", type=int, default=240, help="Total trials for sim_eval (split evenly across 4 arms)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--trials-per-arm", type=int, default=6)
    parser.add_argument("--arms", type=str, default="HUMAN_ONLY,LEGACY_CONTINUOUS,PROPOSED_HW_85MS")
    parser.add_argument("--hw", choices=["sim", "ws63"], default="sim")
    parser.add_argument("--smoke-frames", type=int, default=0, help="Exit after rendering N frames in live mode (smoke test)")
    args = parser.parse_args()

    if args.mode == "sim_eval":
        return run_sim_eval(trials=args.trials, seed=args.seed)
    return run_live_bench(
        blocks=args.blocks,
        trials_per_arm=args.trials_per_arm,
        arms_csv=args.arms,
        hw_mode=args.hw,
        smoke_frames=args.smoke_frames,
        seed=args.seed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
