# Paper Assets & Ground-Truth Index (`paper/`)

> **Title**: *Sub-100-ms, 25-$\mu$m-Class Point-to-Point Positioning of a High-Backlash 3-RRR Parallel Mechanism via Sub-Microsecond Ballistic Control and In-Flight Switching*  
> **Author**: Qiuhan Liu (School of Mechanical and Electronic Engineering, Wuhan University of Technology, Wuhan 430070, China)  
> **Target Venues**: *IEEE Transactions on Instrumentation and Measurement (IEEE TIM)* / *IEEE/ASME Transactions on Mechatronics (IEEE T-MECH)*  
> **Frozen Hardware/Code Baseline**: Commit `45ea2aa`  
> **Paper Audit & Remediation**: Step A1 (raw & symmetric trimmed-3 statistics, LP formulation, dual-rate PWM, `ng2003optical` citation, regenerated 300-DPI figures)

---

## 1. Deliverable Files

| File / Folder | Purpose | Status |
| :--- | :--- | :--- |
| `paper/manuscript.md` | Publication-clean Markdown manuscript aligned with raw CSVs & code | Step A1 verified |
| `paper/latex/main.tex` | Complete `\documentclass[journal]{IEEEtran}` Overleaf source (`booktabs`, `algorithm`, `IEEEproof`) | Ready for Overleaf |
| `paper/latex/references.bib` | 15 verified BibTeX references (`[1]`–`[15]`, including `ng2003optical`) | Synced with `paper/references.bib` |
| `paper/latex/figures/` | Regenerated 300-DPI PNG figures matching Figs. 2–5 in `main.tex` | Visually inspected |
| `paper/paper_overleaf_submission.zip` | Direct Overleaf upload archive (`main.tex`, `references.bib`, `figures/*.png`) | Repackaged (Step A1) |
| `plot_paper_figures.py` | Deterministic generator producing clean 300-DPI Figs. 2–5 from frozen CSVs | Clean labels verified |
| `paper/PAPER_OUTLINE.md` | Early pre-redesign brainstorm outline (superseded; retained only for history) | Archived |

> **One Remaining Manual Action Before Journal Submission**: Capture and label an overhead hardware photograph and place it at `paper/latex/figures/fig0_hardware_photo.jpg` (Fig. 1 currently renders a safe `\IfFileExists` framed placeholder box so Overleaf compiles cleanly without errors).

---

## 2. Figure Mapping (Manuscript & LaTeX)

| Paper Fig. # | File Name (under `figures/`) | Source Data (`experiments/`) | Key Findings Shown |
| :---: | :--- | :--- | :--- |
| **Fig. 1** | `fig0_hardware_photo.jpg` *(author upload)* | Physical testbed photo | Dual-Y 3-RRR stage & 3200-DPI optical sensor layout |
| **Fig. 2** | `fig1_deadzone_3regime.png` | `deadzone_gain_fit.csv`, `step_scan.csv` | Deadzone plateau ($\le 15\ \mu\text{s}$), breakaway ($\pm 20\ \mu\text{s}$), Stribeck slide, $8.15 \pm 5.17\ \text{cnt}$ stick-slip jumps |
| **Fig. 3** | `fig2_short_arm_jacobian.png` | `real_jacobian_2x2.csv`, `real_jacobian_2x2_short_arm.csv` | $-49.6\%$ $u_2$ gain compression ($4.332 \to 2.182\ \text{cnt}/\mu\text{s}$), $K_+$ vs. $K_-$ asymmetry |
| **Fig. 4** | `fig3_ablation_evolution.png` | `ablation_evolution.csv`, `short_ablation_trials.csv` | 4-stage architecture progression (`41.95 -> 3.31 cnt` raw) & `NO_PRELOAD` / `STAGE1_ONLY` rollbacks (Sym-Trim-3 & Raw) |
| **Fig. 5** | `fig4_gate1_gate2a_results.png` | `gate1_30_20_eval.csv`, `gate2_6dir_eval.csv` | Protocol I 12-shot convergence (`2.18` raw / `1.96` sym-3) & Protocol II 6-dir residuals (`3.31` raw / `3.18` sym-3, `98.2 ms`) |

---

## 3. Verified Quantitative Results (`1 count = 7.9375 µm` at 3200 DPI)

- **Workspace (Fixed-Aspect LP Manifold, $\alpha = 1.3$, $m_{\text{safe}} = 43.0\ \text{cnt}$)**: Semi-spans $390.0 \times 300.0\ \text{counts}$ ($3.096 \times 2.381\ \text{mm}$); bilateral full span $\pm 390.0 \times \pm 300.0\ \text{counts}$ ($780.0 \times 600.0\ \text{counts}$, $6.191 \times 4.763\ \text{mm}$); offset $[150.0, 220.0]^T$; equilibrium $\mathbf{u}_0^* = [1496.0, 1466.0]^T\ \mu\text{s}$ with $u_{y1} + u_{y2} = 3000\ \mu\text{s}$.
- **Short-Arm Gain & Compliance**: $J_{\text{short}} = \begin{bmatrix} +2.0222 & -1.6941 \\ -0.2595 & -1.3760 \end{bmatrix}\ \text{cnt}/\mu\text{s}$; sensitivity $|du_1| = 2.039\ \text{cnt}/\mu\text{s}$, $|du_2| = 2.182\ \text{cnt}/\mu\text{s}$ (compressed $-49.6\%$ from $4.332\ \text{cnt}/\mu\text{s}$); deadzones $d_{u1} = 9.22\ \mu\text{s}$ ($+:10.51, -:7.93$), $d_{u2} = 4.00\ \mu\text{s}$ ($+:3.04, -:4.96$).
- **Protocol I (Gate 1, `(30, 20)` $\times$ 12 shots)**: All-12 mean $2.88\ \text{cnt}$ ($22.8\ \mu\text{m}$, $t_{\text{bal}} = 84.4\ \text{ms}$, $t_{\text{set}} = 116.1\ \text{ms}$); **Last-5 Raw Mean = $2.18\ \text{cnt}$ ($17.3\ \mu\text{m}$)**, **Sym-Trim-3 Mean = $1.96\ \text{cnt}$ ($15.6\ \mu\text{m}$)**, median $2.24\ \text{cnt}$ ($17.8\ \mu\text{m}$), max $3.61\ \text{cnt}$ ($28.6\ \mu\text{m}$), $t_{\text{bal}} = 86.7\ \text{ms}$, $t_{\text{set}} = 118.6\ \text{ms}$.
- **Protocol II (Gate 2a, 6 directions $\times$ 5 shots, zero ILC)**: **6-Dir Raw Mean = $3.31 \pm 1.77\ \text{cnt}$ ($26.3 \pm 14.0\ \mu\text{m}$)**, **Sym-Trim-3 Mean = $3.18\ \text{cnt}$ ($25.2\ \mu\text{m}$)**, median $3.16\ \text{cnt}$, p95 $6.08\ \text{cnt}$, max $6.40\ \text{cnt}$, **$t_{\text{bal}} = 83.6\ \text{ms}$**, **$t_{\text{set}} = 98.2\ \text{ms}$**.
- **Comparisons & Ablations**:
  - Continuous PID: $101.04\ \text{cnt}$ ($802.0\ \mu\text{m}$), $1244.9\ \text{ms}$ $\to$ IF-OPB gives **$96.72\%$ raw error reduction, $12.67\times$ speedup**.
  - Stage Evolution (`① -> ② -> ③ -> ④`): `41.95 cnt (229.9 ms, (30,20) L5)` $\to$ `5.67 cnt (139.3 ms, 6-Dir raw)` $\to$ `4.17 cnt (125.4 ms, 6-Dir raw)` $\to$ **`3.31 cnt (98.2 ms, 6-Dir raw)`**.
  - Rollbacks (`(30,20)` / `(0,+35)`): `NO_PRELOAD`: raw `5.80 / 6.67 cnt`, sym-3 `5.93 / 6.23 cnt`; `STAGE1_ONLY`: raw `11.38 / 8.14 cnt`, sym-3 `11.21 / 7.31 cnt`.

---

## 4. Architecture Decisions & Falsified Early Ideas (Do Not Re-Introduce)

1. **Dual-Rate PWM Carrier (`F 7000` boost / `F 10000` hold), NOT 200 Hz**: During Stage-1 preload/boost, period drops to $7000\ \mu\text{s}$ ($142.9\ \text{Hz}$, giving $7000 - 1850 = 5150\ \mu\text{s} > T_{\text{low,min}} = 4500\ \mu\text{s}$), then restores $10000\ \mu\text{s}$ ($100\ \text{Hz}$) steady hold. At $200\ \text{Hz}$ ($5.0\ \text{ms}$), low recovery drops to $3.15\ \text{ms} < T_{\text{low,min}}$.
2. **Rigid Dual-Y Constraint ($u_{y1} + u_{y2} = 3000\ \mu\text{s}$)**: Micro-yaw differential compensation was discarded; pure complementarity avoids opposing-gear binding.
3. **Pure Time-Gated Position Cutoff ($p_\parallel \ge r_{\text{cut}} L$ with $t_{\min} = 52\ \text{ms}$ when $|\Delta x^*| < 8$ or $|\Delta y^*| < 8$, else $36\ \text{ms}$)**: Velocity differentiation ($v = \Delta p / \Delta t$) over $6\ \text{ms}$ intervals amplified quantization jitter into early $65\text{--}72\ \text{ms}$ false cutoffs and was permanently removed.
4. **Frozen Cross-Shot ILC for Short Chords ($L \le 70\ \text{cnt}$)**: Prevents Stage-1 cross-axis coupling from fighting Stage-2 trim.
5. **Stage-2 Guardrails**: Cartesian no-reversal clamp ($e_i \cdot (p_{\text{target},i} - p_{\text{start},i}) \le 0 \Rightarrow e_i \gets 0$), $B\to\text{eq}$ retraction $Y$-lock when $|\Delta u_{\text{bst},2} - \Delta u_{\text{eq},2}| > 10\ \mu\text{s}$, dwell duration cap `12.0 ms`, no-harm stop gate ($\|\mathbf{e}_1\|_2 \le 2.8\ \text{cnt}$), and descent acceptance margin $\|\mathbf{e}_1 - J_{\text{short}}\Delta\mathbf{u}_{S2}\|_2 < \|\mathbf{e}_1\|_2 - 0.30$.
