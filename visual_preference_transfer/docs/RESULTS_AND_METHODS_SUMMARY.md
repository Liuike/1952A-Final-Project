# Zero-Shot Visual Preference Transfer for Unsupervised Skill Discovery (METRA)

**Methods, Current 2M-Step Findings, and Scientific Limitations**

---

## 1. Objective

We investigate whether a **frozen visual preference reward** trained strictly on **8 short video clips of a single source robot** (`quad_nominal`: 4 expert upright-walking "Do" clips and 4 random "Don't" clips, 25 fps, 150 frames/clip) can guide unsupervised skill discovery (**METRA**) on unseen robot morphologies and cross-embodiment topologies—using **zero target-robot preference labels, zero target demonstrations, and zero per-robot reward-weight tuning**.

---

## 2. Method Summary

### 2.1 State-Normalized METRA Backbone (`MetraStateNorm-2M` Parity)
- **Base algorithm:** State-based continuous-skill METRA (`encoder=0`, `dim_option=4`, `discrete=0`, `unit_length=1`) trained for **2,000,000 measured transitions** (`n_epochs=1250`, `traj_batch_size=8`, `max_path_length=200`, `trans_optimization_epochs=100`, `trans_minibatch_size=256`, `model_master_dim=1024`, `action_repeat=2`).
- **Fixed unlabeled state normalization:** Each embodiment uses a frozen per-dimension `(mean, std)` preset estimated from `10,000 × 50` unlabeled random rollouts (SHA-256 pinned, identical across baseline and guided runs). This prevents large state-scale disparities (up to ~150× on unnormalized `cheetah` observations) from stalling baseline METRA.
- **Detached SAC-only coupling:** METRA's representation encoder $\phi_\theta$ and Wasserstein dual constraint (`dual_lam`) remain completely unmodified on raw $r_{\text{METRA}}$. Preference scores $s_t$ are added as a detached scalar bonus to SAC only:
  $$r_{\text{SAC}} = r_{\text{METRA}} + \lambda_{\text{eff}}\,s_t.$$

### 2.2 Frozen DINOv2 `v2` Visual Preference Scorer (`bundle_3e39beec75c3`)
Trained strictly on the 8 `quad_nominal` clips using a frozen `dinov2_vits14` ViT-S/14 backbone (`224×224`, fp16 GPU-batched, zero RGB stored in replay):
1. **Color-jittered static posture prototype ($s_{\text{st}}$):** Zero-parameter CLS-token cosine similarity difference $\cos(z_t, \mu_{\text{do}}) - \cos(z_t, \mu_{\text{dont}})$, where prototypes $\mu_{\text{do}}, \mu_{\text{dont}}$ are averaged across **6 deterministic source color-jitter views** (reducing sensitivity to target torso color shifts such as `quad_target_long_light`'s red/pink torso).
2. **Semantic motion probe ($s_{\text{mo}}$):** L2-regularized logistic regression ($C=0.005$, 4-fold source CV `ROC-AUC = 0.9998`, `bal-acc = 0.9723`) on `1156`-d patch-token temporal deltas across matched 40 ms lags (`frame_lag=1` on quadrupeds, `frame_lag=2` on cheetah).
3. **4-fold OOF standardization & `neg_only` posture gating:**
   $$u_{\text{st}} = \tanh\!\left(\frac{s_{\text{st}} - \mu_{\text{st}}}{1.5\,\sigma_{\text{st}}}\right), \qquad u_{\text{mo}} = \tanh\!\left(\frac{s_{\text{mo}} - \mu_{\text{mo}}}{1.5\,\sigma_{\text{mo}}}\right),$$
   $$u_{\text{mo}}^{\text{gated}} = \begin{cases} u_{\text{mo}} & u_{\text{mo}} \le 0 \\ \text{clip}(1 + u_{\text{st}}, 0, 1)\,u_{\text{mo}} & u_{\text{mo}} > 0 \end{cases}, \qquad s_t = \tfrac{1}{2}\big(u_{\text{st}} + u_{\text{mo}}^{\text{gated}}\big) \in (-1, 1).$$
   Unlike the earlier `v1` gate $\tfrac{1}{2}(1 + u_{\text{st}})$ (which halved positive motion rewards whenever $u_{\text{st}} \approx 0$ on side-view `cheetah`), `neg_only` preserves full motion reward at neutral posture while still suppressing fast upside-down tumbling ($u_{\text{st}} < 0$).

### 2.3 Dimensionless EMA Standard-Deviation Scaling (`--behavior_ratio 0.25`)
Instead of manually tuning a raw scalar $\lambda$ for each embodiment, normalization scheme, or scorer, we fix a single dimensionless preference-to-METRA signal ratio $\rho = 0.25$ and compute $\lambda_{\text{eff}}$ online (detached, using zero target labels) via bias-corrected slow EMA (`momentum = 0.005`) of full-SAC-batch standard deviations:
$$\lambda_{\text{eff}} = \min\!\left(\rho \cdot \frac{\widehat{\text{EMA}}\big(\text{std}(r_{\text{METRA}})\big)}{\max\big(\widehat{\text{EMA}}(\text{std}(s_t)),\,10^{-4}\big)},\; 10.0\right).$$

---

## 3. Main 2M-Step Findings

All results evaluate final checkpoints under `behavior_transfer_eval_v2` (96 deterministic rollouts per run: 32 unit-norm skills × 3 fixed reset seeds, 200 decisions = 400 substeps). Reported spreads are `mean ± std` (`ddof=0`) across `n = 3` independent training seeds (`0, 1, 2`).

![Vanilla METRA vs DINOv2 v2 Metrics](figures/metra_vs_dino_v2_ratio025_metrics.png)

| Embodiment | Method | Primary Locomotion | Upright Final-Half | Net Disp (m) | Endpoint Spread (m) | Native DMC Reward | Auto $\lambda_{\text{eff}}$ (mean / final) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`quad_nominal`** *(source)* | Vanilla METRA (2M Norm) | `0.285 ± 0.075` | `24.0% ± 12.2%` | `6.02 ± 1.93` | `8.37 ± 2.56` | `0.202` | — |
| | **DINOv2 v2 ($\rho=0.25$)** | **`0.681 ± 0.031`** *(+139%)* | **`87.0% ± 4.5%`** *(+63.0 pp)* | **`13.08 ± 1.56`** *(2.17×)* | **`16.61 ± 2.17`** *(1.98×)* | **`0.472`** *(2.34×)* | `0.359 / 0.462` |
| **`quad_target_long_light`** *(unseen 3D morphology)* | Vanilla METRA (2M Norm) | `0.315 ± 0.052` | `13.1% ± 7.1%` | `7.66 ± 0.96` | `9.85 ± 0.99` | `0.226` | — |
| | **DINOv2 v2 ($\rho=0.25$)** | **`0.762 ± 0.033`** *(+142%)* | **`90.2% ± 5.3%`** *(+77.1 pp)* | **`18.20 ± 1.86`** *(2.38×)* | **`21.59 ± 2.90`** *(2.19×)* | **`0.511`** *(2.26×)* | `0.352 / 0.416` |
| **`cheetah`** *(unseen 2D cross-embodiment)* | Vanilla METRA (2M Norm) | `0.332 ± 0.008` | `72.7% ± 8.1%` | `13.30 ± 0.34` | `15.58 ± 0.26` | `0.162` | — |
| | **DINOv2 v2 ($\rho=0.25$)** | **`0.374 ± 0.021`** *(+12.6%)* | `74.5% ± 11.7%` *(+1.7 pp)* | **`15.01 ± 0.85`** *(+12.9%)* | `13.80 ± 4.07` *(-11.4%)* | `0.170` | `0.542 / 0.648` |

### Per-Seed Outcomes (`DinoV2Ratio025-Norm2M` vs. `MetraStateNorm-2M`)
- **`quad_nominal`:** `prim` `[0.637, 0.701, 0.706]` vs. `[0.347, 0.328, 0.180]`; `up_fh` `[81.2%, 87.6%, 92.2%]` vs. `[37.4%, 26.6%, 7.9%]`.
- **`quad_target_long_light`:** `prim` `[0.719, 0.767, 0.800]` vs. `[0.312, 0.253, 0.381]`; `up_fh` `[84.2%, 89.1%, 97.2%]` vs. `[17.3%, 3.1%, 19.0%]`.
- **`cheetah`:** `prim` `[0.350, 0.371, 0.400]` vs. `[0.341, 0.321, 0.334]`; `up_fh` `[59.3%, 76.4%, 87.7%]` vs. `[82.6%, 73.0%, 62.7%]`; `spread` `[18.06m, 15.03m, 8.32m]` vs. `[15.76m, 15.22m, 15.78m]`.

### Key Empirical Takeaways
1. **Large, seed-consistent morphology-transfer gains on both quadrupeds:** Adding the complete DINOv2 `v2` + $\rho=0.25$ package lifted primary locomotion by **`+139%` (`quad_nominal`)** and **`+142%` (`quad_target_long_light`)**, with every treatment seed far exceeding the best Vanilla METRA seed. Final-half uprightness rose from `13.1% → 90.2%` on the unseen long-light quadruped, and endpoint dispersion roughly doubled (`9.85 m → 21.59 m`), consistent with sustained upright locomotion allowing skill-conditioned policies to travel much farther before falling.
2. **Modest cross-embodiment locomotion gain on `cheetah` with posture/spread trade-offs:** Unlike the earlier 1M unnormalized baseline (where state METRA stalled at `0.069 m` spread), 2M state-normalized Vanilla METRA is a strong baseline (`13.30 m` disp, `15.58 m` spread). Even against this strong baseline, all 3 DINOv2 `v2` seeds outperformed all 3 baseline seeds on primary locomotion (`+12.6%`) and net displacement (`+12.9%`), though uprightness was mixed (`+1.7 pp` mean, with seed 0 lower at `59.3%`) and endpoint spread had higher variance (`13.80 ± 4.07 m`, driven by seed 2 collapsing to `8.32 m`).
3. **Self-calibrating dimensionless scaling works cleanly across robots:**

![EMA Scaling Training Dynamics](figures/dino_v2_ratio025_training_dynamics.png)

   Across all 2M transitions, `std(bonus) / std(r_METRA)` stayed pinned near `0.25` on all three robots, while $\lambda_{\text{eff}}$ automatically scaled from `~0.35–0.46` on quadrupeds up to `~0.54–0.65` on `cheetah` with minimal inter-seed variance. `Mean s_t` curves for `quad_nominal` and red-torso `quad_target_long_light` overlapped closely (`-0.25 → +0.14`), consistent with reduced color-shift sensitivity.
4. **Visual rollout confirmation (seed 0):**

![Median Skill Rollout Filmstrip](figures/metra_vs_dino_v2_ratio025_filmstrip.png)

   On both quadrupeds, Vanilla METRA's median skill (`#16/32`) flips upside-down (`up = -0.99 / -0.95`), whereas DINOv2 `v2` ($\rho=0.25$) walks smoothly upright (`up = 0.97–1.00`) across the arena (see `skill_videos/compare_norm2m_vs_dino_v2_ratio025_*.mp4`). On `cheetah` seed 0, visual inspection also exposes the cross-embodiment posture limit: late in the rollout (`t = 3.6 s`), the cheetah pitches (`up = -0.35`) while DINOv2 `v2` still outputs `s = +0.21` because side-view cheetah sits near-neutral on the quadruped-trained `u_st` axis.

---

## 4. Limitations & Open Ablations

1. **Multi-variable change vs. historical 1M runs (attribution boundary):** Between the earlier 1M study (`VISUAL_TRANSFER_RESULTS.md`, where `quad_target_long_light` DINOv2 `v1` at fixed $\lambda=0.0746$ scored `0.312` vs. METRA `0.377`) and the current 2M runs, four factors changed together: training horizon (`1M → 2M`), state obs normalization, scorer (`v1 → v2`), and fixed $\lambda \rightarrow$ EMA $\rho=0.25$. Therefore, the current matched 2M comparison supports the effect of the **complete DINOv2 `v2` + $\rho=0.25$ reward package**, not isolated causality of each component or 2M superiority over `FrameDiff` until matched 2M controls are run.
2. **Endpoint dispersion vs. true behavioral diversity:** On both quadrupeds, net displacement grew slightly more (`2.17×` / `2.38×`) than median endpoint spread (`1.98×` / `2.19×`). This establishes larger endpoint dispersion in meters (plausibly via longer upright travel), not yet distance-normalized directional coverage or gait diversity beyond travel distance.
3. **Scope of the zero-shot claim:** While no target preference labels or demonstrations are used, target policies still train for 2M steps with embodiment-specific unlabeled state normalizers and matched 40 ms frame lags (`lag=1` quad, `lag=2` cheetah). In addition, the `v2` `neg_only` gate was motivated by `v1` diagnostics on `cheetah` (see `figures/old_vs_new_metra_dino_comparison.png`), so `cheetah` is not a blind prospective test of the gate revision.
4. **Cross-embodiment posture blindness & untested biped:** Side-view `cheetah` receives weak negative posture gating when flipping, leading to mixed seed-level uprightness (`59%–88%`) and a spread drop on seed 2 (`8.32 m`). Unstable bipedal locomotion (`walker`) remains untested under the 2M state-normalized $\rho=0.25$ protocol.
5. **Descriptive sample size (`n = 3` seeds):** Three independent training seeds per arm cleanly establish the large quadruped effect size (non-overlapping ranges across all seeds) but provide limited statistical power for smaller effects or variance-sensitive trade-offs like `cheetah` spread and uprightness.

### Highest-ROI Next Experiments
1. **Zero-GPU offline audits (existing checkpoints):** Distance-normalized 2D skill-cloud directional coverage on quadrupeds, controlled torso-recolor scoring (`v1` vs. `v2` on identical frames), and upright-vs-flipped score audit on `cheetah`.
2. **Matched 2M `FrameDiff` ($\rho=0.25$) control on `quad_target_long_light` (3 seeds):** Directly isolates whether DINOv2's posture semantics—rather than generic motion shaping at $\rho=0.25$—prevent upside-down tumbling under the 2M normalized protocol.
3. **Blind cross-embodiment test (`walker` 2M norm + locked `v2` & $\rho=0.25$)** and/or **`v1` vs. `v2` ablation at $\rho=0.25$**.

---

## 5. Included Files in This Bundle

- `RESULTS_AND_METHODS_SUMMARY.md` — this report
- `figures/metra_vs_dino_v2_ratio025_metrics.png` — 3-seed bar + dot metrics comparison (Vanilla METRA vs. DINOv2 `v2` $\rho=0.25$)
- `figures/dino_v2_ratio025_training_dynamics.png` — 2M-step $\lambda_{\text{eff}}$, realized std ratio, and online DINOv2 `v2` score trajectories
- `figures/metra_vs_dino_v2_ratio025_filmstrip.png` — median-skill (`#16/32`, seed 0) visual rollout filmstrip across all 3 robots
- `figures/old_vs_new_metra_dino_comparison.png` — 1M unnormalized vs. 2M normalized METRA baseline & frozen DINOv2 `v1` diagnostic
- `skill_videos/compare_norm2m_vs_dino_v2_ratio025_{quad_nominal,quad_target_long_light,cheetah}.mp4` — side-by-side Best / Median / Lower-Q skill videos (Vanilla METRA vs. DINOv2 `v2` $\rho=0.25$) with live DINOv2 `v2` HUD
- `skill_videos/{quad_nominal,quad_target_long_light,cheetah}_old_vs_new_metra_dino.mp4` — 1M unnormalized vs. 2M normalized baseline comparison videos
- `dino_v2_ratio025_norm2m_summary.json` & `metra_state_norm_summary_MetraStateNorm-2M.json` — machine-readable per-seed evaluation summaries
