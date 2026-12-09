# V-JEPA 2 (`center_gauss`, Full-Only) — Preliminary Online 2M Normalized METRA Results

- **Status:** Preliminary (`5/6` `center_gauss` runs complete from Oscar Slurm array `10335957`; `cheetah` seed 2 `10335957_8` still running; `uniform` tasks cancelled).
- **Machine-readable summary:** `vjepa_v2_ratio025_norm2m_preliminary_summary.json`
- **Protocol parity:** Exact match to `DinoV2Ratio025-Norm2M` and `MetraStateNorm-2M` (`2,000,000` transitions, `n_epochs=1250`, `traj_batch_size=8`, `max_path_length=200`, `trans_optimization_epochs=100`, pinned per-target preset observation normalizers, detached EMA std-ratio `rho=0.25`, `momentum=0.005`, `eps=1e-4`, `max_lambda=10.0`, `behavior_lambda=0.0`, 96-rollout deterministic evaluation).
- **V-JEPA 2 scorer & causal cadence:**
  - Backbone: `facebook/vjepa2-vitl-fpc64-256` (revision `b3c1679b7c34d3255ef3547f27c7b226aefab26f`, `model.safetensors` SHA-256 `25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b`)
  - Frozen head (`vjepa_v2_head.pt`): SHA-256 `b26e93ab8c42dfc67df6d73c423619fb23be7aef64ca66091181b7c3f1701a3e` (trained strictly on the 8 `quad_nominal` Do/Don't clips)
  - Causal cadence: `anchor_stride=5` on 25 Hz `quad_target_long_light` (`330,000` anchor clips/run, `19.0%` warmup = first 38 steps unguided) and `anchor_stride=10` on 50 Hz `cheetah` (`130,000` anchor clips/run, `37.5%` warmup = first 75 steps unguided), matched at 0.20 s (5 Hz) with strict causal zero-order hold.

---

## 1. Main Quantitative Comparison (2M State-Normalized METRA, `rho = 0.25`)

### Unseen Quadruped (`quad_target_long_light`, 3/3 seeds complete)

| Method | Seeds | `primary_locomotion` | `upright_final_half` | `upright_mean` | `native_dmc` | `endpoint_spread` | `net_disp (m)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Vanilla METRA (2M)** | 3 (`0,1,2`) | `0.3152 ± 0.0522` | `13.1%` | `-0.1048` | `0.2256` | `9.85` | `7.66` |
| **FrameDiff (ρ=0.25)** | 3 (`0,1,2`) | `0.4994 ± 0.0331` | `57.9%` | `+0.5046` | `0.3762` | `9.12` | `7.15` |
| **DINOv2 v2 (ρ=0.25)** | 3 (`0,1,2`) | **`0.7616 ± 0.0332`** | **`90.2%`** | **`+0.8947`** | **`0.5113`** | **`21.59`** | **`18.20`** |
| **V-JEPA 2 `center_gauss` (ρ=0.25)** | 3 (`0,1,2`) | **`0.3162 ± 0.0048`** | **`11.0%`** | **`-0.0992`** | **`0.2081`** | **`10.09`** | **`8.00`** |

Per-seed V-JEPA 2 `center_gauss` (`quad_target_long_light`):
- **Seed 0:** `primary=0.3224`, `upright_h2=7.7%`, `upright_mean=-0.0981`, `dmc=0.2098`, `spread=10.92`, `disp=8.85 m` (`02:45:00`)
- **Seed 1:** `primary=0.3106`, `upright_h2=12.8%`, `upright_mean=-0.0909`, `dmc=0.2122`, `spread=7.75`, `disp=5.89 m` (`02:25:22`)
- **Seed 2:** `primary=0.3156`, `upright_h2=12.6%`, `upright_mean=-0.1085`, `dmc=0.2023`, `spread=11.59`, `disp=9.26 m` (`02:20:06`)

### Cross-Embodiment Cheetah (`cheetah`, 2/3 seeds complete; seed 2 still running)

| Method | Seeds | `primary_locomotion` | `upright_final_half` | `upright_mean` | `native_dmc` | `endpoint_spread` | `net_disp (m)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Vanilla METRA (2M)** | 3 (`0,1,2`) | `0.3321 ± 0.0081` | `72.8%` | `+0.7415` | `0.1624` | `15.58` | `13.30` |
| **DINOv2 v2 (ρ=0.25)** | 3 (`0,1,2`) | **`0.3738 ± 0.0207`** | **`74.5%`** | **`+0.7767`** | **`0.1699`** | `13.80` | **`15.01`** |
| **V-JEPA 2 `center_gauss` (ρ=0.25)** | 2 (`0,1`) | **`0.3119 ± 0.0242`** | **`54.1%`** | **`+0.5339`** | **`0.1394`** | `15.77` | `12.31` |

Per-seed V-JEPA 2 `center_gauss` (`cheetah`):
- **Seed 0:** `primary=0.3361`, `upright_h2=56.0%`, `upright_mean=+0.6563`, `dmc=0.1458`, `spread=16.75`, `disp=13.37 m` (`01:19:39`)
- **Seed 1:** `primary=0.2877`, `upright_h2=52.2%`, `upright_mean=+0.4114`, `dmc=0.1329`, `spread=14.80`, `disp=11.26 m` (`01:16:58`)

---

## 2. Diagnostic Findings: Why Offline `1.000` AUC Did Not Transfer Online

All 5 runs passed manifest, digest, transition-count (`2,000,000`), anchor-clip-count, and detached EMA ratio-controller invariants (`BehaviorBonusToRawStdRatio ≈ 0.246–0.265`, `EffectiveBehaviorLambda ≈ 0.45–0.61`), and SAC cleanly optimized the V-JEPA 2 score over training (`BehaviorScoreMean`: `-0.11 → +0.30..+0.39` on quad; `-0.22 → +0.24` on cheetah). Three concrete factors explain the gap versus DINOv2 v2:

1. **Online Reward Hacking / Out-of-Distribution Positive Bias on Quadruped:**
   - DINOv2 v2 heavily penalized early tumbling (`DinoStaticMean = -0.619` at epoch 9, staying negative until upright locomotion emerged around epoch ~900, finishing at `BehScoreMean = +0.119`).
   - V-JEPA 2 `center_gauss` assigned strongly positive static (`+0.33` to `+0.59`) and motion (`+0.26` to `+0.51`) scores to inverted/rolling RL trajectories (`upright_mean = -0.10`, `89%` inverted in the second half), achieving `3×` higher training `BehScoreMean` than DINOv2 without ever standing up.
2. **Causal 1.5 s Warmup Blind Spot & Coarse Credit Assignment:**
   - DINOv2 v2 leaves only `0.5%` of quad steps (step 0) unguided, providing dense posture feedback from step 1 during the critical opening second when quadruped tipping occurs.
   - V-JEPA 2's 16-frame 1.5 s causal window leaves **`19.0%` of quad episodes (steps 0–37 = 1.52 s)** and **`37.5%` of cheetah episodes (steps 0–74 = 1.50 s)** with zero behavior reward, then smears feedback over a 1.5 s receptive field + 0.20 s zero-order hold.
3. **Cross-Embodiment Inversion on Cheetah (Consistent with Offline Benchmark):**
   - In `offline_5scorer_vjepa_benchmark.json`, `vjepa_v2_static` had `0.317` ROC-AUC on speed-matched cheetah upright vs. flipped (`vjepa_v2_full = 0.442`, scoring flipped cheetah higher than upright).
   - Online training confirmed this directly: `VJEPAStaticMean` rose to `+0.630` while cheetah upright fraction dropped from `72.8%` (vanilla METRA) / `74.5%` (DINOv2 v2) down to `54.1%` (mean across seeds 0–1).
