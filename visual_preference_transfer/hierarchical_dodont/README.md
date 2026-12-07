# Hierarchical Preference Priors for Cross-Embodiment Skill Discovery

Implements **Reusable Hierarchical Preference Priors for Cross-Embodiment Skill Discovery** (modules **M1–M6** and experimental **Gates 1–4**) directly on top of the existing DoDont ([`../dodont-quadruped/`](../dodont-quadruped/)) and METRA ([`../METRA/`](../METRA/), [`../metra-baseline/`](../metra-baseline/)) replications without modifying either baseline.

## Architecture Overview

| Module | File(s) | Responsibility |
|---|---|---|
| **M1** | [`dataset.py`](dataset.py) | Episode-first split before retargeting, cached NPZ validation (50 Hz → 25 Hz), strictly window-local causal kinematic phase labeler (`kinematic_phase_v1`), strict same-phase BT preference pairing (human JSONL + tagged kinematic proxy). |
| **M2** | [`preferences.py`](preferences.py) | Frozen-$h$ causal temporal backbone + per-phase Bradley–Terry experts $f_k(h)$, optional global & binary Do/Don't heads, empirical source-validation quantile calibration $p_k \in [0, 1]$, and automatic deactivation of unsupported phases. |
| **M3** | [`manifold.py`](manifold.py), [`diagnostics.py`](diagnostics.py) | Causal dilated 1D TCN shared skill manifold $E(C(\text{window})) \to h$ (12d FLD periodic + 12d non-periodic/progress), trained with $L_E = L_{\text{rec}} + \alpha L_{\text{align}} + \beta L_{\text{temporal}} + \gamma L_{\text{structure}}$ ($L_{\text{align}}$ strictly on paired source embodiments), plus Gate 2 diagnostics. |
| **M4** | [`embodiments.py`](embodiments.py), [`canonical.py`](canonical.py) | Parametric 4-leg 16-DOF DMC Quadruped family with `source_fit` / `source_val` / `target` allowlists, morphology validator (`IncompatibleEmbodimentError`), deterministic 83-dim heading- and limb-scale-normalized FK (`quadruped_fk_v1`) + mask. |
| **M5** | [`router.py`](router.py), [`knowledge_package.py`](knowledge_package.py) | Frozen temperature-scaled stage classifier, stateful FSM (minimum dwell, hysteresis, `Unknown`), calibrated hard/soft OOD support confidence $c_t \in [0, 1]$, and single-file immutable `knowledge_package.pt` with pre-deserialization SHA-256 verification. |
| **M6** | [`online/wrappers.py`](online/wrappers.py), [`online/replay_buffer.py`](online/replay_buffer.py), [`online/guided_metra.py`](online/guided_metra.py), [`online/train.py`](online/train.py), [`dodont_bridge.py`](dodont_bridge.py) | `CanonicalInfoWrapper` (state & pixel compatible), generation-checked non-episode-crossing `SequencePathBufferEx`, and `GuidedMETRA(METRA)` supporting `metra`, `dodont`, and `hierarchical_dodont` (unchanged $\phi_\theta$/dual constraint; detached $w_t r_M$ on SAC only; fragment-safe ordered FSM routing). |
| **Gates 1–4** | [`eval_gates.py`](eval_gates.py), [`offline_train.py`](offline_train.py), [`run_smoke.py`](run_smoke.py) | Locked 8-basis-skill ($\pm e_i$) × 3-seed evaluation protocol and strict `PASSED | FAILED | NOT_EVALUATED` gate evaluator. |

## Usage (METRA Python 3.8.20 Environment)

Run all commands from `Project Idea-code/`:

### 1. Run Unit & Integration Tests
```powershell
$env:MUJOCO_GL = 'glfw'
$env:MPLBACKEND = 'Agg'
$env:WANDB_MODE = 'disabled'
.\metra-baseline\.work\venv\Scripts\python.exe -B -m unittest discover -s .\hierarchical_dodont\tests -v
```

### 2. Train & Freeze the Offline Knowledge Package Once (M1–M5 + Gate 2)
```powershell
.\metra-baseline\.work\venv\Scripts\python.exe -B .\hierarchical_dodont\offline_train.py `
  --output .\hierarchical_dodont\artifacts\knowledge_package.pt
```
Optional human preference annotations JSONL can be passed via `--human_preferences_jsonl <path>`.
Record the printed `package_sha256` digest to pin across all held-out target runs.

### 3. Run Online Guided Skill Discovery on an Unseen Target Embodiment (M6)
```powershell
.\metra-baseline\.work\venv\Scripts\python.exe -B .\hierarchical_dodont\online\train.py `
  --embodiment quad_target_long_light `
  --guidance_mode hierarchical_dodont `
  --knowledge_package .\hierarchical_dodont\artifacts\knowledge_package.pt `
  --expected_package_sha256 <PINNED_SHA256> `
  --n_epochs 500 --max_path_length 200 --traj_batch_size 8 --trans_minibatch_size 256 --trans_optimization_epochs 50
```
Use `--guidance_mode metra` or `--guidance_mode dodont` (with `--dodont_checkpoint .\dodont-quadruped\checkpoints\dodont_scorer.pt`) for matched baselines.

### 4. End-to-End CPU Smoke Verification
```powershell
.\metra-baseline\.work\venv\Scripts\python.exe -B .\hierarchical_dodont\run_smoke.py
```
Smoke runs verify full pipeline execution and explicitly emit `NOT_EVALUATED` for scientific gates when budget, seed count, or human-label requirements are not met.
