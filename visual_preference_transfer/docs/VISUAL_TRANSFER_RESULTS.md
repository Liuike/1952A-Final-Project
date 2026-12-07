# Visual Preference Reward Transfer for Unsupervised Skill Discovery (METRA)

## 1. Objective & Experimental Setup

We investigate whether a purely visual preference reward trained on **only 8 video clips of a single source robot** (`quad_nominal`: 4 expert walking "Do" clips and 4 random "Don't" clips, 4–10 s at 25 fps, 150 frames/clip) can zero-shot guide unsupervised skill discovery (METRA) on unseen robot morphologies and topologies—without any target-robot training data or reward tuning.

We compare three methods under an identical locked 1,000,000-step SAC+METRA protocol (`n_epochs=625`, `traj_batch_size=8`, `max_path_length=200`, `dim_option=4`, `action_repeat=2`, state observations `--encoder 0`, 3 paired seeds `0, 1, 2` per target, 96 deterministic evaluation rollouts per final checkpoint across 32 unit-norm skills × 3 fixed reset seeds under `behavior_transfer_eval_v2`):

1. **Vanilla METRA (`metra`):** Pure unsupervised skill discovery baseline.
2. **FrameDiff CNN (`framediff_additive`):** Lightweight 4-layer stride-2 CNN trained from scratch on 3-channel grayscale frame differences (`84×84`, 40 ms inter-frame lag: `lag=1` on quadruped, `lag=2` on cheetah) to strip static appearance cues.
3. **Pretrained DINOv2 (`dino_additive`):** Frozen `dinov2_vits14` (`224×224`, GPU-batched at 4,024 fps in `fp16` on L40S, 0 RGB stored in the replay buffer) combining a zero-parameter CLS cosine prototype (static posture) with an L2-regularized patch-token delta probe (semantic motion, $C = 0.005$ selected strictly in 4-fold `quad_nominal` CV) via bounded posture-gated fusion:
   $$u_{\text{st}} = \tanh\!\left(\frac{s_{\text{st}} - \mu_{\text{st}}}{1.5\,\sigma_{\text{st}}}\right), \qquad u_{\text{mo}} = \tanh\!\left(\frac{s_{\text{mo}} - \mu_{\text{mo}}}{1.5\,\sigma_{\text{mo}}}\right),$$
   $$u_{\text{mo}}^{\text{gated}} = \begin{cases} u_{\text{mo}} & u_{\text{mo}} \le 0 \\ \frac{1 + u_{\text{st}}}{2}\,u_{\text{mo}} & u_{\text{mo}} > 0 \end{cases}, \qquad s_t = \tfrac{1}{2}\big(u_{\text{st}} + u_{\text{mo}}^{\text{gated}}\big) \in (-1, 1).$$

All guided methods use identical detached, sign-safe additive SAC coupling,
$$r_{\text{SAC}} = r_{\text{METRA}} + \lambda\,s_t,$$
with fixed $\lambda = 0.07457626$ calibrated strictly on `quad_nominal` vanilla METRA (verified nominal-only provenance), leaving METRA's representation $\phi_\theta$ and Wasserstein dual constraint untouched.

Evaluation spans three unseen embodiments:
- **`quad_target_long_light`** — within-family OOD 3D quadruped (longer, lighter limbs and altered dynamics/color).
- **`cheetah`** — unseen 2D planar runner (`cheetah_run_forward_color`).
- **`walker`** — unseen 2D biped (`dm_control` `walker/run`, evaluated with a predeclared hard fall gate `torso_height < 0.8` or `upright < 0.5` $\rightarrow 0.0$).

---

## 2. Offline Visual Representation Findings

Zero-shot offline probes (all models trained strictly on the 8 `quad_nominal` clips) exposed why representation choice governs both cross-embodiment transfer and reward hacking:

| Visual Model (8 `quad_nominal` clips) | `quad_nom` 4-fold CV (AUC / Bal) | `quad_long_light` Do/Don't (AUC / Bal) | Unseen `cheetah` Do/Don't (AUC / Bal) | Real Rollout: Walk vs. Fast Tumble (AUC / Bal) | Real Rollout: Walk vs. Upright Still (AUC / Bal) |
|---|---:|---:|---:|---:|---:|
| Raw RGB DoDont (`dodont_scorer.pt`) | `0.456` (on METRA) | — | `0.139` | — | — |
| FrameDiff CNN (`84×84`) | `0.997 / 0.943` | `0.996 / 0.943` | `0.975 / 0.909` | `0.500 / 0.449` | `0.930 / 0.825` |
| DINOv2 `224` `static_cls` (LogReg) | `0.997 / 0.906` | `1.000 / 1.000` | `0.947 / 0.500` | `0.594 / 0.570` | `0.677 / 0.660` |
| DINOv2 `224` `patch_delta` (LogReg) | `0.997 / 0.978` | `0.999 / 0.960` | **`1.000 / 0.993`** | `0.312 / 0.403` | **`0.920 / 0.809`** |
| DINOv2 `224` `static_cosine_proto` *(0 params)* | `0.896 / 0.748` | `0.999 / 0.883` | `0.964` *(rank)* | **`0.997 / 0.841`** | `0.630 / 0.563` |
| **DINOv2 `224` Posture-Gated Fusion** | **`0.9998 / 0.9723`** | — | — | *(gated)* | *(gated)* |

- **Static RGB DoDont** overfit to renderer and appearance cues (`0.139` AUC on `cheetah`).
- **FrameDiff CNN** generalized cleanly on clean Do/Don't locomotion splits (`0.975` AUC on `cheetah`), but scored **`0.500` AUC (chance)** separating upright walking from fast upside-down tumbling on real `quad_target_long_light` rollouts.
- **Pretrained DINOv2 (`224×224`)** cleanly factorized both signals from a single forward pass: the zero-parameter CLS cosine prototype caught upside-down tumbling at **`0.997` AUC** (`0.841` bal-acc) without overfitting, while patch-token temporal deltas achieved **`1.000` AUC** (`0.993` bal-acc) on `cheetah` and **`0.920` AUC** on walk vs. stationary standing.

---

## 3. Online 1M-Step Transfer Results (3-Seed Means)

| Target Embodiment | Method | `primary_locomotion` | `endpoint_spread` | `net_displacement` | `upright_final_half` | `upright_mean` | `native_dmc` | Seeds > METRA (`primary`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`quad_target_long_light`** *(within-family 3D)* | Vanilla METRA | `0.3774` | `1.180 m` | `0.864 m` | `0.524` | `+0.429` | `0.3558` | — |
| | FrameDiff CNN | `0.2520` | **`2.747 m`** (`2.33×`) | **`2.103 m`** (`2.43×`) | `0.141` | `-0.138` | `0.2175` | `0 / 3` |
| | **DINOv2 posture-gated** | `0.3117` | `2.032 m` (`1.72×`) | `1.518 m` (`1.76×`) | `0.399` | `+0.129` | `0.2815` | `0 / 3` |
| **`cheetah`** *(unseen 2D runner)* | Vanilla METRA | `0.0111` | `0.069 m` | `0.114 m` | `1.000` | `+0.991` | `0.0054` | — |
| | **FrameDiff CNN** | **`0.0376`** (**`3.4×`**) | **`0.700 m`** (**`10.1×`**) | **`1.146 m`** (**`10.1×`**) | `1.000` | `+0.991` | **`0.0318`** | **`3 / 3`** |
| | **DINOv2 posture-gated** | **`0.0211`** (**`1.9×`**) | **`0.311 m`** (**`4.5×`**) | **`0.355 m`** (**`3.1×`**) | `1.000` | `+0.990` | `0.0108` | **`3 / 3`** |
| **`walker`** *(unseen 2D biped, fall-gated)* | Vanilla METRA | `0.0007` | `0.426 m` | `0.388 m` | `0.174` | `+0.083` | `0.0347` | — |
| | **DINOv2 posture-gated** | **`0.0010`** (**`1.46×`**) | **`0.926 m`** (**`2.18×`**) | **`0.859 m`** (**`2.21×`**) | `0.120` | `+0.043` | `0.0325` | **`3 / 3`** |

### Per-Seed Breakdown (`primary_locomotion` / `endpoint_spread` / `upright_final_half`)

- **`quad_target_long_light`:**
  - Vanilla METRA: s0 `0.3672 / 1.069 m / 0.490`, s1 `0.4311 / 1.181 m / 0.727`, s2 `0.3339 / 1.290 m / 0.356`
  - FrameDiff CNN: s0 `0.2653 / 3.327 m / 0.177`, s1 `0.2209 / 2.172 m / 0.082`, s2 `0.2698 / 2.740 m / 0.162`
  - DINOv2 posture-gated: s0 `0.3029 / 1.919 m / 0.388`, s1 `0.3139 / 2.673 m / 0.391`, s2 `0.3183 / 1.503 m / 0.418`
- **`cheetah`:**
  - Vanilla METRA: s0 `0.0138 / 0.076 m / 1.000`, s1 `0.0110 / 0.090 m / 1.000`, s2 `0.0085 / 0.041 m / 1.000`
  - FrameDiff CNN: s0 `0.0320 / 0.674 m / 1.000`, s1 `0.0368 / 0.790 m / 0.999`, s2 `0.0440 / 0.636 m / 1.000`
  - DINOv2 posture-gated: s0 `0.0237 / 0.488 m / 1.000`, s1 `0.0201 / 0.263 m / 1.000`, s2 `0.0196 / 0.182 m / 1.000`
- **`walker`:**
  - Vanilla METRA: s0 `0.0006 / 0.464 m / 0.052`, s1 `0.0009 / 0.407 m / 0.188`, s2 `0.0006 / 0.405 m / 0.281`
  - DINOv2 posture-gated: s0 `0.0009 / 1.165 m / 0.117`, s1 `0.0012 / 0.922 m / 0.114`, s2 `0.0008 / 0.692 m / 0.129`

---

## 4. Key Takeaways & Limitations

1. **Visual motion priors break cross-topology exploration bottlenecks where unguided state METRA stalls.** On `cheetah`, vanilla METRA barely moves (`0.069 m` spread), whereas both visual methods reliably bootstrapped upright running across **3/3 seeds**, yielding **3.4× locomotion / 10.1× spread** (FrameDiff) and **1.9× locomotion / 4.5× spread** (DINOv2). *(The earlier privileged MuJoCo torso baseline `behavior_additive` was retired and removed as irrelevant to visual transfer.)*
2. **Pure temporal differencing transfers motion, not posture—and gets reward-hacked in 3D.** On `quad_target_long_light`, FrameDiff more than doubled displacement (`2.43×`) and spread (`2.33×`), but collapsed uprightness (`0.524 → 0.141`, `upright_mean = -0.138`) by exploiting high-motion upside-down tumbling. This falsifies the naive claim that frame differencing transfers full gait semantics; it transfers a generic optical-motion prior.
3. **DINOv2 posture-gating substantially mitigates reward hacking while preserving broad exploration gains.** Coupling DINOv2's zero-parameter static CLS prototype with patch-token motion recovered nearly **3× higher quadruped uprightness** than FrameDiff (`0.141 → 0.399`, flipping `upright_mean` positive to `+0.129`) while maintaining **1.72×–4.50× wider skill spread** over vanilla METRA on all three unseen embodiments (`quad_target_long_light`, `cheetah`, and `walker`).
4. **Remaining gap and boundary of single-source zero-shot visual transfer.** On `quad_target_long_light`, DINOv2's upright-gated `primary_locomotion` (`0.3117`) still trailed vanilla METRA (`0.3774`) because `upright_final_half` (`0.399`) remained slightly below METRA (`0.524`). On `walker`, neither METRA nor DINOv2 discovered sustained upright bipedal walking within 1M steps (`upright_final_half = 0.174` vs. `0.120`), instead learning faster ground-crawling/lunging skills (`2.18×` spread, `2.21×` displacement). Visually distinguishing upright vs. inverted pose transfers well within quadrupeds (and correlates on cheetah), but a static quadruped prototype alone cannot specify unstable bipedal balance without multi-embodiment demonstrations or explicit stability priors.

---

## 5. Reproducibility & Oscar Artifacts

- **Baselines (`BehaviorTransfer-1M`):** `/oscar/scratch/ezhan153/metra-quadruped-1952a/hierarchical_dodont/artifacts/oscar_behavior_locked/behavior_transfer_summary_BehaviorTransfer-1M.json`
- **FrameDiff CNN (`FrameDiffTransfer-1M`):** `/oscar/scratch/ezhan153/metra-quadruped-1952a/hierarchical_dodont/artifacts/oscar_framediff_locked/framediff_transfer_summary_FrameDiffTransfer-1M.json` (`bundle_66352eb52b3c/ready_bundle_ba2cfa4cf146.json`)
- **DINOv2 (`DINOv2Transfer-1M`):** `/oscar/scratch/ezhan153/metra-quadruped-1952a/hierarchical_dodont/artifacts/oscar_dino_locked/dino_transfer_summary_DINOv2Transfer-1M.json` (`bundle_569553fa8d7a/ready_bundle_bcfb6249fd2c.json`)
