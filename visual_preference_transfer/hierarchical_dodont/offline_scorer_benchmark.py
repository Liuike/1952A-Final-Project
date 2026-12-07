"""Offline 4-scorer discrimination & color-invariance benchmark (zero training GPU hours).

Compares frozen visual reward scorers all fitted strictly on the 8 pinned `quad_nominal` clips:
  1. FrameDiff CNN (bundle_66352eb52b3c, grayscale 3-ch temporal difference)
  2. RGB DoDont (dodont-quadruped/checkpoints/dodont_scorer.pt, 6-ch RGB pair CNN)
  3. CLIP ViT-B/32 8-clip visual prototype (raw & 6-view color-jittered, SHA-256 pinned)
  4. DINOv2 v1 (full, static-only u_st, motion-only u_mo)
  5. DINOv2 v2 (full, static-only u_st, motion-only u_mo)

Evaluates:
  (A) Rollout-grouped discrimination on unseen `quad_target_long_light` across three steady-state
      regimes: Upright Walk (16 rollouts), Upright Idle (16 rollouts), Upside-Down Tumble (16 rollouts).
  (B) Controlled torso-recolor invariance on identical physical state trajectories (tan vs. red torso).
  (C) Cross-embodiment `cheetah` upright vs. flipped discrimination at matched moving speed.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

if os.name == "nt":
    os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("WANDB_MODE", "disabled")

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _THIS_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from hierarchical_dodont.behavior_reward import extract_torso_snapshot  # noqa: E402
from hierarchical_dodont.dino_scorer import (  # noqa: E402
    DINO_VITS14_EXPECTED_SHA256,
    _generate_color_jitter_views,
    _render_pinned_nominal_clips,
    load_dino_scorer,
)
from hierarchical_dodont.dodont_bridge import load_dodont_scorer, score_rgb_pairs  # noqa: E402
from hierarchical_dodont.embodiments import get_embodiment, make_quadruped_physics  # noqa: E402
from hierarchical_dodont.evaluate_behavior_transfer import (  # noqa: E402
    DEFAULT_ACTION_REPEAT,
    DEFAULT_STEPS,
    _load_policy_checkpoint_with_meta,
    _resolve_eval_policy_context,
    _rollout_substep_eval,
    generate_skill_bank,
)
from hierarchical_dodont.framediff_scorer import (  # noqa: E402
    DEFAULT_SOURCE_DIR,
    load_framediff_scorer,
    score_rgb_pairs_framediff,
)


CLIP_VIT_B32_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
DINO_V1_SHA256 = "569553fa8d7afad534cb65c6363ac57c2628e2b797470c23d838b3f628159519"
DINO_V2_SHA256 = "3e39beec75c3e962728f40676c504879129667f076e48ea3f62ec95a6736a0df"
FRAMEDIFF_SHA256 = "66352eb52b3c2b5b8d2a4bda78694ecb2b674cca83b5f4c1e53fcde9ee7f599a"

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# ---------------------------------------------------------------------------
# Pure Python-3.8 PyTorch OpenAI CLIP ViT-B/32 Visual Encoder (exact weights)
# ---------------------------------------------------------------------------
class _QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class _CLIPResBlock(nn.Module):
    def __init__(self, d_model: int = 768, n_head: int = 12) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential()
        self.mlp.add_module("c_fc", nn.Linear(d_model, d_model * 4))
        self.mlp.add_module("gelu", _QuickGELU())
        self.mlp.add_module("c_proj", nn.Linear(d_model * 4, d_model))
        self.ln_2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x


class _CLIPTransformer(nn.Module):
    def __init__(self, width: int = 768, layers: int = 12, heads: int = 12) -> None:
        super().__init__()
        self.resblocks = nn.Sequential(*[_CLIPResBlock(width, heads) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resblocks(x)


class CLIPViTB32Visual(nn.Module):
    """Exact OpenAI CLIP ViT-B/32 visual encoder loaded from official ViT-B-32.pt state_dict."""

    def __init__(self) -> None:
        super().__init__()
        width = 768
        self.conv1 = nn.Conv2d(3, width, kernel_size=32, stride=32, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros(50, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = _CLIPTransformer(width=width, layers=12, heads=12)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.zeros(width, 512))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)  # (B, 768, 7, 7)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # (B, 49, 768)
        cls = self.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, 50, 768)
        x = x + self.positional_embedding.to(x.dtype).unsqueeze(0)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_post(x[:, 0, :])
        x = x @ self.proj.to(x.dtype)
        return F.normalize(x, dim=-1)


def load_clip_vit_b32_visual(ckpt_path: Path, device: torch.device) -> Tuple[CLIPViTB32Visual, str]:
    raw_bytes = ckpt_path.read_bytes()
    actual_sha = sha256(raw_bytes).hexdigest()
    if actual_sha != CLIP_VIT_B32_SHA256:
        raise RuntimeError(f"CLIP ViT-B-32 SHA mismatch: {actual_sha} != {CLIP_VIT_B32_SHA256}")
    jit_mod = torch.jit.load(str(ckpt_path), map_location="cpu")
    full_sd = jit_mod.state_dict()
    vis_sd = {
        k[len("visual."):]: v.detach().float().cpu()
        for k, v in full_sd.items()
        if k.startswith("visual.")
    }
    model = CLIPViTB32Visual()
    model.load_state_dict(vis_sd, strict=True)
    model.eval().requires_grad_(False).to(device)
    return model, actual_sha


@torch.no_grad()
def extract_clip_embeddings(
    model: CLIPViTB32Visual,
    frames_nhwc: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    chunks: List[np.ndarray] = []
    n = len(frames_nhwc)
    for start in range(0, n, batch_size):
        x = torch.from_numpy(frames_nhwc[start : start + batch_size]).to(device=device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        x = (x - mean) / std
        emb = model(x)
        chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def fit_clip_8clip_prototypes(
    model: CLIPViTB32Visual,
    f1: np.ndarray,
    y: np.ndarray,
    device: torch.device,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Fit raw and 6-view color-jittered CLIP zero-parameter cosine prototypes on 8 source clips."""
    z_raw = extract_clip_embeddings(model, f1, device=device)

    def _proto(z: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu_do = z[labels == 1].mean(axis=0).astype(np.float64)
        mu_dont = z[labels == 0].mean(axis=0).astype(np.float64)
        mu_do /= max(float(np.linalg.norm(mu_do)), 1e-8)
        mu_dont /= max(float(np.linalg.norm(mu_dont)), 1e-8)
        return mu_do.astype(np.float32), mu_dont.astype(np.float32)

    raw_proto = _proto(z_raw, y)

    views = _generate_color_jitter_views(f1)
    view_embs = [z_raw]
    for v_frames in views[1:]:
        view_embs.append(extract_clip_embeddings(model, v_frames, device=device))
    z_all = np.concatenate(view_embs, axis=0)
    y_all = np.tile(y, len(views))
    jitter_proto = _proto(z_all, y_all)
    return {"clip_raw": raw_proto, "clip_jitter6": jitter_proto}


# ---------------------------------------------------------------------------
# Held-out rollout generation (quad_target_long_light + recolor + cheetah)
# ---------------------------------------------------------------------------
def _load_run_policy(run_dir: Path):
    mpath = run_dir / "run_manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    ckpt_path = run_dir / "option_policy_final.pt"
    exp_sha = (manifest.get("checkpoint_sha256s") or {}).get("option_policy_final.pt")
    policy, dim_opt, _sha, ckpt_meta = _load_policy_checkpoint_with_meta(
        ckpt_path, expected_sha256=exp_sha
    )
    disc, mean, std, eps, _norm_sha = _resolve_eval_policy_context(
        ckpt_meta=ckpt_meta,
        manifest=manifest,
        obs_mean=None,
        obs_std=None,
        obs_norm_eps=1e-8,
        discrete=None,
    )
    return policy, dim_opt, disc, mean, std, eps


def _capture_policy_rollout(
    target: str,
    policy: Any,
    skill: np.ndarray,
    *,
    obs_mean: Optional[np.ndarray],
    obs_std: Optional[np.ndarray],
    obs_norm_eps: float,
    reset_seed: int,
    steps: int = DEFAULT_STEPS,
    camera_id: str = "y",
    save_states: bool = False,
) -> Dict[str, Any]:
    frames: List[np.ndarray] = []
    uprights: List[float] = []
    coms: List[np.ndarray] = []
    times: List[float] = []
    qpos_list: List[np.ndarray] = []
    qvel_list: List[np.ndarray] = []

    def on_frame(physics: Any) -> None:
        frames.append(
            np.ascontiguousarray(
                physics.render(height=224, width=224, camera_id=camera_id), dtype=np.uint8
            )
        )
        com_xy, up = extract_torso_snapshot(physics)
        coms.append(com_xy.copy())
        uprights.append(float(up))
        times.append(float(physics.time()))
        if save_states:
            qpos_list.append(physics.data.qpos.copy())
            qvel_list.append(physics.data.qvel.copy())

    metrics = _rollout_substep_eval(
        target_name=target,
        policy=policy,
        skill=skill,
        reset_seed=reset_seed,
        steps=steps,
        action_repeat=DEFAULT_ACTION_REPEAT,
        obs_mean=obs_mean,
        obs_std=obs_std,
        obs_norm_eps=obs_norm_eps,
        on_frame=on_frame,
    )
    coms_arr = np.asarray(coms, dtype=np.float64)
    times_arr = np.asarray(times, dtype=np.float64)
    dt = np.maximum(np.diff(times_arr), 1e-6)
    speeds = np.linalg.norm(np.diff(coms_arr, axis=0), axis=1) / dt
    return {
        "frames": np.stack(frames, axis=0),  # (T+1, 224, 224, 3)
        "uprights": np.asarray(uprights, dtype=np.float64),  # (T+1,)
        "speeds": speeds,  # (T,)
        "metrics": metrics,
        "qpos": np.stack(qpos_list, axis=0) if save_states else None,
        "qvel": np.stack(qvel_list, axis=0) if save_states else None,
    }


def _capture_idle_quad_rollout(
    embodiment: str,
    reset_seed: int,
    steps: int = DEFAULT_STEPS,
    noise_sigma: float = 0.05,
) -> Dict[str, Any]:
    """Generate an upright stationary/idle rollout on `quad_target_long_light`."""
    from hierarchical_dodont.embodiments import make_quadruped_dmc_env

    spec = get_embodiment(embodiment)
    env = make_quadruped_dmc_env(spec, seed=reset_seed, action_repeat=DEFAULT_ACTION_REPEAT, time_limit=20.0)
    rng = np.random.default_rng(10000 + reset_seed)
    env.reset()
    act_shape = env.action_space.shape

    frames = [np.ascontiguousarray(env.physics.render(height=224, width=224, camera_id="y"), dtype=np.uint8)]
    com0, up0 = extract_torso_snapshot(env.physics)
    coms = [com0.copy()]
    uprights = [float(up0)]
    times = [float(env.physics.time())]

    for _ in range(steps):
        act = np.clip(rng.normal(0.0, noise_sigma, size=act_shape), -1.0, 1.0).astype(np.float32)
        _obs, _rew, done, _info = env.step(act)
        frames.append(np.ascontiguousarray(env.physics.render(height=224, width=224, camera_id="y"), dtype=np.uint8))
        com_xy, up = extract_torso_snapshot(env.physics)
        coms.append(com_xy.copy())
        uprights.append(float(up))
        times.append(float(env.physics.time()))
        if bool(done):
            break
    env.close()

    coms_arr = np.asarray(coms, dtype=np.float64)
    times_arr = np.asarray(times, dtype=np.float64)
    dt = np.maximum(np.diff(times_arr), 1e-6)
    speeds = np.linalg.norm(np.diff(coms_arr, axis=0), axis=1) / dt
    return {
        "frames": np.stack(frames, axis=0),
        "uprights": np.asarray(uprights, dtype=np.float64),
        "speeds": speeds,
    }


def _build_quad_target_benchmark_rollouts(
    cache_dir: Path,
    n_per_regime: int = 16,
    window_start: int = 100,
    window_end: int = 200,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build 16 Upright Walk, 16 Upright Idle, and 16 Upside-Down Tumble steady-state rollouts."""
    dn_pol, dim_opt, _disc, dn_m, dn_s, dn_e = _load_run_policy(
        cache_dir / "dino_v2_ratio025_quad_target"
    )
    bl_pol, _d2, _disc2, bl_m, bl_s, bl_e = _load_run_policy(cache_dir / "new_quad_target")
    skill_bank = generate_skill_bank(num_skills=32, dim_option=dim_opt, seed=0)

    walks: List[Dict[str, Any]] = []
    for sid in range(len(skill_bank)):
        if len(walks) >= n_per_regime:
            break
        r = _capture_policy_rollout(
            "quad_target_long_light",
            dn_pol,
            skill_bank[sid],
            obs_mean=dn_m,
            obs_std=dn_s,
            obs_norm_eps=dn_e,
            reset_seed=101,
            save_states=(len(walks) < 8),
        )
        up_w = float(r["uprights"][window_start:window_end].mean())
        sp_w = float(r["speeds"][window_start:window_end].mean())
        if up_w >= 0.80 and sp_w >= 1.0:
            walks.append(
                {
                    "id": f"walk_opt{sid:02d}_r101",
                    "regime": "walk",
                    "frames": r["frames"][window_start : window_end + 1],
                    "mean_upright": up_w,
                    "mean_speed": sp_w,
                    "qpos": r["qpos"][window_start : window_end + 1] if r["qpos"] is not None else None,
                    "qvel": r["qvel"][window_start : window_end + 1] if r["qvel"] is not None else None,
                }
            )

    tumbles: List[Dict[str, Any]] = []
    for rseed in (101, 102, 103, 104, 105, 106):
        for sid in range(len(skill_bank)):
            if len(tumbles) >= n_per_regime:
                break
            r = _capture_policy_rollout(
                "quad_target_long_light",
                bl_pol,
                skill_bank[sid],
                obs_mean=bl_m,
                obs_std=bl_s,
                obs_norm_eps=bl_e,
                reset_seed=rseed,
                save_states=(len(tumbles) < 8),
            )
            up_w = float(r["uprights"][window_start:window_end].mean())
            sp_w = float(r["speeds"][window_start:window_end].mean())
            if up_w <= -0.20 and sp_w >= 0.50:
                tumbles.append(
                    {
                        "id": f"tumble_opt{sid:02d}_r{rseed}",
                        "regime": "tumble",
                        "frames": r["frames"][window_start : window_end + 1],
                        "mean_upright": up_w,
                        "mean_speed": sp_w,
                        "qpos": r["qpos"][window_start : window_end + 1] if r["qpos"] is not None else None,
                        "qvel": r["qvel"][window_start : window_end + 1] if r["qvel"] is not None else None,
                    }
                )

    idles: List[Dict[str, Any]] = []
    for i in range(40):
        if len(idles) >= n_per_regime:
            break
        rseed = 200 + i
        r = _capture_idle_quad_rollout("quad_target_long_light", reset_seed=rseed, noise_sigma=0.05)
        up_w = float(r["uprights"][window_start:window_end].mean())
        sp_w = float(r["speeds"][window_start:window_end].mean())
        if up_w >= 0.80 and sp_w <= 0.25:
            idles.append(
                {
                    "id": f"idle_r{rseed}",
                    "regime": "idle",
                    "frames": r["frames"][window_start : window_end + 1],
                    "mean_upright": up_w,
                    "mean_speed": sp_w,
                    "qpos": None,
                    "qvel": None,
                }
            )

    if len(walks) < n_per_regime or len(tumbles) < n_per_regime or len(idles) < n_per_regime:
        raise RuntimeError(
            f"Insufficient rollouts collected: walk={len(walks)}, tumble={len(tumbles)}, idle={len(idles)}"
        )
    return {"walk": walks, "idle": idles, "tumble": tumbles}


# ---------------------------------------------------------------------------
# Unified Scoring Across All 4 Model Families (Exact Same Pairs)
# ---------------------------------------------------------------------------
def _score_pairs_all_models(
    f0: np.ndarray,
    f1: np.ndarray,
    *,
    framediff_model: Any,
    dodont_model: Any,
    clip_model: CLIPViTB32Visual,
    clip_protos: Dict[str, Tuple[np.ndarray, np.ndarray]],
    dino_v1: Any,
    dino_v2: Any,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Score identical (f0, f1) uint8 RGB pairs (N, 224, 224, 3) with all scorers."""
    out: Dict[str, np.ndarray] = {}

    # 1. FrameDiff CNN (score in (-1, 1) = 2*p - 1)
    fd_probs = score_rgb_pairs_framediff(framediff_model, f0, f1, device=str(device), batch_size=128)
    out["framediff"] = (2.0 * fd_probs - 1.0).astype(np.float32)

    # 2. RGB DoDont (centered score 2*p - 1 so threshold 0.0 == prob 0.5)
    dd_probs = score_rgb_pairs(dodont_model, f0, f1, device=str(device), batch_size=128)
    out["rgb_dodont"] = (2.0 * dd_probs - 1.0).astype(np.float32)

    # 3. CLIP ViT-B/32 8-clip visual prototypes (raw & 6-view color jitter)
    z_clip = extract_clip_embeddings(clip_model, f1, device=device, batch_size=64)
    for cname, (mu_do, mu_dont) in clip_protos.items():
        out[cname] = (z_clip @ (mu_do - mu_dont)).astype(np.float32)

    # 4 & 5. DINOv2 v1 and v2 (single shared ViT-S/14 forward pass since backbone is identical!)
    n = len(f0)
    cls_all, patch_all = dino_v2.extract_embeddings(
        np.concatenate([f0, f1], axis=0), device=device, batch_size=64
    )
    prev_idx = torch.arange(0, n, dtype=torch.long, device=device)
    curr_idx = torch.arange(n, 2 * n, dtype=torch.long, device=device)

    for tag, scorer in (("dino_v1", dino_v1), ("dino_v2", dino_v2)):
        s_full, _p, u_st, u_mo, _u_mo_g = scorer.score_embedding_pairs(
            cls_all, patch_all, prev_idx, curr_idx
        )
        out[f"{tag}_full"] = s_full.astype(np.float32)
        out[f"{tag}_static"] = u_st.astype(np.float32)
        out[f"{tag}_motion"] = u_mo.astype(np.float32)

    return out


def _rollout_grouped_metrics(
    pos_rollout_scores: List[np.ndarray],
    neg_rollout_scores: List[np.ndarray],
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    pos_means = np.asarray([float(np.mean(a)) for a in pos_rollout_scores], dtype=np.float64)
    neg_means = np.asarray([float(np.mean(a)) for a in neg_rollout_scores], dtype=np.float64)
    y_r = np.concatenate([np.ones(len(pos_means)), np.zeros(len(neg_means))])
    s_r = np.concatenate([pos_means, neg_means])

    rollout_auc = float(roc_auc_score(y_r, s_r))
    rollout_bal = float(balanced_accuracy_score(y_r, (s_r >= 0.0).astype(np.int64)))

    # Pooled frame-level AUC + cluster bootstrap CI over whole rollouts
    pos_frames = np.concatenate(pos_rollout_scores, axis=0)
    neg_frames = np.concatenate(neg_rollout_scores, axis=0)
    y_f = np.concatenate([np.ones(len(pos_frames)), np.zeros(len(neg_frames))])
    s_f = np.concatenate([pos_frames, neg_frames])
    frame_auc = float(roc_auc_score(y_f, s_f))

    rng = np.random.default_rng(seed)
    boot_aucs = []
    n_pos, n_neg = len(pos_rollout_scores), len(neg_rollout_scores)
    for _ in range(n_boot):
        pi = rng.integers(0, n_pos, size=n_pos)
        ni = rng.integers(0, n_neg, size=n_neg)
        bs = np.concatenate([pos_means[pi], neg_means[ni]])
        by = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
        boot_aucs.append(float(roc_auc_score(by, bs)))
    ci_lo, ci_hi = np.percentile(boot_aucs, [2.5, 97.5])

    pooled_std = float(np.sqrt(0.5 * (np.var(pos_means) + np.var(neg_means))))
    cohens_d = float((pos_means.mean() - neg_means.mean()) / max(pooled_std, 1e-8))
    return {
        "rollout_auc": rollout_auc,
        "rollout_auc_ci95": [float(ci_lo), float(ci_hi)],
        "rollout_bal_acc_at_0": rollout_bal,
        "frame_auc": frame_auc,
        "cohens_d": cohens_d,
        "pos_rollout_mean": float(pos_means.mean()),
        "pos_rollout_std": float(pos_means.std(ddof=0)),
        "neg_rollout_mean": float(neg_means.mean()),
        "neg_rollout_std": float(neg_means.std(ddof=0)),
    }


def _run_controlled_recolor_probe(
    walk_rollouts: List[Dict[str, Any]],
    tumble_rollouts: List[Dict[str, Any]],
    **models: Any,
) -> Dict[str, Any]:
    """Render identical quad_target_long_light state trajectories with tan vs. red torso."""
    spec_red = get_embodiment("quad_target_long_light")
    spec_tan = replace(spec_red, color_rgb=None)
    phys_red = make_quadruped_physics(spec_red)
    phys_tan = make_quadruped_physics(spec_tan)

    def _render_traj(phys: Any, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        imgs = []
        for t in range(len(qpos)):
            phys.data.qpos[:] = qpos[t]
            phys.data.qvel[:] = qvel[t]
            phys.forward()
            imgs.append(np.ascontiguousarray(phys.render(height=224, width=224, camera_id="y"), dtype=np.uint8))
        return np.stack(imgs, axis=0)

    selected = [r for r in walk_rollouts if r["qpos"] is not None][:8] + [
        r for r in tumble_rollouts if r["qpos"] is not None
    ][:8]
    labels = [1] * 8 + [0] * 8

    tan_f0s, tan_f1s, red_f0s, red_f1s = [], [], [], []
    lengths = []
    for r in selected:
        fr_tan = _render_traj(phys_tan, r["qpos"], r["qvel"])
        fr_red = _render_traj(phys_red, r["qpos"], r["qvel"])
        tan_f0s.append(fr_tan[:-1])
        tan_f1s.append(fr_tan[1:])
        red_f0s.append(fr_red[:-1])
        red_f1s.append(fr_red[1:])
        lengths.append(len(fr_tan) - 1)

    sc_tan = _score_pairs_all_models(
        np.concatenate(tan_f0s, axis=0), np.concatenate(tan_f1s, axis=0), **models
    )
    sc_red = _score_pairs_all_models(
        np.concatenate(red_f0s, axis=0), np.concatenate(red_f1s, axis=0), **models
    )

    recolor_report: Dict[str, Any] = {}
    for mname in sc_tan:
        # Split back by rollout
        idx = 0
        walk_tan, walk_red, tumb_tan, tumb_red = [], [], [], []
        for L, lab in zip(lengths, labels):
            t_seg = sc_tan[mname][idx : idx + L]
            r_seg = sc_red[mname][idx : idx + L]
            idx += L
            if lab == 1:
                walk_tan.append(t_seg)
                walk_red.append(r_seg)
            else:
                tumb_tan.append(t_seg)
                tumb_red.append(r_seg)
        wt = np.concatenate(walk_tan)
        wr = np.concatenate(walk_red)
        shift_walk = float(np.mean(wr - wt))
        abs_shift_walk = float(np.mean(np.abs(wr - wt)))
        auc_tan = float(
            roc_auc_score(
                [1] * 8 + [0] * 8,
                [float(a.mean()) for a in walk_tan] + [float(a.mean()) for a in tumb_tan],
            )
        )
        auc_red = float(
            roc_auc_score(
                [1] * 8 + [0] * 8,
                [float(a.mean()) for a in walk_red] + [float(a.mean()) for a in tumb_red],
            )
        )
        recolor_report[mname] = {
            "walk_mean_tan": float(wt.mean()),
            "walk_mean_red": float(wr.mean()),
            "walk_shift_red_minus_tan": shift_walk,
            "walk_mae_red_vs_tan": abs_shift_walk,
            "rollout_auc_tan": auc_tan,
            "rollout_auc_red": auc_red,
        }
    return recolor_report


def _run_cheetah_flip_diagnostic(cache_dir: Path, **models: Any) -> Dict[str, Any]:
    """Compare upright vs. flipped moving frames on cheetah at matched speed (|v| >= 1.5 m/s)."""
    pol, dim_opt, _disc, m_obs, s_obs, eps = _load_run_policy(cache_dir / "dino_v2_ratio025_cheetah")
    skill_bank = generate_skill_bank(num_skills=32, dim_option=dim_opt, seed=0)

    up_f0, up_f1, fl_f0, fl_f1 = [], [], [], []
    up_speeds, fl_speeds = [], []
    lag = 2
    for sid in range(len(skill_bank)):
        r = _capture_policy_rollout(
            "cheetah",
            pol,
            skill_bank[sid],
            obs_mean=m_obs,
            obs_std=s_obs,
            obs_norm_eps=eps,
            reset_seed=101,
            camera_id="side",
        )
        frames = r["frames"]
        ups = r["uprights"]
        sp = r["speeds"]
        for t in range(lag, len(frames)):
            spd = float(sp[t - 1])
            if spd < 1.5:
                continue
            if ups[t] >= 0.70 and len(up_f0) < 400:
                up_f0.append(frames[t - lag])
                up_f1.append(frames[t])
                up_speeds.append(spd)
            elif ups[t] <= 0.0 and len(fl_f0) < 400:
                fl_f0.append(frames[t - lag])
                fl_f1.append(frames[t])
                fl_speeds.append(spd)

    if len(up_f0) < 20 or len(fl_f0) < 20:
        return {"insufficient_samples": True, "n_upright": len(up_f0), "n_flipped": len(fl_f0)}

    f0_all = np.stack(up_f0 + fl_f0, axis=0)
    f1_all = np.stack(up_f1 + fl_f1, axis=0)
    sc = _score_pairs_all_models(f0_all, f1_all, **models)
    n_u = len(up_f0)
    y = np.concatenate([np.ones(n_u), np.zeros(len(fl_f0))])

    per_model = {}
    for mname, vals in sc.items():
        per_model[mname] = {
            "auc_upright_vs_flipped": float(roc_auc_score(y, vals)),
            "upright_mean": float(vals[:n_u].mean()),
            "flipped_mean": float(vals[n_u:].mean()),
        }
    return {
        "n_upright_pairs": n_u,
        "n_flipped_pairs": len(fl_f0),
        "upright_mean_speed": float(np.mean(up_speeds)),
        "flipped_mean_speed": float(np.mean(fl_speeds)),
        "per_model": per_model,
    }


def _plot_benchmark_figure(report: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.8), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    order = [
        ("rgb_dodont", "RGB DoDont\n(6-ch CNN)"),
        ("framediff", "FrameDiff\n(Gray Diff)"),
        ("clip_raw", "CLIP ViT-B/32\n(Raw Proto)"),
        ("clip_jitter6", "CLIP ViT-B/32\n(6-View Proto)"),
        ("dino_v2_static", "DINOv2 v2\nStatic Only"),
        ("dino_v2_motion", "DINOv2 v2\nMotion Only"),
        ("dino_v1_full", "DINOv2 v1\nFull"),
        ("dino_v2_full", "DINOv2 v2\nFull (Ours)"),
    ]

    # Panel A: Rollout ROC-AUC across Walk vs Tumble, Walk vs Idle, and Walk vs All Negatives
    ax = axes[0]
    ax.set_facecolor("#F8FAFC")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1", zorder=0)
    x = np.arange(len(order))
    w = 0.25
    tasks = [
        ("walk_vs_tumble", "Walk vs. Upside-Down Tumble", "#0F766E"),
        ("walk_vs_idle", "Walk vs. Upright Idle", "#2563EB"),
        ("walk_vs_all_neg", "Walk vs. All Negatives (Joint)", "#D97706"),
    ]
    for i, (tkey, tlbl, col) in enumerate(tasks):
        vals = [report["quad_target_long_light"][tkey][m]["rollout_auc"] for m, _ in order]
        bars = ax.bar(
            x + (i - 1) * w,
            vals,
            width=w,
            color=col,
            alpha=0.90,
            edgecolor="#1E293B",
            linewidth=0.6,
            label=tlbl,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#0F172A",
            )
    ax.axhline(0.5, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.8, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.3, color="#1E293B")
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Rollout-Grouped ROC-AUC (N=16 per regime)", fontsize=9.5, color="#1E293B")
    ax.set_title(
        "A. Unseen Quadruped (Long-Light): Held-Out Rollout Discrimination",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Controlled Torso-Recolor Shift (Red - Tan on identical upright walk trajectories)
    ax2 = axes[1]
    ax2.set_facecolor("#F8FAFC")
    ax2.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1", zorder=0)
    rc_order = [
        ("rgb_dodont", "RGB DoDont"),
        ("framediff", "FrameDiff"),
        ("clip_raw", "CLIP Raw Proto"),
        ("clip_jitter6", "CLIP 6-View Proto"),
        ("dino_v1_static", "DINOv2 v1 Static (u_st)"),
        ("dino_v2_static", "DINOv2 v2 Static (u_st)"),
        ("dino_v1_full", "DINOv2 v1 Full"),
        ("dino_v2_full", "DINOv2 v2 Full (Ours)"),
    ]
    y_pos = np.arange(len(rc_order))
    shifts = [report["controlled_torso_recolor"][m]["walk_shift_red_minus_tan"] for m, _ in rc_order]
    maes = [report["controlled_torso_recolor"][m]["walk_mae_red_vs_tan"] for m, _ in rc_order]
    bar_cols = ["#0F766E" if abs(s) < 0.08 else "#DC2626" for s in shifts]
    ax2.barh(
        y_pos,
        shifts,
        height=0.55,
        color=bar_cols,
        alpha=0.88,
        edgecolor="#1E293B",
        linewidth=0.6,
        zorder=3,
    )
    ax2.axvline(0.0, color="#0F172A", linewidth=1.0, zorder=4)
    lim = max(0.35, max(abs(s) for s in shifts) * 1.32)
    ax2.set_xlim(-lim, lim)
    for y_i, (s, mae) in enumerate(zip(shifts, maes)):
        ha = "left" if s >= 0 else "right"
        pad = 0.015 * lim if s >= 0 else -0.015 * lim
        ax2.text(
            s + pad,
            y_i,
            f"{s:+.3f} (MAE {mae:.3f})",
            va="center",
            ha=ha,
            fontsize=8.0,
            fontweight="bold",
            color="#0F172A",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in rc_order], fontsize=8.6, color="#1E293B")
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Score Shift on Identical Trajectories: Red Torso - Tan Torso", fontsize=9.0, color="#1E293B")
    ax2.set_title(
        "B. Controlled Torso-Recolor Sensitivity (Closer to 0 = Better)",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Offline 4-Scorer Benchmark (All Models Fitted Strictly on the Same 8 Source quad_nominal Clips)",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_dir", type=Path, default=_THIS_DIR / "artifacts" / "comparison_cache")
    parser.add_argument("--out_dir", type=Path, default=_THIS_DIR / "artifacts" / "oscar_results")
    parser.add_argument("--n_per_regime", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("1. Loading frozen scorers (FrameDiff, RGB DoDont, CLIP ViT-B/32, DINOv2 v1 & v2)...", flush=True)
    fd_model, fd_sha, _fd_meta = load_framediff_scorer(
        args.cache_dir / "framediff" / "framediff_scorer.pt",
        expected_sha256=FRAMEDIFF_SHA256,
        device=str(device),
    )
    dd_ckpt = _PROJECT_DIR / "dodont-quadruped" / "checkpoints" / "dodont_scorer.pt"
    dd_model, dd_sha = load_dodont_scorer(dd_ckpt, device=str(device))
    clip_model, clip_sha = load_clip_vit_b32_visual(
        args.cache_dir / "clip" / "ViT-B-32.pt", device=device
    )
    bb_path = args.cache_dir / "dino" / "dinov2_vits14_pretrain.pth"
    dino_v1, _h1, _b1, _m1 = load_dino_scorer(
        args.cache_dir / "dino" / "dino_head.pt",
        backbone_path=bb_path,
        expected_head_sha256=DINO_V1_SHA256,
        expected_backbone_sha256=DINO_VITS14_EXPECTED_SHA256,
        device=device,
    )
    dino_v2, _h2, _b2, _m2 = load_dino_scorer(
        args.cache_dir / "dino_v2" / "dino_head.pt",
        backbone_path=bb_path,
        expected_head_sha256=DINO_V2_SHA256,
        expected_backbone_sha256=DINO_VITS14_EXPECTED_SHA256,
        device=device,
    )

    proto_cache = args.cache_dir / "clip" / "clip_8clip_prototypes.npz"
    if proto_cache.is_file():
        print("2. Loading cached CLIP 8-clip source prototypes:", proto_cache, flush=True)
        z_npz = np.load(str(proto_cache))
        clip_protos = {
            "clip_raw": (z_npz["raw_do"].astype(np.float32), z_npz["raw_dont"].astype(np.float32)),
            "clip_jitter6": (z_npz["jit_do"].astype(np.float32), z_npz["jit_dont"].astype(np.float32)),
        }
    else:
        print("2. Fitting CLIP 8-clip source prototypes strictly on the 8 pinned quad_nominal clips...", flush=True)
        _f0_src, f1_src, y_src, _folds = _render_pinned_nominal_clips(DEFAULT_SOURCE_DIR)
        clip_protos = fit_clip_8clip_prototypes(clip_model, f1_src, y_src, device=device)
        np.savez(
            str(proto_cache),
            raw_do=clip_protos["clip_raw"][0],
            raw_dont=clip_protos["clip_raw"][1],
            jit_do=clip_protos["clip_jitter6"][0],
            jit_dont=clip_protos["clip_jitter6"][1],
        )

    models_kw = dict(
        framediff_model=fd_model,
        dodont_model=dd_model,
        clip_model=clip_model,
        clip_protos=clip_protos,
        dino_v1=dino_v1,
        dino_v2=dino_v2,
        device=device,
    )

    print("3. Collecting held-out quad_target_long_light steady-state rollouts (Walk / Idle / Tumble)...", flush=True)
    regimes = _build_quad_target_benchmark_rollouts(args.cache_dir, n_per_regime=args.n_per_regime)
    for rname, rlist in regimes.items():
        print(
            f"  {rname:7s}: n={len(rlist)} rollouts | mean_upright={np.mean([r['mean_upright'] for r in rlist]):+.3f} "
            f"| mean_speed={np.mean([r['mean_speed'] for r in rlist]):.3f} m/s",
            flush=True,
        )

    print("4. Scoring all 48 held-out rollouts identically across all scorers...", flush=True)
    all_rollouts = regimes["walk"] + regimes["idle"] + regimes["tumble"]
    f0_cat = np.concatenate([r["frames"][:-1] for r in all_rollouts], axis=0)
    f1_cat = np.concatenate([r["frames"][1:] for r in all_rollouts], axis=0)
    lengths = [len(r["frames"]) - 1 for r in all_rollouts]
    raw_scores = _score_pairs_all_models(f0_cat, f1_cat, **models_kw)

    per_regime_scores: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {"walk": [], "idle": [], "tumble": []} for m in raw_scores
    }
    for mname, arr in raw_scores.items():
        idx = 0
        for r, L in zip(all_rollouts, lengths):
            per_regime_scores[mname][r["regime"]].append(arr[idx : idx + L])
            idx += L

    quad_metrics: Dict[str, Dict[str, Any]] = {
        "walk_vs_tumble": {},
        "walk_vs_idle": {},
        "walk_vs_all_neg": {},
        "per_regime_rollout_means": {},
    }
    for mname in raw_scores:
        w_sc = per_regime_scores[mname]["walk"]
        i_sc = per_regime_scores[mname]["idle"]
        t_sc = per_regime_scores[mname]["tumble"]
        quad_metrics["walk_vs_tumble"][mname] = _rollout_grouped_metrics(w_sc, t_sc, seed=1)
        quad_metrics["walk_vs_idle"][mname] = _rollout_grouped_metrics(w_sc, i_sc, seed=2)
        quad_metrics["walk_vs_all_neg"][mname] = _rollout_grouped_metrics(w_sc, t_sc + i_sc, seed=3)
        quad_metrics["per_regime_rollout_means"][mname] = {
            reg: {
                "mean": float(np.mean([a.mean() for a in lst])),
                "std": float(np.std([a.mean() for a in lst], ddof=0)),
            }
            for reg, lst in (("walk", w_sc), ("idle", i_sc), ("tumble", t_sc))
        }

    print("5. Running controlled tan-vs-red torso recolor probe on identical state trajectories...", flush=True)
    recolor_report = _run_controlled_recolor_probe(regimes["walk"], regimes["tumble"], **models_kw)

    print("6. Running cross-embodiment cheetah upright-vs-flipped speed-matched diagnostic...", flush=True)
    cheetah_diag = _run_cheetah_flip_diagnostic(args.cache_dir, **models_kw)

    report = {
        "protocol": {
            "source_clips": "8 pinned quad_nominal clips (zero target labels)",
            "target_embodiment": "quad_target_long_light",
            "n_rollouts_per_regime": int(args.n_per_regime),
            "steady_state_window_steps": [100, 200],
            "scorer_digests": {
                "framediff_sha256": fd_sha,
                "rgb_dodont_sha256": dd_sha,
                "clip_vit_b32_sha256": clip_sha,
                "dino_v1_head_sha256": DINO_V1_SHA256,
                "dino_v2_head_sha256": DINO_V2_SHA256,
                "dino_backbone_sha256": DINO_VITS14_EXPECTED_SHA256,
            },
            "regime_physics_summary": {
                rname: {
                    "n_rollouts": len(rlist),
                    "mean_upright": float(np.mean([r["mean_upright"] for r in rlist])),
                    "mean_speed_mps": float(np.mean([r["mean_speed"] for r in rlist])),
                }
                for rname, rlist in regimes.items()
            },
        },
        "quad_target_long_light": quad_metrics,
        "controlled_torso_recolor": recolor_report,
        "cheetah_speed_matched_flip_diagnostic": cheetah_diag,
    }

    json_out = args.out_dir / "offline_4scorer_benchmark.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Wrote JSON:", json_out, flush=True)

    fig_out = args.out_dir / "figures" / "offline_4scorer_benchmark.png"
    _plot_benchmark_figure(report, fig_out)
    print("Wrote figure:", fig_out, flush=True)

    print("\n=== ROLLOUT-GROUPED ROC-AUC ON UNSEEN quad_target_long_light (N=16/regime) ===")
    print(f"{'Scorer':18s} | {'Walk vs Tumble':14s} | {'Walk vs Idle':14s} | {'Walk vs AllNeg':14s} | {'Red-Tan Shift':13s}")
    print("-" * 84)
    for mname in (
        "rgb_dodont",
        "framediff",
        "clip_raw",
        "clip_jitter6",
        "dino_v1_static",
        "dino_v1_motion",
        "dino_v1_full",
        "dino_v2_static",
        "dino_v2_motion",
        "dino_v2_full",
    ):
        wt = quad_metrics["walk_vs_tumble"][mname]["rollout_auc"]
        wi = quad_metrics["walk_vs_idle"][mname]["rollout_auc"]
        wa = quad_metrics["walk_vs_all_neg"][mname]["rollout_auc"]
        sh = recolor_report[mname]["walk_shift_red_minus_tan"]
        print(f"{mname:18s} | {wt:14.4f} | {wi:14.4f} | {wa:14.4f} | {sh:+13.4f}")

    if "per_model" in cheetah_diag:
        print(
            f"\n=== CHEETAH SPEED-MATCHED UPRIGHT vs FLIPPED (n={cheetah_diag['n_upright_pairs']} vs {cheetah_diag['n_flipped_pairs']}) ==="
        )
        for mname in ("rgb_dodont", "framediff", "clip_raw", "clip_jitter6", "dino_v2_static", "dino_v2_motion", "dino_v2_full"):
            d = cheetah_diag["per_model"][mname]
            print(
                f"{mname:18s} | AUC={d['auc_upright_vs_flipped']:.4f} | up={d['upright_mean']:+.3f} | flip={d['flipped_mean']:+.3f}"
            )


if __name__ == "__main__":
    main()
