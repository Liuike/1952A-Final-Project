"""Fixed skill-bank evaluator and 12-run sweep aggregator for behavior-transfer experiments.

Evaluates a final METRA option_policy checkpoint across 32 pre-generated unit-norm
skills x 3 fixed reset seeds (96 deterministic rollouts) with consistent per-substep
metric accumulation inside action_repeat on both quadruped variants and DMC cheetah.
"""

import argparse
import ast
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

from dm_control import suite  # noqa: E402
from dm_control.mujoco.wrapper.mjbindings import mjlib  # noqa: E402
from dm_control.rl import control  # noqa: E402
from dm_control.utils import rewards  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from envs.custom_dmc_tasks import cheetah, dmc, quadruped  # noqa: E402
from hierarchical_dodont.behavior_reward import extract_torso_snapshot  # noqa: E402
from hierarchical_dodont.dino_scorer import (  # noqa: E402
    DinoScorerIntegrityError,
    validate_dino_execution_env,
)
from hierarchical_dodont.embodiments import (  # noqa: E402
    EMBODIMENT_REGISTRY,
    get_embodiment,
    make_quadruped_physics,
)
from hierarchical_dodont.obs_normalizer import (  # noqa: E402
    DEFAULT_PRESET_DIR,
    OBS_NORM_EPS,
    apply_fixed_obs_normalization,
    default_preset_path,
    read_companion_sha256,
)


EVAL_PROTOCOL_VERSION = "behavior_transfer_eval_v2"
DEFAULT_EXPECTED_TARGETS = ("quad_target_long_light", "cheetah")
DEFAULT_EXPECTED_MODES = ("metra", "dino_additive")
DEFAULT_EXPECTED_SEEDS = (0, 1, 2)
DEFAULT_VJEPA_ANCHOR_STRIDE_BY_TARGET = {
    "quad_target_long_light": 5,
    "cheetah": 10,
}
VJEPA_POOLINGS = ("center_gauss", "uniform")
DEFAULT_DIM_OPTION = 4
DEFAULT_NUM_SKILLS = 32
DEFAULT_SKILL_SEED = 2026
DEFAULT_RESET_SEEDS = (101, 102, 103)
DEFAULT_STEPS = 200
DEFAULT_ACTION_REPEAT = 2
UPRIGHT_THRESHOLD = 0.70
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

LOCKED_1M_COMPARISON_CONFIG: Dict[str, Any] = {
    "encoder": 0,
    "dim_option": 4,
    "max_path_length": 200,
    "n_epochs": 625,
    "traj_batch_size": 8,
    "trans_minibatch_size": 256,
    "trans_optimization_epochs": 50,
    "sac_min_buffer_size": 10000,
    "sac_max_buffer_size": 1000000,
    "model_master_dim": 1024,
    "model_master_num_layers": 2,
    "common_lr": 1e-4,
    "alpha": 0.01,
    "sac_tau": 5e-3,
    "sac_discount": 0.99,
    "dual_lam": 30.0,
    "dual_slack": 1e-3,
    "dual_dist": "one",
    "n_epochs_per_eval": 125,
    "num_random_trajectories": 16,
    "use_gpu": 1,
    "n_parallel": 4,
    "n_thread": 1,
    "local_sampler": False,
    "action_repeat": 2,
    "measured_train_transitions": 1000000,
}

LOCKED_VJEPA_2M_NORM_CONFIG: Dict[str, Any] = {
    "encoder": 0,
    "normalizer_type": "preset",
    "dim_option": 4,
    "discrete": 0,
    "unit_length": 1,
    "max_path_length": 200,
    "n_epochs": 1250,
    "traj_batch_size": 8,
    "trans_minibatch_size": 256,
    "trans_optimization_epochs": 100,
    "sac_min_buffer_size": 10000,
    "sac_max_buffer_size": 1000000,
    "model_master_dim": 1024,
    "model_master_num_layers": 2,
    "common_lr": 1e-4,
    "alpha": 0.01,
    "sac_tau": 5e-3,
    "sac_discount": 0.99,
    "dual_lam": 30.0,
    "dual_slack": 1e-3,
    "dual_dist": "one",
    "n_epochs_per_eval": 125,
    "n_epochs_per_log": 10,
    "n_epochs_per_save": 250,
    "n_epochs_per_pt_save": 250,
    "num_random_trajectories": 48,
    "use_gpu": 1,
    "n_parallel": 4,
    "n_thread": 1,
    "local_sampler": False,
    "action_repeat": 2,
    "measured_train_transitions": 2000000,
}

REQUIRED_FINITE_EVAL_METRICS: Tuple[str, ...] = (
    "primary_locomotion_mean",
    "upright_gated_score_mean",
    "native_dmc_reward_mean",
    "upright_final_half_frac",
    "upright_mean",
    "net_displacement_m",
    "endpoint_spread_median",
)


def generate_skill_bank(
    dim_option: int = 4,
    num_skills: int = DEFAULT_NUM_SKILLS,
    seed: int = DEFAULT_SKILL_SEED,
) -> np.ndarray:
    """Deterministic unit-norm continuous skills matching METRA's Gaussian-normalized prior."""
    rng = np.random.RandomState(int(seed))
    skills = rng.randn(int(num_skills), int(dim_option)).astype(np.float64)
    norms = np.maximum(np.linalg.norm(skills, axis=1, keepdims=True), 1e-8)
    return (skills / norms).astype(np.float32)


def _make_substep_env(target_name: str, reset_seed: int) -> Any:
    """Create underlying dm_control env at action_repeat=1 matching training observation/action stack."""
    rng = np.random.RandomState(int(reset_seed))
    if target_name == "cheetah":
        env = cheetah.make(
            "run_forward_color",
            task_kwargs={"random": rng},
            environment_kwargs={"flat_observation": True},
            visualize_reward=False,
        )
    elif target_name == "walker":
        env = suite.load(
            "walker",
            "run",
            task_kwargs={"random": rng, "time_limit": 25.0},
            environment_kwargs={"flat_observation": True},
            visualize_reward=False,
        )
    elif target_name in EMBODIMENT_REGISTRY:
        spec = get_embodiment(target_name)
        physics = make_quadruped_physics(spec)
        task = quadruped.Move(desired_speed=quadruped._RUN_SPEED, random=rng)
        env = control.Environment(
            physics,
            task,
            time_limit=20.0,
            control_timestep=quadruped._CONTROL_TIMESTEP,
            flat_observation=True,
        )
    else:
        raise ValueError("Unsupported target_name {!r}.".format(target_name))

    env = dmc.ActionDTypeWrapper(env, np.float32)
    env = dmc.ObservationDTypeWrapper(env, np.float32)
    env = dmc.ActionScaleWrapper(env, minimum=-1.0, maximum=1.0)
    env = dmc.ExtendedTimeStepWrapper(env)
    return env


def _score_substep(target_name: str, physics: Any, native_reward: float) -> Tuple[float, float, float, np.ndarray]:
    """Return (primary_score, upright_gated_score, upright, com_xy) for one physics substep."""
    com_xy, upright = extract_torso_snapshot(physics)
    if target_name == "cheetah":
        speed_abs = abs(float(physics.speed()))
        primary = float(np.clip(speed_abs / 10.0, 0.0, 1.0))
        upright_gated = float(0.5 * (upright + 1.0) * primary)
        return primary, upright_gated, upright, com_xy

    if target_name == "walker":
        torso_height = float(physics.torso_height())
        walker_upright = float(physics.torso_upright())
        is_fallen = (torso_height < 0.8) or (walker_upright < 0.5)
        if is_fallen:
            return 0.0, 0.0, walker_upright, com_xy
        stand_height = float(
            rewards.tolerance(
                torso_height,
                bounds=(1.2, float("inf")),
                margin=0.4,
                sigmoid="linear",
                value_at_margin=0.0,
            )
        )
        stand_term = (3.0 * stand_height + 0.5 * (1.0 + walker_upright)) / 4.0
        speed_abs = abs(float(physics.horizontal_velocity()))
        speed_term = float(np.clip(speed_abs / 8.0, 0.0, 1.0))
        primary = float(stand_term * speed_term)
        return primary, primary, walker_upright, com_xy

    # Explicitly refresh MuJoCo derived subtree velocities before reading subtree_linvel
    mjlib.mj_subtreeVel(physics.model.ptr, physics.data.ptr)
    horiz_vel = np.asarray(physics.named.data.subtree_linvel["torso"][:2], dtype=np.float64)
    horiz_speed = float(np.linalg.norm(horiz_vel))
    upright_term = float(
        rewards.tolerance(
            upright,
            bounds=(1.0, float("inf")),
            sigmoid="linear",
            margin=2.0,
            value_at_margin=0.0,
        )
    )
    move_term = float(
        rewards.tolerance(
            horiz_speed,
            bounds=(float(quadruped._RUN_SPEED), float("inf")),
            margin=float(quadruped._RUN_SPEED),
            value_at_margin=0.5,
            sigmoid="linear",
        )
    )
    primary = upright_term * move_term
    return primary, primary, upright, com_xy


def _load_policy_checkpoint_with_meta(
    checkpoint_path: Path,
    expected_sha256: Optional[str] = None,
) -> Tuple[Any, int, str, Dict[str, Any]]:
    raw_bytes = Path(checkpoint_path).read_bytes()
    actual_sha = sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.strip().lower():
        raise RuntimeError(
            "Checkpoint SHA-256 mismatch for {}: expected {}, got {}.".format(
                checkpoint_path, expected_sha256, actual_sha
            )
        )
    ckpt = torch.load(io.BytesIO(raw_bytes), map_location="cpu")
    policy = ckpt["policy"].cpu().eval()
    dim_option = int(ckpt["dim_option"])
    meta: Dict[str, Any] = {
        "discrete": bool(int(ckpt["discrete"])) if "discrete" in ckpt and ckpt["discrete"] is not None else None,
        "unit_length": bool(int(ckpt["unit_length"])) if "unit_length" in ckpt and ckpt["unit_length"] is not None else None,
        "normalize_obs": bool(ckpt["normalize_obs"]) if "normalize_obs" in ckpt and ckpt["normalize_obs"] is not None else None,
        "obs_mean": (
            np.asarray(ckpt["obs_mean"], dtype=np.float64).reshape(-1)
            if ckpt.get("obs_mean") is not None
            else None
        ),
        "obs_std": (
            np.asarray(ckpt["obs_std"], dtype=np.float64).reshape(-1)
            if ckpt.get("obs_std") is not None
            else None
        ),
        "obs_norm_eps": (
            float(ckpt["obs_norm_eps"])
            if ckpt.get("obs_norm_eps") is not None
            else None
        ),
        "obs_normalizer_sha256": (
            str(ckpt["obs_normalizer_sha256"]).strip().lower()
            if ckpt.get("obs_normalizer_sha256")
            else None
        ),
    }
    return policy, dim_option, actual_sha, meta


def _load_policy_checkpoint(
    checkpoint_path: Path,
    expected_sha256: Optional[str] = None,
) -> Tuple[Any, int, str]:
    policy, dim_option, actual_sha, _meta = _load_policy_checkpoint_with_meta(
        checkpoint_path, expected_sha256=expected_sha256
    )
    return policy, dim_option, actual_sha


def _resolve_eval_policy_context(
    ckpt_meta: Dict[str, Any],
    manifest: Optional[Dict[str, Any]],
    obs_mean: Optional[Sequence[float]],
    obs_std: Optional[Sequence[float]],
    obs_norm_eps: float,
    discrete: Optional[bool],
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], float, Optional[str]]:
    """Resolve discrete & observation-normalization settings fail-closed across ckpt and manifest."""
    m = manifest if isinstance(manifest, dict) else {}

    # 1. Validate checkpoint vs manifest discrete consistency BEFORE checking explicit args
    m_discrete: Optional[bool] = (
        bool(int(m["discrete"])) if "discrete" in m and m["discrete"] is not None else None
    )
    c_discrete: Optional[bool] = ckpt_meta.get("discrete")
    if c_discrete is not None and m_discrete is not None and c_discrete != m_discrete:
        raise RuntimeError(
            "Checkpoint discrete ({}) contradicts manifest discrete ({}).".format(
                c_discrete, m_discrete
            )
        )
    recorded_discrete = c_discrete if c_discrete is not None else m_discrete
    if discrete is not None:
        if recorded_discrete is not None and bool(discrete) != recorded_discrete:
            raise RuntimeError(
                "Explicit discrete ({}) contradicts recorded discrete ({}).".format(
                    bool(discrete), recorded_discrete
                )
            )
        resolved_discrete = bool(discrete)
    else:
        resolved_discrete = bool(recorded_discrete) if recorded_discrete is not None else False

    # 2. Validate checkpoint vs manifest normalization & epsilon consistency BEFORE explicit args
    c_norm = ckpt_meta.get("normalize_obs")
    m_norm: Optional[bool] = None
    if "normalize_obs" in m and m["normalize_obs"] is not None:
        m_norm = bool(m["normalize_obs"])
    elif m.get("normalizer_type") in ("off", "preset"):
        m_norm = m.get("normalizer_type") == "preset"
    if c_norm is not None and m_norm is not None and c_norm != m_norm:
        raise RuntimeError(
            "Checkpoint normalize_obs ({}) contradicts manifest normalize_obs ({}).".format(
                c_norm, m_norm
            )
        )
    recorded_norm = c_norm if c_norm is not None else m_norm

    c_mean = ckpt_meta.get("obs_mean")
    c_std = ckpt_meta.get("obs_std")
    m_mean = (
        np.asarray(m["obs_mean"], dtype=np.float64).reshape(-1)
        if m.get("obs_mean") is not None
        else None
    )
    m_std = (
        np.asarray(m["obs_std"], dtype=np.float64).reshape(-1)
        if m.get("obs_std") is not None
        else None
    )
    if (c_mean is None) != (c_std is None):
        raise RuntimeError("Checkpoint has only one of obs_mean/obs_std.")
    if (m_mean is None) != (m_std is None):
        raise RuntimeError("Manifest has only one of obs_mean/obs_std.")
    if c_mean is not None and c_std is not None and m_mean is not None and m_std is not None:
        if c_mean.shape != m_mean.shape or c_std.shape != m_std.shape or not (
            np.allclose(c_mean, m_mean, rtol=1e-6, atol=1e-9)
            and np.allclose(c_std, m_std, rtol=1e-6, atol=1e-9)
        ):
            raise RuntimeError("Checkpoint obs_mean/obs_std contradict manifest obs_mean/obs_std.")

    c_eps = ckpt_meta.get("obs_norm_eps")
    m_eps = float(m["obs_norm_eps"]) if m.get("obs_norm_eps") is not None else None
    for eps_label, eps_candidate in (("checkpoint", c_eps), ("manifest", m_eps), ("arg", float(obs_norm_eps))):
        if eps_candidate is not None and (not math.isfinite(float(eps_candidate)) or float(eps_candidate) <= 0.0):
            raise RuntimeError("Non-finite or non-positive {} obs_norm_eps: {!r}".format(eps_label, eps_candidate))
    if c_eps is not None and m_eps is not None and not math.isclose(float(c_eps), float(m_eps), rel_tol=1e-6, abs_tol=1e-12):
        raise RuntimeError(
            "Checkpoint obs_norm_eps ({}) contradicts manifest obs_norm_eps ({}).".format(c_eps, m_eps)
        )
    recorded_eps = float(c_eps) if c_eps is not None else (float(m_eps) if m_eps is not None else float(obs_norm_eps))

    c_sha = ckpt_meta.get("obs_normalizer_sha256")
    m_sha = str(m["obs_normalizer_sha256"]).strip().lower() if m.get("obs_normalizer_sha256") else None
    if c_sha and m_sha and c_sha != m_sha:
        raise RuntimeError(
            "Checkpoint obs_normalizer_sha256 ({}) != manifest ({}).".format(c_sha, m_sha)
        )
    recorded_sha = c_sha or m_sha
    recorded_mean = c_mean if c_mean is not None else m_mean
    recorded_std = c_std if c_std is not None else m_std
    if recorded_mean is not None and recorded_std is not None:
        if recorded_mean.shape != recorded_std.shape or not (
            bool(np.all(np.isfinite(recorded_mean)))
            and bool(np.all(np.isfinite(recorded_std)))
            and bool(np.all(recorded_std >= 0.0))
        ):
            raise RuntimeError("Non-finite or invalid recorded obs_mean/obs_std.")

    # 3. Validate explicit obs_mean/obs_std against recorded metadata
    if (obs_mean is None) != (obs_std is None):
        raise ValueError("Both obs_mean and obs_std must be provided together (or both None).")
    if obs_mean is not None and obs_std is not None:
        mean_arr = np.asarray(obs_mean, dtype=np.float64).reshape(-1)
        std_arr = np.asarray(obs_std, dtype=np.float64).reshape(-1)
        if mean_arr.shape != std_arr.shape or not (
            bool(np.all(np.isfinite(mean_arr))) and bool(np.all(np.isfinite(std_arr))) and bool(np.all(std_arr >= 0.0))
        ):
            raise ValueError("Invalid explicit obs_mean/obs_std passed to evaluator.")
        if recorded_norm is False:
            raise RuntimeError("Explicit obs_mean/obs_std supplied for a run recorded with normalize_obs=False.")
        if recorded_mean is not None and recorded_std is not None:
            if mean_arr.shape != recorded_mean.shape or std_arr.shape != recorded_std.shape or not (
                np.allclose(mean_arr, recorded_mean, rtol=1e-6, atol=1e-9)
                and np.allclose(std_arr, recorded_std, rtol=1e-6, atol=1e-9)
            ):
                raise RuntimeError("Explicit obs_mean/obs_std contradict recorded checkpoint/manifest stats.")
            return resolved_discrete, recorded_mean, recorded_std, recorded_eps, recorded_sha
        # Filling missing legacy metadata: preserve recorded epsilon if present, never attach unverified digest
        return resolved_discrete, mean_arr, std_arr, recorded_eps, None

    resolved_norm = bool(recorded_norm) if recorded_norm is not None else False
    if not resolved_norm:
        return resolved_discrete, None, None, recorded_eps, None

    if recorded_mean is None or recorded_std is None:
        raise RuntimeError(
            "Policy requires normalize_obs=True, but obs_mean/obs_std are missing from both checkpoint and manifest."
        )
    if recorded_mean.shape != recorded_std.shape or not (
        bool(np.all(np.isfinite(recorded_mean)))
        and bool(np.all(np.isfinite(recorded_std)))
        and bool(np.all(recorded_std >= 0.0))
    ):
        raise RuntimeError("Non-finite or invalid obs_mean/obs_std resolved for evaluation.")

    return resolved_discrete, recorded_mean, recorded_std, recorded_eps, recorded_sha


def _rollout_substep_eval(
    target_name: str,
    policy: Any,
    skill: np.ndarray,
    reset_seed: int,
    steps: int,
    action_repeat: int,
    *,
    obs_mean: Optional[np.ndarray] = None,
    obs_std: Optional[np.ndarray] = None,
    obs_norm_eps: float = OBS_NORM_EPS,
    on_frame: Optional[Callable[[Any], None]] = None,
) -> Dict[str, Any]:
    env = _make_substep_env(target_name, reset_seed=reset_seed)
    time_step = env.reset()
    obs = np.asarray(time_step.observation, dtype=np.float32).reshape(-1)
    start_com_xy, _ = extract_torso_snapshot(env.physics)
    last_com_xy = start_com_xy.copy()
    if on_frame is not None:
        on_frame(env.physics)

    primaries: List[float] = []
    upright_gateds: List[float] = []
    native_rewards: List[float] = []
    uprights: List[float] = []
    decisions_completed = 0

    with torch.no_grad():
        for _ in range(int(steps)):
            policy_obs = (
                apply_fixed_obs_normalization(obs, obs_mean, obs_std, eps=obs_norm_eps)
                if (obs_mean is not None and obs_std is not None)
                else obs
            )
            inp = np.concatenate((policy_obs, skill), axis=0)[None]
            actions, _ = policy.get_mode_actions(inp)
            act = np.clip(np.asarray(actions[0], dtype=np.float32), -1.0, 1.0)
            decisions_completed += 1

            terminated = False
            for _rep in range(int(action_repeat)):
                time_step = env.step(act)
                nat_r = float(time_step.reward or 0.0)
                prim, ug, up, com_xy = _score_substep(target_name, env.physics, nat_r)
                primaries.append(prim)
                upright_gateds.append(ug)
                native_rewards.append(nat_r)
                uprights.append(up)
                last_com_xy = com_xy
                if time_step.last():
                    terminated = True
                    break

            obs = np.asarray(time_step.observation, dtype=np.float32).reshape(-1)
            if on_frame is not None:
                on_frame(env.physics)
            if terminated:
                break

    endpoint_disp = last_com_xy - start_com_xy
    u_arr = np.asarray(uprights, dtype=np.float64)
    half_idx = len(u_arr) // 2
    return {
        "decisions_completed": int(decisions_completed),
        "substeps_executed": int(len(primaries)),
        "primary_locomotion_mean": float(np.mean(primaries)),
        "upright_gated_score_mean": float(np.mean(upright_gateds)),
        "native_dmc_reward_mean": float(np.mean(native_rewards)),
        "upright_final_half_frac": float(np.mean(u_arr[half_idx:] >= UPRIGHT_THRESHOLD)),
        "upright_mean": float(np.mean(u_arr)),
        "net_displacement_m": float(np.linalg.norm(endpoint_disp)),
        "endpoint_disp_xy": [float(endpoint_disp[0]), float(endpoint_disp[1])],
    }


def _median_pairwise_distance(endpoints: np.ndarray) -> float:
    n = endpoints.shape[0]
    if n < 2:
        return 0.0
    dists: List[float] = []
    for i in range(n):
        diffs = endpoints[i + 1 :] - endpoints[i]
        dists.extend(np.linalg.norm(diffs, axis=1).tolist())
    return float(np.median(dists))


def evaluate_behavior_checkpoint(
    checkpoint_path: Path,
    target_name: str,
    *,
    expected_sha256: Optional[str] = None,
    manifest: Optional[Dict[str, Any]] = None,
    obs_mean: Optional[Sequence[float]] = None,
    obs_std: Optional[Sequence[float]] = None,
    obs_norm_eps: float = OBS_NORM_EPS,
    discrete: Optional[bool] = None,
    steps: int = DEFAULT_STEPS,
    action_repeat: int = DEFAULT_ACTION_REPEAT,
    num_skills: int = DEFAULT_NUM_SKILLS,
    skill_seed: int = DEFAULT_SKILL_SEED,
    reset_seeds: Sequence[int] = DEFAULT_RESET_SEEDS,
) -> Dict[str, Any]:
    """Evaluate one policy checkpoint on fixed skills x fixed resets (continuous or discrete)."""
    policy, dim_option, ckpt_sha, ckpt_meta = _load_policy_checkpoint_with_meta(
        checkpoint_path, expected_sha256=expected_sha256
    )
    resolved_discrete, res_mean, res_std, res_eps, res_norm_sha = _resolve_eval_policy_context(
        ckpt_meta=ckpt_meta,
        manifest=manifest,
        obs_mean=obs_mean,
        obs_std=obs_std,
        obs_norm_eps=obs_norm_eps,
        discrete=discrete,
    )
    if resolved_discrete:
        skills = np.eye(dim_option, dtype=np.float32)
    else:
        skills = generate_skill_bank(dim_option=dim_option, num_skills=num_skills, seed=skill_seed)

    all_rollouts: List[Dict[str, Any]] = []
    per_reset_spreads: List[float] = []
    for rseed in reset_seeds:
        reset_endpoints: List[List[float]] = []
        for s_idx in range(len(skills)):
            res = _rollout_substep_eval(
                target_name=target_name,
                policy=policy,
                skill=skills[s_idx],
                reset_seed=int(rseed),
                steps=steps,
                action_repeat=action_repeat,
                obs_mean=res_mean,
                obs_std=res_std,
                obs_norm_eps=res_eps,
            )
            res["skill_idx"] = int(s_idx)
            res["reset_seed"] = int(rseed)
            all_rollouts.append(res)
            reset_endpoints.append(res["endpoint_disp_xy"])
        per_reset_spreads.append(
            _median_pairwise_distance(np.asarray(reset_endpoints, dtype=np.float64))
        )

    return {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "target_name": target_name,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha,
        "dim_option": dim_option,
        "discrete": bool(resolved_discrete),
        "normalize_obs": bool(res_mean is not None),
        "obs_normalizer_sha256": res_norm_sha,
        "num_skills": int(len(skills)),
        "skill_seed": int(skill_seed),
        "reset_seeds": [int(s) for s in reset_seeds],
        "steps": int(steps),
        "action_repeat": int(action_repeat),
        "num_rollouts": int(len(all_rollouts)),
        "primary_locomotion_mean": float(np.mean([r["primary_locomotion_mean"] for r in all_rollouts])),
        "upright_gated_score_mean": float(np.mean([r["upright_gated_score_mean"] for r in all_rollouts])),
        "native_dmc_reward_mean": float(np.mean([r["native_dmc_reward_mean"] for r in all_rollouts])),
        "upright_final_half_frac": float(np.mean([r["upright_final_half_frac"] for r in all_rollouts])),
        "upright_mean": float(np.mean([r["upright_mean"] for r in all_rollouts])),
        "net_displacement_m": float(np.mean([r["net_displacement_m"] for r in all_rollouts])),
        "endpoint_spread_median": float(np.mean(per_reset_spreads)),
        "per_reset_endpoint_spreads": [float(v) for v in per_reset_spreads],
        "mean_substeps_executed": float(np.mean([r["substeps_executed"] for r in all_rollouts])),
    }


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.match(val.strip().lower()))


def _is_finite_float(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _parse_strict_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return int(val)


def _parse_namespace_args_from_log(run_dir: Path) -> Dict[str, Any]:
    """Parse key=value pairs from dowel's `ARGS: Namespace(...)` line in debug.log."""
    log_path = run_dir / "debug.log"
    if not log_path.is_file():
        return {}
    ns_text: Optional[str] = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        idx = line.find("ARGS: Namespace(")
        if idx >= 0:
            ns_text = line[idx + len("ARGS: Namespace(") :].strip()
            if ns_text.endswith(")"):
                ns_text = ns_text[:-1]
            break
    if not ns_text:
        return {}

    parsed: Dict[str, Any] = {}
    # Match top-level key=value items where values may be primitives or PosixPath/WindowsPath(...)
    pattern = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)=(.*?)(?:,\s*(?=[a-zA-Z_][a-zA-Z0-9_]*=)|$)")
    for key, raw_val in pattern.findall(ns_text):
        val_s = raw_val.strip()
        if val_s.startswith(("PosixPath(", "WindowsPath(", "Path(")) and val_s.endswith(")"):
            inner = val_s[val_s.find("(") + 1 : -1]
            try:
                parsed[key] = ast.literal_eval(inner)
            except Exception:
                parsed[key] = inner
            continue
        try:
            parsed[key] = ast.literal_eval(val_s)
        except Exception:
            parsed[key] = val_s
    return parsed


def _values_match(act_v: Any, exp_v: Any, *, strict_int: bool = False) -> bool:
    if isinstance(exp_v, bool):
        return isinstance(act_v, bool) and (act_v == exp_v)
    if isinstance(exp_v, float):
        return _is_finite_float(act_v) and math.isclose(
            float(act_v), exp_v, rel_tol=1e-6, abs_tol=1e-12
        )
    if isinstance(exp_v, int):
        if strict_int:
            return (not isinstance(act_v, bool)) and isinstance(act_v, int) and act_v == exp_v
        return (
            (not isinstance(act_v, bool))
            and _is_finite_float(act_v)
            and float(act_v) == float(exp_v)
        )
    return str(act_v) == str(exp_v)


def _check_run_training_config(
    run_dir: Path,
    manifest: Dict[str, Any],
    expected_config: Dict[str, Any],
    *,
    strict_int: bool = False,
) -> List[str]:
    """Validate run_dir against expected_config, rejecting contradictions between ARGS and manifest."""
    log_args = _parse_namespace_args_from_log(run_dir)
    manifest_cfg = (
        dict(manifest["resolved_training_config"])
        if isinstance(manifest.get("resolved_training_config"), dict)
        else {}
    )
    top_manifest_fields: Dict[str, Any] = {}
    for k in expected_config.keys():
        if k in manifest and (strict_int or manifest[k] is not None):
            top_manifest_fields[k] = manifest[k]

    mismatches: List[str] = []
    for k, exp_v in expected_config.items():
        sources: List[Tuple[str, Any]] = []
        if k in log_args:
            sources.append(("args_log", log_args[k]))
        if k in manifest_cfg:
            sources.append(("resolved_training_config", manifest_cfg[k]))
        if k in top_manifest_fields:
            sources.append(("manifest", top_manifest_fields[k]))
        if not sources:
            # Historical BehaviorTransfer-1M manifests omitted action_repeat (always 2 in make_target_env)
            if k == "action_repeat":
                sources.append(("implicit_action_repeat", 2))
            else:
                mismatches.append("missing_{}".format(k))
                continue

        # Reject contradictory values across sources (no silent precedence hiding!)
        first_src, first_val = sources[0]
        for other_src, other_val in sources[1:]:
            if isinstance(exp_v, float):
                same = _is_finite_float(first_val) and _values_match(other_val, float(first_val))
            elif isinstance(exp_v, int) and not isinstance(exp_v, bool) and strict_int:
                same = (
                    not isinstance(first_val, bool)
                    and isinstance(first_val, int)
                    and _values_match(other_val, first_val, strict_int=True)
                )
            else:
                same = _values_match(other_val, first_val, strict_int=strict_int)
            if not same:
                mismatches.append(
                    "contradictory_{}({}={!r}_vs_{}={!r})".format(
                        k, first_src, first_val, other_src, other_val
                    )
                )
        for src_name, act_v in sources:
            if not _values_match(act_v, exp_v, strict_int=strict_int):
                mismatches.append(
                    "{}[{}]={!r}!=expected_{!r}".format(k, src_name, act_v, exp_v)
                )
    return mismatches


def audit_baseline_runs(
    baseline_exp_dir: Path,
    *,
    expected_targets: Sequence[str] = DEFAULT_EXPECTED_TARGETS,
    expected_seeds: Sequence[int] = DEFAULT_EXPECTED_SEEDS,
    expected_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit historical vanilla METRA baseline runs for exact hyperparameter & checkpoint parity."""
    cfg = dict(LOCKED_1M_COMPARISON_CONFIG if expected_config is None else expected_config)
    root = Path(baseline_exp_dir)
    found: Dict[Tuple[str, int], Dict[str, Any]] = {}
    failures: List[Dict[str, Any]] = []

    for manifest_path in sorted(root.glob("*/run_manifest.json")):
        run_dir = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(manifest.get("guidance_mode", "")) != "metra":
            continue
        target = str(manifest.get("embodiment", ""))
        seed = int(manifest.get("seed", -1))
        if target not in expected_targets or seed not in expected_seeds:
            continue

        key = (target, seed)
        if key in found:
            failures.append({"run_dir": str(run_dir), "reason": "duplicate_metra_key", "key": list(key)})
            continue

        mismatches = _check_run_training_config(run_dir, manifest, cfg)

        final_ckpt = run_dir / "option_policy_final.pt"
        exp_sha = manifest.get("checkpoint_sha256s", {}).get("option_policy_final.pt")
        if not final_ckpt.is_file():
            mismatches.append("missing_option_policy_final.pt")
        elif not _is_valid_sha256(exp_sha):
            mismatches.append("invalid_manifest_final_sha256")
        else:
            disk_sha = sha256(final_ckpt.read_bytes()).hexdigest()
            if disk_sha != str(exp_sha).lower():
                mismatches.append("disk_final_ckpt_sha256_mismatch")

        entry = {
            "target": target,
            "seed": seed,
            "run_dir": str(run_dir),
            "measured_train_transitions": manifest.get("measured_train_transitions"),
            "mismatches": mismatches,
        }
        found[key] = entry
        if mismatches:
            failures.append(entry)

    missing_keys: List[str] = []
    for target in expected_targets:
        for sd in expected_seeds:
            if (str(target), int(sd)) not in found:
                missing_keys.append("{}:metra:{}".format(target, sd))

    return {
        "baseline_exp_dir": str(root),
        "passed": bool(not missing_keys and not failures),
        "expected_count": int(len(expected_targets) * len(expected_seeds)),
        "checked_count": int(len(found)),
        "missing_keys": missing_keys,
        "failures": failures,
        "checked_runs": [found[k] for k in sorted(found.keys())],
    }


def _find_final_checkpoint(
    run_dir: Path,
    manifest: Dict[str, Any],
    *,
    require_final: bool = False,
) -> Tuple[Path, Optional[str]]:
    if require_final:
        final_p = run_dir / "option_policy_final.pt"
        if not final_p.is_file():
            raise FileNotFoundError("Required option_policy_final.pt missing in {}".format(run_dir))
        recorded_sha = manifest.get("checkpoint_sha256s", {}).get("option_policy_final.pt")
        latest_sha = manifest.get("latest_checkpoint_sha256")
        if not _is_valid_sha256(recorded_sha):
            raise RuntimeError("Missing/invalid option_policy_final.pt SHA-256 in {}".format(run_dir))
        if _is_valid_sha256(latest_sha) and str(latest_sha).lower() != str(recorded_sha).lower():
            raise RuntimeError("latest_checkpoint_sha256 != option_policy_final.pt SHA-256 in {}".format(run_dir))
        return final_p, str(recorded_sha).lower()

    latest_name = manifest.get("latest_checkpoint_file")
    if latest_name:
        cand = run_dir / latest_name
        if cand.is_file():
            return cand, manifest.get("latest_checkpoint_sha256")
    final_p = run_dir / "option_policy_final.pt"
    if final_p.is_file():
        return final_p, manifest.get("checkpoint_sha256s", {}).get("option_policy_final.pt")
    pts = sorted(
        run_dir.glob("option_policy*.pt"),
        key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or "0"),
    )
    if not pts:
        raise FileNotFoundError("No option_policy*.pt found in {}".format(run_dir))
    return pts[-1], manifest.get("checkpoint_sha256s", {}).get(pts[-1].name)


def summarize_sweep(
    exp_group_dir: Path,
    *,
    baseline_exp_dir: Optional[Path] = None,
    guided_mode: str = "dino_additive",
    expected_targets: Sequence[str] = DEFAULT_EXPECTED_TARGETS,
    expected_modes: Optional[Sequence[str]] = None,
    expected_seeds: Sequence[int] = DEFAULT_EXPECTED_SEEDS,
    expected_dim_option: int = DEFAULT_DIM_OPTION,
    expected_steps: int = DEFAULT_STEPS,
    expected_num_skills: int = DEFAULT_NUM_SKILLS,
    expected_skill_seed: int = DEFAULT_SKILL_SEED,
    expected_reset_seeds: Sequence[int] = DEFAULT_RESET_SEEDS,
    expected_action_repeat: int = DEFAULT_ACTION_REPEAT,
    expected_framediff_sha256: Optional[str] = None,
    expected_dino_sha256: Optional[str] = None,
    expected_dino_backbone_sha256: Optional[str] = None,
    expected_vjepa_head_sha256: Optional[str] = None,
    expected_vjepa_model_sha256: Optional[str] = None,
    expected_vjepa_pooling: Optional[str] = None,
    expected_vjepa_anchor_stride_by_target: Optional[Dict[str, int]] = None,
    expected_behavior_ratio: Optional[float] = None,
    expected_behavior_ratio_momentum: Optional[float] = None,
    expected_behavior_ratio_eps: Optional[float] = None,
    expected_behavior_ratio_max_lambda: Optional[float] = None,
    expected_behavior_scaling_mode: Optional[str] = None,
    expected_ready_bundle_sha256: Optional[str] = None,
    local_baseline_targets: Optional[Sequence[str]] = None,
    expected_behavior_lambda: Optional[float] = None,
    expected_transitions: Optional[int] = None,
    expected_training_config: Optional[Dict[str, Any]] = None,
    require_on_disk_final_ckpt: Optional[bool] = None,
    require_normalize_obs: bool = False,
    expected_obs_normalizer_sha256_by_embodiment: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Pair vanilla METRA vs guided runs against the predeclared matrix & protocol.

    When `baseline_exp_dir` is provided (two-directory strict comparison path), selects
    only `metra` runs from `baseline_exp_dir` and only `guided_mode` runs from
    `exp_group_dir` BEFORE parsing target/seed or validating evaluations, checks training
    config parity and contradiction-free metadata across both cohorts, verifies on-disk
    `option_policy_final.pt` SHA-256 digests, checks exact rollout cardinality, and enforces
    uniform pinned scorer SHA-256 and fixed behavior_lambda.

    When `local_baseline_targets` is additionally provided (e.g. `("walker",)` for the
    3-target DINOv2 sweep), `metra` baselines for those targets must reside in `exp_group_dir`
    while all other targets' `metra` baselines must reside in `baseline_exp_dir` (rejecting
    wrong-root and cross-root duplicate baselines).
    """
    root = Path(exp_group_dir)
    two_dir_mode = baseline_exp_dir is not None
    local_bl_set = set(str(t) for t in (local_baseline_targets or ()))
    exp_modes_tuple = (
        tuple(expected_modes)
        if expected_modes is not None
        else ("metra", str(guided_mode))
    )
    strict_disk_ckpt = (
        bool(require_on_disk_final_ckpt)
        if require_on_disk_final_ckpt is not None
        else bool(two_dir_mode)
    )

    by_key: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    duplicate_keys: List[str] = []
    invalid_runs: List[Dict[str, Any]] = []

    pinned_fd_sha: Optional[str] = None
    pinned_dino_sha: Optional[str] = None
    pinned_dino_bb_sha: Optional[str] = None
    pinned_vjepa_head_sha: Optional[str] = None
    pinned_vjepa_model_sha: Optional[str] = None
    pinned_rb_sha: Optional[str] = None
    pinned_lambda: Optional[float] = None
    if two_dir_mode and str(guided_mode) == "framediff_additive":
        if not _is_valid_sha256(expected_framediff_sha256):
            invalid_runs.append(
                {
                    "run_dir": str(root),
                    "reason": "missing_or_malformed_expected_framediff_sha256",
                }
            )
        else:
            pinned_fd_sha = str(expected_framediff_sha256).strip().lower()
        if not _is_finite_float(expected_behavior_lambda) or float(expected_behavior_lambda) <= 0.0:
            invalid_runs.append(
                {"run_dir": str(root), "reason": "missing_or_invalid_expected_behavior_lambda"}
            )
        else:
            pinned_lambda = float(expected_behavior_lambda)
    elif expected_framediff_sha256 is not None:
        if not _is_valid_sha256(expected_framediff_sha256):
            invalid_runs.append(
                {
                    "run_dir": str(root),
                    "reason": "malformed_expected_framediff_sha256",
                }
            )
        else:
            pinned_fd_sha = str(expected_framediff_sha256).strip().lower()

    if two_dir_mode and str(guided_mode) == "dino_additive":
        if not _is_valid_sha256(expected_dino_sha256):
            invalid_runs.append(
                {"run_dir": str(root), "reason": "missing_or_malformed_expected_dino_sha256"}
            )
        else:
            pinned_dino_sha = str(expected_dino_sha256).strip().lower()
        if not _is_valid_sha256(expected_dino_backbone_sha256):
            invalid_runs.append(
                {
                    "run_dir": str(root),
                    "reason": "missing_or_malformed_expected_dino_backbone_sha256",
                }
            )
        else:
            pinned_dino_bb_sha = str(expected_dino_backbone_sha256).strip().lower()
        if not _is_finite_float(expected_behavior_lambda) or float(expected_behavior_lambda) <= 0.0:
            invalid_runs.append(
                {"run_dir": str(root), "reason": "missing_or_invalid_expected_behavior_lambda"}
            )
        else:
            pinned_lambda = float(expected_behavior_lambda)
        if not _is_valid_sha256(expected_ready_bundle_sha256):
            invalid_runs.append(
                {"run_dir": str(root), "reason": "missing_or_malformed_expected_ready_bundle_sha256"}
            )
        else:
            pinned_rb_sha = str(expected_ready_bundle_sha256).strip().lower()
    else:
        if expected_dino_sha256 is not None:
            if not _is_valid_sha256(expected_dino_sha256):
                invalid_runs.append(
                    {"run_dir": str(root), "reason": "malformed_expected_dino_sha256"}
                )
            else:
                pinned_dino_sha = str(expected_dino_sha256).strip().lower()
        if expected_dino_backbone_sha256 is not None:
            if not _is_valid_sha256(expected_dino_backbone_sha256):
                invalid_runs.append(
                    {"run_dir": str(root), "reason": "malformed_expected_dino_backbone_sha256"}
                )
            else:
                pinned_dino_bb_sha = str(expected_dino_backbone_sha256).strip().lower()

    if expected_ready_bundle_sha256 is not None and str(expected_ready_bundle_sha256).strip():
        if not _is_valid_sha256(expected_ready_bundle_sha256):
            invalid_runs.append(
                {"run_dir": str(root), "reason": "malformed_expected_ready_bundle_sha256"}
            )
        else:
            pinned_rb_sha = str(expected_ready_bundle_sha256).strip().lower()

    if expected_vjepa_pooling is not None and expected_vjepa_pooling not in VJEPA_POOLINGS:
        invalid_runs.append(
            {"run_dir": str(root), "reason": "invalid_expected_vjepa_pooling"}
        )
    if expected_vjepa_head_sha256 is not None:
        if not _is_valid_sha256(expected_vjepa_head_sha256):
            invalid_runs.append(
                {"run_dir": str(root), "reason": "malformed_expected_vjepa_head_sha256"}
            )
        else:
            pinned_vjepa_head_sha = str(expected_vjepa_head_sha256).strip().lower()
    if expected_vjepa_model_sha256 is not None:
        if not _is_valid_sha256(expected_vjepa_model_sha256):
            invalid_runs.append(
                {"run_dir": str(root), "reason": "malformed_expected_vjepa_model_sha256"}
            )
        else:
            pinned_vjepa_model_sha = str(expected_vjepa_model_sha256).strip().lower()
    if expected_vjepa_anchor_stride_by_target is not None:
        if not isinstance(expected_vjepa_anchor_stride_by_target, dict):
            invalid_runs.append(
                {"run_dir": str(root), "reason": "invalid_expected_vjepa_anchor_stride_map"}
            )
            expected_vjepa_anchor_stride_by_target = {}
        valid_stride_map: Dict[str, int] = {}
        for stride_target, stride_value in expected_vjepa_anchor_stride_by_target.items():
            if isinstance(stride_value, bool) or not isinstance(stride_value, int) or stride_value < 1:
                invalid_runs.append(
                    {
                        "run_dir": str(root),
                        "reason": "invalid_expected_vjepa_anchor_stride",
                        "target": str(stride_target),
                    }
                )
            else:
                valid_stride_map[str(stride_target)] = stride_value
        expected_vjepa_anchor_stride_by_target = valid_stride_map
    for field, expected_value in (
        ("expected_behavior_ratio", expected_behavior_ratio),
        ("expected_behavior_ratio_momentum", expected_behavior_ratio_momentum),
        ("expected_behavior_ratio_eps", expected_behavior_ratio_eps),
        ("expected_behavior_ratio_max_lambda", expected_behavior_ratio_max_lambda),
    ):
        if expected_value is not None and not _is_finite_float(expected_value):
            invalid_runs.append({"run_dir": str(root), "reason": "invalid_{}".format(field)})
    if (
        _is_finite_float(expected_behavior_ratio)
        and float(expected_behavior_ratio) <= 0.0
    ):
        invalid_runs.append({"run_dir": str(root), "reason": "invalid_expected_behavior_ratio"})
    if _is_finite_float(expected_behavior_ratio_momentum) and not (
        1e-6 <= float(expected_behavior_ratio_momentum) <= 1.0
    ):
        invalid_runs.append(
            {"run_dir": str(root), "reason": "invalid_expected_behavior_ratio_momentum"}
        )
    if _is_finite_float(expected_behavior_ratio_eps) and float(expected_behavior_ratio_eps) <= 0.0:
        invalid_runs.append(
            {"run_dir": str(root), "reason": "invalid_expected_behavior_ratio_eps"}
        )
    if (
        _is_finite_float(expected_behavior_ratio_max_lambda)
        and float(expected_behavior_ratio_max_lambda) <= 0.0
    ):
        invalid_runs.append(
            {"run_dir": str(root), "reason": "invalid_expected_behavior_ratio_max_lambda"}
        )

    if pinned_lambda is None and expected_behavior_lambda is not None:
        if _is_finite_float(expected_behavior_lambda) and float(expected_behavior_lambda) > 0.0:
            pinned_lambda = float(expected_behavior_lambda)

    pinned_obs_norm_sha_map: Dict[str, str] = {}
    if require_normalize_obs:
        if expected_obs_normalizer_sha256_by_embodiment is None:
            for req_target in expected_targets:
                pinned_obs_norm_sha_map[str(req_target)] = read_companion_sha256(
                    default_preset_path(str(req_target), preset_dir=DEFAULT_PRESET_DIR)
                )
        elif not isinstance(expected_obs_normalizer_sha256_by_embodiment, dict):
            invalid_runs.append(
                {
                    "run_dir": str(root),
                    "reason": "invalid_expected_obs_normalizer_sha256_map",
                }
            )
        else:
            for norm_emb, norm_sha in expected_obs_normalizer_sha256_by_embodiment.items():
                cleaned_norm_sha = str(norm_sha).strip().lower()
                if not _is_valid_sha256(cleaned_norm_sha):
                    invalid_runs.append(
                        {
                            "run_dir": str(root),
                            "reason": "malformed_expected_obs_normalizer_sha256",
                            "target": str(norm_emb),
                        }
                    )
                else:
                    pinned_obs_norm_sha_map[str(norm_emb)] = cleaned_norm_sha
            for req_target in expected_targets:
                if str(req_target) not in pinned_obs_norm_sha_map:
                    invalid_runs.append(
                        {
                            "run_dir": str(root),
                            "reason": "missing_expected_obs_normalizer_sha256",
                            "target": str(req_target),
                        }
                    )
    elif expected_obs_normalizer_sha256_by_embodiment is not None:
        if not isinstance(expected_obs_normalizer_sha256_by_embodiment, dict):
            invalid_runs.append(
                {
                    "run_dir": str(root),
                    "reason": "invalid_expected_obs_normalizer_sha256_map",
                }
            )
        else:
            for norm_emb, norm_sha in expected_obs_normalizer_sha256_by_embodiment.items():
                cleaned_norm_sha = str(norm_sha).strip().lower()
                if not _is_valid_sha256(cleaned_norm_sha):
                    invalid_runs.append(
                        {
                            "run_dir": str(root),
                            "reason": "malformed_expected_obs_normalizer_sha256",
                            "target": str(norm_emb),
                        }
                    )
                else:
                    pinned_obs_norm_sha_map[str(norm_emb)] = cleaned_norm_sha

    # Each entry: (scan_dir, allowed_modes_or_None, root_kind)
    scan_plan: List[Tuple[Path, Optional[Tuple[str, ...]], str]]
    if two_dir_mode:
        if local_bl_set:
            scan_plan = [
                (Path(baseline_exp_dir), ("metra",), "baseline"),
                (root, (str(guided_mode), "metra"), "guided"),
            ]
        else:
            scan_plan = [
                (Path(baseline_exp_dir), ("metra",), "baseline"),
                (root, (str(guided_mode),), "guided"),
            ]
    else:
        scan_plan = [(root, None, "single")]

    expected_rollout_count = int(expected_num_skills) * len(expected_reset_seeds)

    for scan_dir, allowed_modes, root_kind in scan_plan:
        for manifest_path in sorted(scan_dir.glob("*/run_manifest.json")):
            run_dir = manifest_path.parent
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                invalid_runs.append(
                    {"run_dir": str(run_dir), "reason": "invalid_manifest:{}".format(exc)}
                )
                continue
            if not isinstance(manifest, dict):
                invalid_runs.append({"run_dir": str(run_dir), "reason": "manifest_must_be_object"})
                continue
            mode = str(manifest.get("guidance_mode", ""))

            # In two-directory mode, filter strictly by mode BEFORE parsing target/seed or validating
            if allowed_modes is not None and mode not in allowed_modes:
                continue
            if (
                not two_dir_mode
                and str(guided_mode) == "vjepa_additive"
                and expected_modes is not None
                and mode not in exp_modes_tuple
            ):
                continue

            # A single V-JEPA pooling summary audits only its selected cohort. Other pooling
            # cohorts remain available to the 12-run wrapper, which invokes this twice.
            if (
                mode == "vjepa_additive"
                and expected_vjepa_pooling in VJEPA_POOLINGS
                and manifest.get("vjepa_pooling") != expected_vjepa_pooling
            ):
                continue

            if "embodiment" not in manifest or "seed" not in manifest:
                invalid_runs.append(
                    {"run_dir": str(run_dir), "reason": "missing_embodiment_or_seed"}
                )
                continue
            target = str(manifest["embodiment"])
            raw_seed = manifest["seed"]
            if mode == "vjepa_additive" and (
                isinstance(raw_seed, bool) or not isinstance(raw_seed, int)
            ):
                invalid_runs.append(
                    {
                        "run_dir": str(run_dir),
                        "reason": "vjepa_seed_must_be_json_integer",
                    }
                )
                continue
            seed = int(raw_seed)

            # Enforce strict root ownership for mixed-source baselines
            if two_dir_mode and local_bl_set and mode == "metra":
                if root_kind == "baseline" and target in local_bl_set:
                    invalid_runs.append(
                        {
                            "run_dir": str(run_dir),
                            "key": [target, mode, seed],
                            "reason": "wrong_root_baseline_local_target_in_baseline_dir",
                        }
                    )
                    continue
                if root_kind == "guided" and target not in local_bl_set:
                    invalid_runs.append(
                        {
                            "run_dir": str(run_dir),
                            "key": [target, mode, seed],
                            "reason": "wrong_root_baseline_historical_target_in_guided_dir",
                        }
                    )
                    continue

            eval_path = run_dir / "behavior_eval.json"
            if not eval_path.is_file():
                invalid_runs.append(
                    {"run_dir": str(run_dir), "key": [target, mode, seed], "reason": "missing_behavior_eval"}
                )
                continue
            try:
                ev = json.loads(eval_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                invalid_runs.append(
                    {
                        "run_dir": str(run_dir),
                        "key": [target, mode, seed],
                        "reason": "invalid_behavior_eval:{}".format(exc),
                    }
                )
                continue
            if not isinstance(ev, dict):
                invalid_runs.append(
                    {
                        "run_dir": str(run_dir),
                        "key": [target, mode, seed],
                        "reason": "behavior_eval_must_be_object",
                    }
                )
                continue
            key = (target, mode, seed)

            # Verify protocol & final checkpoint digest binding
            reasons = []
            if expected_training_config is not None:
                reasons.extend(
                    _check_run_training_config(
                        run_dir,
                        manifest,
                        expected_training_config,
                        strict_int=(mode == "vjepa_additive"),
                    )
                )
            if ev.get("protocol_version") != EVAL_PROTOCOL_VERSION:
                reasons.append("protocol_version_mismatch")
            if ev.get("target_name") != target:
                reasons.append("target_name_mismatch")
            if _parse_strict_int(ev.get("dim_option")) != int(expected_dim_option):
                reasons.append("eval_dim_option_mismatch")
            if _parse_strict_int(manifest.get("dim_option")) != int(expected_dim_option):
                reasons.append("manifest_dim_option_mismatch")
            if _parse_strict_int(ev.get("steps")) != int(expected_steps):
                reasons.append("steps_mismatch")
            if _parse_strict_int(ev.get("num_skills")) != int(expected_num_skills):
                reasons.append("num_skills_mismatch")
            if _parse_strict_int(ev.get("skill_seed")) != int(expected_skill_seed):
                reasons.append("skill_seed_mismatch")
            raw_reset_seeds = ev.get("reset_seeds")
            if not isinstance(raw_reset_seeds, list) or raw_reset_seeds != [
                int(s) for s in expected_reset_seeds
            ]:
                reasons.append("reset_seeds_mismatch")
            if _parse_strict_int(ev.get("action_repeat")) != int(expected_action_repeat):
                reasons.append("action_repeat_mismatch")
            if two_dir_mode or (strict_disk_ckpt and mode == "vjepa_additive"):
                if _parse_strict_int(ev.get("num_rollouts")) != expected_rollout_count:
                    reasons.append("num_rollouts_mismatch")
                for mkey in REQUIRED_FINITE_EVAL_METRICS:
                    if not _is_finite_float(ev.get(mkey)):
                        reasons.append("non_finite_{}".format(mkey))

            expected_ckpt_sha = manifest.get("latest_checkpoint_sha256")
            if two_dir_mode:
                if not _is_valid_sha256(expected_ckpt_sha) or ev.get("checkpoint_sha256") != expected_ckpt_sha:
                    reasons.append("checkpoint_sha256_mismatch")
            else:
                if not expected_ckpt_sha or ev.get("checkpoint_sha256") != expected_ckpt_sha:
                    reasons.append("checkpoint_sha256_mismatch")

            if strict_disk_ckpt:
                final_ckpt = run_dir / "option_policy_final.pt"
                ckpt_map = manifest.get("checkpoint_sha256s")
                recorded_final = (
                    ckpt_map.get("option_policy_final.pt") if isinstance(ckpt_map, dict) else None
                )
                if not final_ckpt.is_file():
                    reasons.append("missing_option_policy_final.pt")
                elif not _is_valid_sha256(recorded_final):
                    reasons.append("missing_recorded_final_sha256")
                else:
                    disk_sha = sha256(final_ckpt.read_bytes()).hexdigest()
                    if disk_sha != str(recorded_final).lower() or disk_sha != str(ev.get("checkpoint_sha256", "")).lower():
                        reasons.append("on_disk_final_checkpoint_sha256_mismatch")

            if expected_transitions is not None:
                if _parse_strict_int(manifest.get("measured_train_transitions")) != int(expected_transitions):
                    reasons.append("measured_train_transitions_mismatch")

            if require_normalize_obs:
                if manifest.get("normalize_obs") is not True or ev.get("normalize_obs") is not True:
                    reasons.append("normalize_obs_not_enabled")
                if manifest.get("normalizer_type") != "preset":
                    reasons.append("normalizer_type_mismatch")
                m_norm_sha = str(manifest.get("obs_normalizer_sha256", "")).strip().lower()
                ev_norm_sha = str(ev.get("obs_normalizer_sha256", "")).strip().lower()
                if not _is_valid_sha256(m_norm_sha):
                    reasons.append("missing_obs_normalizer_sha256")
                elif ev_norm_sha != m_norm_sha:
                    reasons.append("obs_normalizer_sha256_mismatch")
                elif target in pinned_obs_norm_sha_map and m_norm_sha != pinned_obs_norm_sha_map[target]:
                    reasons.append("obs_normalizer_sha256_not_pinned_expected")

            if mode == "framediff_additive":
                if manifest.get("digest_pinned") is not True:
                    reasons.append("framediff_digest_not_pinned")
                m_fd_sha = str(manifest.get("framediff_scorer_sha256", "")).strip().lower()
                if not _is_valid_sha256(m_fd_sha):
                    reasons.append("missing_manifest_framediff_sha256")
                elif pinned_fd_sha is not None and m_fd_sha != pinned_fd_sha:
                    reasons.append("framediff_scorer_sha256_mismatch")
                if pinned_lambda is not None:
                    m_lam = manifest.get("behavior_lambda")
                    if not _is_finite_float(m_lam) or not math.isclose(
                        float(m_lam), pinned_lambda, rel_tol=1e-6, abs_tol=1e-12
                    ):
                        reasons.append("behavior_lambda_mismatch")

            if mode == "dino_additive":
                if not bool(manifest.get("digest_pinned", False)):
                    reasons.append("dino_digest_not_pinned")
                m_d_sha = str(manifest.get("dino_scorer_sha256", "")).strip().lower()
                if not _is_valid_sha256(m_d_sha):
                    reasons.append("missing_manifest_dino_sha256")
                elif pinned_dino_sha is not None and m_d_sha != pinned_dino_sha:
                    reasons.append("dino_scorer_sha256_mismatch")
                m_bb_sha = str(manifest.get("dino_backbone_sha256", "")).strip().lower()
                if not _is_valid_sha256(m_bb_sha):
                    reasons.append("missing_manifest_dino_backbone_sha256")
                elif pinned_dino_bb_sha is not None and m_bb_sha != pinned_dino_bb_sha:
                    reasons.append("dino_backbone_sha256_mismatch")
                if pinned_rb_sha is not None:
                    m_rb_sha = str(manifest.get("ready_bundle_sha256", "")).strip().lower()
                    if m_rb_sha != pinned_rb_sha:
                        reasons.append("ready_bundle_sha256_mismatch")
                if pinned_lambda is not None:
                    m_lam = manifest.get("behavior_lambda")
                    if not _is_finite_float(m_lam) or "{:.8f}".format(float(m_lam)) != "{:.8f}".format(pinned_lambda):
                        reasons.append("behavior_lambda_mismatch")
                if two_dir_mode:
                    try:
                        validate_dino_execution_env(
                            manifest.get("execution_env"),
                            expected_dino_batch_size=256,
                            label="dino_run",
                        )
                    except DinoScorerIntegrityError as exc:
                        reasons.append("execution_env_invalid:{}".format(exc))
            elif mode == "vjepa_additive":
                if manifest.get("digest_pinned") is not True:
                    reasons.append("vjepa_digest_not_pinned")

                req_scaling_mode = (
                    expected_behavior_scaling_mode
                    if expected_behavior_scaling_mode is not None
                    else ("ratio_ema_std" if expected_behavior_ratio is not None else None)
                )
                if req_scaling_mode is not None and manifest.get("behavior_scaling_mode") != req_scaling_mode:
                    reasons.append("behavior_scaling_mode_mismatch")
                req_vjepa_lambda = (
                    expected_behavior_lambda
                    if expected_behavior_lambda is not None
                    else (0.0 if req_scaling_mode == "ratio_ema_std" else None)
                )
                if req_vjepa_lambda is not None:
                    m_vjepa_lam = manifest.get("behavior_lambda")
                    if not _is_finite_float(m_vjepa_lam) or not math.isclose(
                        float(m_vjepa_lam),
                        float(req_vjepa_lambda),
                        rel_tol=1e-6,
                        abs_tol=1e-12,
                    ):
                        reasons.append("behavior_lambda_mismatch")

                m_vjepa_head_sha = str(manifest.get("vjepa_head_sha256", "")).strip().lower()
                if not _is_valid_sha256(m_vjepa_head_sha):
                    reasons.append("missing_manifest_vjepa_head_sha256")
                elif pinned_vjepa_head_sha is None:
                    pinned_vjepa_head_sha = m_vjepa_head_sha
                elif m_vjepa_head_sha != pinned_vjepa_head_sha:
                    reasons.append("vjepa_head_sha256_mismatch")

                m_vjepa_model_sha = str(manifest.get("vjepa_model_sha256", "")).strip().lower()
                if not _is_valid_sha256(m_vjepa_model_sha):
                    reasons.append("missing_manifest_vjepa_model_sha256")
                elif pinned_vjepa_model_sha is None:
                    pinned_vjepa_model_sha = m_vjepa_model_sha
                elif m_vjepa_model_sha != pinned_vjepa_model_sha:
                    reasons.append("vjepa_model_sha256_mismatch")

                pooling = manifest.get("vjepa_pooling")
                if pooling not in VJEPA_POOLINGS:
                    reasons.append("invalid_manifest_vjepa_pooling")
                elif expected_vjepa_pooling is not None and pooling != expected_vjepa_pooling:
                    reasons.append("vjepa_pooling_mismatch")
                if manifest.get("preference_source") != "vjepa2_{}_quad_nominal_8clips".format(pooling):
                    reasons.append("vjepa_preference_source_mismatch")

                stride = manifest.get("vjepa_anchor_stride")
                if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
                    reasons.append("invalid_manifest_vjepa_anchor_stride")
                    expected_stride = None
                else:
                    expected_stride = stride
                    if expected_vjepa_anchor_stride_by_target is not None:
                        target_stride = expected_vjepa_anchor_stride_by_target.get(target)
                    else:
                        target_stride = None
                    if target_stride is not None and stride != int(target_stride):
                        reasons.append("vjepa_anchor_stride_mismatch")

                top_batch_size = manifest.get("vjepa_batch_size")
                if isinstance(top_batch_size, bool) or not isinstance(top_batch_size, int) or top_batch_size < 1:
                    reasons.append("invalid_manifest_vjepa_batch_size")
                internal_batch_size = manifest.get("vjepa_internal_batch_size")
                if (
                    isinstance(internal_batch_size, bool)
                    or not isinstance(internal_batch_size, int)
                    or internal_batch_size < 1
                ):
                    reasons.append("invalid_manifest_vjepa_internal_batch_size")
                checkpoint_path = manifest.get("vjepa_checkpoint_path")
                if not isinstance(checkpoint_path, str) or not checkpoint_path.strip():
                    reasons.append("missing_manifest_vjepa_checkpoint_path")
                if manifest.get("replay_has_rgb") is not False:
                    reasons.append("manifest_replay_has_rgb")

                measured_clips = manifest.get("measured_vjepa_anchor_clips")
                if (
                    isinstance(measured_clips, bool)
                    or not isinstance(measured_clips, int)
                    or measured_clips < 0
                ):
                    reasons.append("invalid_measured_vjepa_anchor_clips")

                for field, expected_value, reason in (
                    ("behavior_ratio", expected_behavior_ratio, "behavior_ratio_mismatch"),
                    (
                        "behavior_ratio_momentum",
                        expected_behavior_ratio_momentum,
                        "behavior_ratio_momentum_mismatch",
                    ),
                    ("behavior_ratio_eps", expected_behavior_ratio_eps, "behavior_ratio_eps_mismatch"),
                    (
                        "behavior_ratio_max_lambda",
                        expected_behavior_ratio_max_lambda,
                        "behavior_ratio_max_lambda_mismatch",
                    ),
                ):
                    if _is_finite_float(expected_value):
                        manifest_value = manifest.get(field)
                        if not _is_finite_float(manifest_value) or not math.isclose(
                            float(manifest_value),
                            float(expected_value),
                            rel_tol=1e-6,
                            abs_tol=1e-12,
                        ):
                            reasons.append(reason)

                try:
                    from hierarchical_dodont.vjepa_scorer import (
                        VJEPAScorerIntegrityError,
                        validate_vjepa_execution_env,
                    )

                    validate_vjepa_execution_env(
                        manifest.get("execution_env"),
                        expected_vjepa_batch_size=(
                            top_batch_size
                            if isinstance(top_batch_size, int)
                            and not isinstance(top_batch_size, bool)
                            and top_batch_size >= 1
                            else None
                        ),
                        expected_vjepa_pooling=(
                            pooling if pooling in VJEPA_POOLINGS else None
                        ),
                        expected_vjepa_anchor_stride=expected_stride,
                        label="vjepa_run",
                    )
                except (VJEPAScorerIntegrityError, ValueError, TypeError) as exc:
                    reasons.append("execution_env_invalid:{}".format(exc))
            elif two_dir_mode and root_kind == "guided" and mode == "metra":
                # New local baselines in the Stage 3 DINO sweep must also satisfy the execution contract
                try:
                    validate_dino_execution_env(
                        manifest.get("execution_env"),
                        expected_dino_batch_size=None,
                        label="local_baseline_run",
                    )
                except DinoScorerIntegrityError as exc:
                    reasons.append("execution_env_invalid:{}".format(exc))

            if reasons:
                invalid_runs.append({"run_dir": str(run_dir), "key": list(key), "reasons": reasons})
                continue

            if key in by_key:
                duplicate_keys.append("{}:{}:{}".format(target, mode, seed))
                continue

            by_key[key] = {"manifest": manifest, "eval": ev, "run_dir": str(run_dir)}

    exp_targets = [str(t) for t in expected_targets]
    exp_modes = [str(m) for m in exp_modes_tuple]
    exp_seeds = [int(s) for s in expected_seeds]

    per_target: Dict[str, Any] = {}
    all_pass = bool(exp_targets) and not duplicate_keys and not invalid_runs
    missing_cells: List[str] = []

    for target in exp_targets:
        target_missing: List[str] = []
        for mode in exp_modes:
            for sd in exp_seeds:
                if (target, mode, sd) not in by_key:
                    cell = "{}:{}:{}".format(target, mode, sd)
                    target_missing.append(cell)
                    missing_cells.append(cell)

        paired_seeds = [
            sd
            for sd in exp_seeds
            if (target, "metra", sd) in by_key and (target, str(guided_mode), sd) in by_key
        ]

        paired_rows = []
        for sd in paired_seeds:
            m_ev = by_key[(target, "metra", sd)]["eval"]
            g_ev = by_key[(target, str(guided_mode), sd)]["eval"]
            paired_rows.append(
                {
                    "seed": sd,
                    "metra_primary": m_ev["primary_locomotion_mean"],
                    "guided_primary": g_ev["primary_locomotion_mean"],
                    "delta_primary": g_ev["primary_locomotion_mean"] - m_ev["primary_locomotion_mean"],
                    "metra_upright_final_half": m_ev["upright_final_half_frac"],
                    "guided_upright_final_half": g_ev["upright_final_half_frac"],
                    "metra_spread": m_ev["endpoint_spread_median"],
                    "guided_spread": g_ev["endpoint_spread_median"],
                }
            )

        complete = len(target_missing) == 0 and not any(
            d.startswith(target + ":") for d in duplicate_keys
        )
        if paired_rows:
            metra_primary_mean = float(np.mean([r["metra_primary"] for r in paired_rows]))
            guided_primary_mean = float(np.mean([r["guided_primary"] for r in paired_rows]))
            delta_primary_mean = guided_primary_mean - metra_primary_mean
            n_pos = int(sum(1 for r in paired_rows if r["delta_primary"] > 0.0))
            min_pos_needed = int(math.ceil(2.0 * len(paired_rows) / 3.0))
            metra_spread_mean = float(np.mean([r["metra_spread"] for r in paired_rows]))
            guided_spread_mean = float(np.mean([r["guided_spread"] for r in paired_rows]))
            if metra_spread_mean < 1e-4:
                spread_retention: Any = "uninformative"
                spread_ok = False
            else:
                spread_retention = float(guided_spread_mean / metra_spread_mean)
                spread_ok = bool(spread_retention >= 0.70)
            target_pass = bool(
                complete
                and len(paired_rows) == len(exp_seeds)
                and delta_primary_mean >= 0.05
                and n_pos >= min_pos_needed
                and spread_ok
            )
        elif str(guided_mode) == "vjepa_additive" and "metra" not in exp_modes:
            guided_rows = [
                by_key[(target, str(guided_mode), sd)]["eval"]
                for sd in exp_seeds
                if (target, str(guided_mode), sd) in by_key
            ]
            metra_primary_mean = None
            guided_primary_mean = (
                float(np.mean([ev["primary_locomotion_mean"] for ev in guided_rows]))
                if guided_rows
                else None
            )
            delta_primary_mean = None
            n_pos = 0
            metra_spread_mean = None
            guided_spread_mean = (
                float(np.mean([ev["endpoint_spread_median"] for ev in guided_rows]))
                if guided_rows
                else None
            )
            spread_retention = None
            target_pass = False
        else:
            metra_primary_mean = float("nan")
            guided_primary_mean = float("nan")
            delta_primary_mean = float("nan")
            n_pos = 0
            metra_spread_mean = float("nan")
            guided_spread_mean = float("nan")
            spread_retention = "missing"
            target_pass = False

        if not target_pass:
            all_pass = False

        per_target[target] = {
            "complete": complete,
            "missing_cells": target_missing,
            "n_paired_seeds": len(paired_rows),
            "metra_primary_mean": metra_primary_mean,
            "guided_primary_mean": guided_primary_mean,
            "delta_primary_mean": delta_primary_mean,
            "n_positive_seeds": n_pos,
            "metra_spread_mean": metra_spread_mean,
            "guided_spread_mean": guided_spread_mean,
            "endpoint_spread_retention": spread_retention,
            "criterion_met": target_pass,
            "paired_seeds": paired_rows,
        }

    result: Dict[str, Any] = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "exp_group_dir": str(root),
        "guided_mode": str(guided_mode),
        "matrix_complete": bool(not missing_cells and not duplicate_keys and not invalid_runs),
        "missing_cells": missing_cells,
        "duplicate_keys": duplicate_keys,
        "invalid_runs": invalid_runs,
        "all_targets_met_criterion": bool(all_pass),
        "per_target": per_target,
    }
    if two_dir_mode:
        result["baseline_exp_dir"] = str(Path(baseline_exp_dir))
    if pinned_fd_sha is not None:
        result["expected_framediff_sha256"] = pinned_fd_sha
    if pinned_dino_sha is not None:
        result["expected_dino_sha256"] = pinned_dino_sha
    if pinned_dino_bb_sha is not None:
        result["expected_dino_backbone_sha256"] = pinned_dino_bb_sha
    if pinned_vjepa_head_sha is not None:
        result["expected_vjepa_head_sha256"] = pinned_vjepa_head_sha
    if pinned_vjepa_model_sha is not None:
        result["expected_vjepa_model_sha256"] = pinned_vjepa_model_sha
    if expected_vjepa_pooling is not None:
        result["expected_vjepa_pooling"] = expected_vjepa_pooling
    if pinned_rb_sha is not None:
        result["expected_ready_bundle_sha256"] = pinned_rb_sha
    return result


def summarize_vjepa_12run_sweep(
    exp_group_dir: Path,
    *,
    expected_vjepa_head_sha256: Optional[str] = None,
    expected_vjepa_model_sha256: Optional[str] = None,
    expected_vjepa_anchor_stride_by_target: Optional[Dict[str, int]] = None,
    expected_behavior_scaling_mode: str = "ratio_ema_std",
    expected_behavior_lambda: float = 0.0,
    expected_behavior_ratio: Optional[float] = 0.25,
    expected_behavior_ratio_momentum: Optional[float] = 0.005,
    expected_behavior_ratio_eps: Optional[float] = 1e-4,
    expected_behavior_ratio_max_lambda: Optional[float] = 10.0,
    expected_steps: int = DEFAULT_STEPS,
    expected_num_skills: int = DEFAULT_NUM_SKILLS,
    expected_skill_seed: int = DEFAULT_SKILL_SEED,
    expected_reset_seeds: Sequence[int] = DEFAULT_RESET_SEEDS,
    expected_action_repeat: int = DEFAULT_ACTION_REPEAT,
    expected_transitions: Optional[int] = 2000000,
    expected_training_config: Optional[Dict[str, Any]] = None,
    require_normalize_obs: bool = True,
    expected_obs_normalizer_sha256_by_embodiment: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Audit all target, pooling, and seed cells in the pinned 12-run normalized 2M V-JEPA sweep."""
    root = Path(exp_group_dir)
    if not root.is_dir():
        raise FileNotFoundError("Experiment group directory not found: {}".format(root))

    targets = DEFAULT_EXPECTED_TARGETS
    seeds = DEFAULT_EXPECTED_SEEDS
    resolved_training_config = dict(
        LOCKED_VJEPA_2M_NORM_CONFIG
        if expected_training_config is None
        else expected_training_config
    )
    if expected_transitions is not None and "measured_train_transitions" not in resolved_training_config:
        resolved_training_config["measured_train_transitions"] = int(expected_transitions)

    pinned_obs_norm_sha_map: Dict[str, str] = {}
    if require_normalize_obs:
        if expected_obs_normalizer_sha256_by_embodiment is None:
            for req_target in targets:
                pinned_obs_norm_sha_map[req_target] = read_companion_sha256(
                    default_preset_path(req_target, preset_dir=DEFAULT_PRESET_DIR)
                )
        else:
            for k, v in expected_obs_normalizer_sha256_by_embodiment.items():
                cleaned = str(v).strip().lower()
                if not _is_valid_sha256(cleaned):
                    raise ValueError(
                        "Invalid expected obs_normalizer SHA-256 for {!r}: {!r}".format(k, v)
                    )
                pinned_obs_norm_sha_map[str(k)] = cleaned
            missing_norm_pins = [t for t in targets if t not in pinned_obs_norm_sha_map]
            if missing_norm_pins:
                raise ValueError(
                    "expected_obs_normalizer_sha256_by_embodiment missing required targets: {}".format(
                        missing_norm_pins
                    )
                )
    elif expected_obs_normalizer_sha256_by_embodiment is not None:
        for k, v in expected_obs_normalizer_sha256_by_embodiment.items():
            cleaned = str(v).strip().lower()
            if not _is_valid_sha256(cleaned):
                raise ValueError(
                    "Invalid expected obs_normalizer SHA-256 for {!r}: {!r}".format(k, v)
                )
            pinned_obs_norm_sha_map[str(k)] = cleaned
    stride_by_target = dict(
        DEFAULT_VJEPA_ANCHOR_STRIDE_BY_TARGET
        if expected_vjepa_anchor_stride_by_target is None
        else expected_vjepa_anchor_stride_by_target
    )
    if any(
        target not in stride_by_target
        or isinstance(stride_by_target[target], bool)
        or not isinstance(stride_by_target[target], int)
        or stride_by_target[target] < 1
        for target in targets
    ):
        raise ValueError("expected_vjepa_anchor_stride_by_target must provide positive integer strides for both targets")
    observed: Dict[Tuple[str, str, int], int] = {}
    duplicate_cells: List[str] = []
    invalid_runs: List[Dict[str, Any]] = []
    pinned_config: Dict[str, Any] = {}
    consistent_fields = (
        "vjepa_head_sha256",
        "vjepa_model_sha256",
        "behavior_ratio",
        "behavior_ratio_momentum",
        "behavior_ratio_eps",
        "behavior_ratio_max_lambda",
    )

    for manifest_path in sorted(root.glob("*/run_manifest.json")):
        run_dir = manifest_path.parent
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            invalid_runs.append({"run_dir": str(run_dir), "reason": "invalid_manifest:{}".format(exc)})
            continue
        if not isinstance(manifest, dict):
            invalid_runs.append({"run_dir": str(run_dir), "reason": "manifest_must_be_object"})
            continue
        if str(manifest.get("guidance_mode", "")) != "vjepa_additive":
            continue

        try:
            target = str(manifest["embodiment"])
            raw_seed = manifest["seed"]
            if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
                raise ValueError("seed must be a JSON integer")
            seed = raw_seed
        except (KeyError, TypeError, ValueError):
            invalid_runs.append({"run_dir": str(run_dir), "reason": "missing_embodiment_or_seed"})
            continue
        pooling = manifest.get("vjepa_pooling")
        if target not in targets:
            invalid_runs.append(
                {"run_dir": str(run_dir), "reason": "unexpected_vjepa_target", "target": target}
            )
        if pooling not in VJEPA_POOLINGS:
            invalid_runs.append(
                {"run_dir": str(run_dir), "reason": "invalid_vjepa_pooling", "pooling": pooling}
            )
        if seed not in seeds:
            invalid_runs.append(
                {"run_dir": str(run_dir), "reason": "unexpected_vjepa_seed", "seed": seed}
            )
        if target in targets and pooling in VJEPA_POOLINGS and seed in seeds:
            cell = (target, str(pooling), seed)
            observed[cell] = observed.get(cell, 0) + 1
            if observed[cell] == 2:
                duplicate_cells.append("{}:{}:{}".format(target, pooling, seed))

        for field in consistent_fields:
            if field not in manifest:
                invalid_runs.append(
                    {"run_dir": str(run_dir), "reason": "missing_manifest_{}".format(field)}
                )
                continue
            value = manifest[field]
            if field.endswith("sha256"):
                if not _is_valid_sha256(value):
                    invalid_runs.append(
                        {"run_dir": str(run_dir), "reason": "invalid_manifest_{}".format(field)}
                    )
                    continue
                value = str(value).strip().lower()
            elif value is not None:
                if not _is_finite_float(value):
                    invalid_runs.append(
                        {"run_dir": str(run_dir), "reason": "invalid_manifest_{}".format(field)}
                    )
                    continue
                value = float(value)
            if field not in pinned_config:
                pinned_config[field] = value
            elif isinstance(value, float) and isinstance(pinned_config[field], float):
                if not math.isclose(value, pinned_config[field], rel_tol=1e-6, abs_tol=1e-12):
                    invalid_runs.append(
                        {"run_dir": str(run_dir), "reason": "inconsistent_{}".format(field)}
                    )
            elif value != pinned_config[field]:
                invalid_runs.append(
                    {"run_dir": str(run_dir), "reason": "inconsistent_{}".format(field)}
                )

        if manifest.get("digest_pinned") is not True:
            invalid_runs.append({"run_dir": str(run_dir), "reason": "vjepa_digest_not_pinned"})
        if manifest.get("behavior_scaling_mode") != expected_behavior_scaling_mode:
            invalid_runs.append(
                {"run_dir": str(run_dir), "reason": "behavior_scaling_mode_mismatch"}
            )
        m_lam = manifest.get("behavior_lambda")
        if not _is_finite_float(m_lam) or not math.isclose(
            float(m_lam),
            float(expected_behavior_lambda),
            rel_tol=1e-6,
            abs_tol=1e-12,
        ):
            invalid_runs.append({"run_dir": str(run_dir), "reason": "behavior_lambda_mismatch"})

        measured_clips = manifest.get("measured_vjepa_anchor_clips")
        if isinstance(measured_clips, bool) or not isinstance(measured_clips, int) or measured_clips <= 0:
            invalid_runs.append(
                {"run_dir": str(run_dir), "reason": "measured_vjepa_anchor_clips_must_be_positive"}
            )
        ratio = manifest.get("behavior_ratio")
        if ratio is not None and (not _is_finite_float(ratio) or float(ratio) <= 0.0):
            invalid_runs.append({"run_dir": str(run_dir), "reason": "invalid_behavior_ratio"})
        momentum = manifest.get("behavior_ratio_momentum")
        if not _is_finite_float(momentum) or not 1e-6 <= float(momentum) <= 1.0:
            invalid_runs.append(
                {"run_dir": str(run_dir), "reason": "invalid_behavior_ratio_momentum"}
            )
        eps = manifest.get("behavior_ratio_eps")
        if not _is_finite_float(eps) or float(eps) <= 0.0:
            invalid_runs.append({"run_dir": str(run_dir), "reason": "invalid_behavior_ratio_eps"})
        max_lambda = manifest.get("behavior_ratio_max_lambda")
        if not _is_finite_float(max_lambda) or float(max_lambda) <= 0.0:
            invalid_runs.append(
                {"run_dir": str(run_dir), "reason": "invalid_behavior_ratio_max_lambda"}
            )
        ratio_updates = manifest.get("behavior_ratio_updates")
        if ratio is not None and (
            isinstance(ratio_updates, bool)
            or not isinstance(ratio_updates, int)
            or ratio_updates <= 0
        ):
            invalid_runs.append(
                {"run_dir": str(run_dir), "reason": "behavior_ratio_updates_must_be_positive"}
            )

    missing_cells = [
        "{}:{}:{}".format(target, pooling, seed)
        for target in targets
        for pooling in VJEPA_POOLINGS
        for seed in seeds
        if observed.get((target, pooling, seed), 0) == 0
    ]
    for cell, count in observed.items():
        if count > 1 and "{}:{}:{}".format(*cell) not in duplicate_cells:
            duplicate_cells.append("{}:{}:{}".format(*cell))

    pooling_summaries: Dict[str, Any] = {}
    for pooling in VJEPA_POOLINGS:
        pooling_summaries[pooling] = summarize_sweep(
            root,
            guided_mode="vjepa_additive",
            expected_modes=("vjepa_additive",),
            expected_targets=targets,
            expected_seeds=seeds,
            expected_steps=expected_steps,
            expected_num_skills=expected_num_skills,
            expected_skill_seed=expected_skill_seed,
            expected_reset_seeds=expected_reset_seeds,
            expected_action_repeat=expected_action_repeat,
            expected_transitions=expected_transitions,
            expected_training_config=resolved_training_config,
            expected_vjepa_head_sha256=expected_vjepa_head_sha256,
            expected_vjepa_model_sha256=expected_vjepa_model_sha256,
            expected_vjepa_pooling=pooling,
            expected_vjepa_anchor_stride_by_target=stride_by_target,
            expected_behavior_scaling_mode=expected_behavior_scaling_mode,
            expected_behavior_lambda=expected_behavior_lambda,
            expected_behavior_ratio=expected_behavior_ratio,
            expected_behavior_ratio_momentum=expected_behavior_ratio_momentum,
            expected_behavior_ratio_eps=expected_behavior_ratio_eps,
            expected_behavior_ratio_max_lambda=expected_behavior_ratio_max_lambda,
            require_on_disk_final_ckpt=True,
            require_normalize_obs=require_normalize_obs,
            expected_obs_normalizer_sha256_by_embodiment=(
                pinned_obs_norm_sha_map if pinned_obs_norm_sha_map else None
            ),
        )

    for pooling, summary in pooling_summaries.items():
        for invalid in summary["invalid_runs"]:
            invalid_runs.append(dict(invalid, pooling_audit=pooling))

    head_sha = pooling_summaries["center_gauss"].get("expected_vjepa_head_sha256")
    model_sha = pooling_summaries["center_gauss"].get("expected_vjepa_model_sha256")
    uniform_head_sha = pooling_summaries["uniform"].get("expected_vjepa_head_sha256")
    uniform_model_sha = pooling_summaries["uniform"].get("expected_vjepa_model_sha256")
    if head_sha is not None and uniform_head_sha is not None and head_sha != uniform_head_sha:
        invalid_runs.append({"run_dir": str(root), "reason": "cross_pooling_vjepa_head_sha256_mismatch"})
    if model_sha is not None and uniform_model_sha is not None and model_sha != uniform_model_sha:
        invalid_runs.append({"run_dir": str(root), "reason": "cross_pooling_vjepa_model_sha256_mismatch"})

    matrix_complete = bool(
        not missing_cells
        and not duplicate_cells
        and not invalid_runs
        and all(summary["matrix_complete"] for summary in pooling_summaries.values())
    )
    return {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "exp_group_dir": str(root),
        "guided_mode": "vjepa_additive",
        "expected_targets": list(targets),
        "expected_poolings": list(VJEPA_POOLINGS),
        "expected_seeds": list(seeds),
        "matrix_complete": matrix_complete,
        "missing_cells": missing_cells,
        "duplicate_cells": duplicate_cells,
        "invalid_runs": invalid_runs,
        "vjepa_head_sha256": head_sha,
        "vjepa_model_sha256": model_sha,
        "expected_obs_normalizer_sha256_by_embodiment": dict(pinned_obs_norm_sha_map),
        "behavior_ratio_config": {
            "behavior_ratio": pinned_config.get("behavior_ratio"),
            "behavior_ratio_momentum": pinned_config.get("behavior_ratio_momentum"),
            "behavior_ratio_eps": pinned_config.get("behavior_ratio_eps"),
            "behavior_ratio_max_lambda": pinned_config.get("behavior_ratio_max_lambda"),
        },
        "pooling_summaries": pooling_summaries,
    }


def summarize_metra_baseline_sweep(
    exp_group_dir: Path,
    *,
    expected_seeds: Sequence[int] = DEFAULT_EXPECTED_SEEDS,
    expected_transitions: Optional[int] = 2000000,
    expected_trans_opt_epochs: Optional[int] = 100,
    expected_steps: int = DEFAULT_STEPS,
    expected_action_repeat: int = DEFAULT_ACTION_REPEAT,
    expected_continuous_num_skills: int = DEFAULT_NUM_SKILLS,
    expected_skill_seed: int = DEFAULT_SKILL_SEED,
    expected_reset_seeds: Sequence[int] = DEFAULT_RESET_SEEDS,
    expected_obs_normalizer_sha256_by_embodiment: Optional[Dict[str, str]] = None,
    require_normalize_obs: bool = True,
) -> Dict[str, Any]:
    """Summarize the 4-condition normalized state-based METRA baseline sweep."""
    root = Path(exp_group_dir)
    if not root.is_dir():
        raise FileNotFoundError("Experiment group directory not found: {}".format(root))

    expected_conditions = (
        ("quad_nominal_cont_d4", "quad_nominal", 4, 0),
        ("quad_target_long_light_cont_d4", "quad_target_long_light", 4, 0),
        ("cheetah_cont_d4", "cheetah", 4, 0),
        ("cheetah_disc_d16", "cheetah", 16, 1),
    )
    required_embodiments = ("quad_nominal", "quad_target_long_light", "cheetah")
    spec_by_tuple = {
        (emb, dim, disc): cname for cname, emb, dim, disc in expected_conditions
    }
    pinned_sha_map: Dict[str, str] = {}
    if require_normalize_obs:
        if expected_obs_normalizer_sha256_by_embodiment is None:
            for req_emb in required_embodiments:
                pinned_sha_map[req_emb] = read_companion_sha256(
                    default_preset_path(req_emb, preset_dir=DEFAULT_PRESET_DIR)
                )
        else:
            for k, v in expected_obs_normalizer_sha256_by_embodiment.items():
                cleaned = str(v).strip().lower()
                if not _is_valid_sha256(cleaned):
                    raise ValueError(
                        "Invalid expected obs_normalizer SHA-256 for {!r}: {!r}".format(k, v)
                    )
                pinned_sha_map[str(k)] = cleaned
            missing_pins = [e for e in required_embodiments if e not in pinned_sha_map]
            if missing_pins:
                raise ValueError(
                    "expected_obs_normalizer_sha256_by_embodiment missing required embodiments: {}".format(
                        missing_pins
                    )
                )
    elif expected_obs_normalizer_sha256_by_embodiment is not None:
        for k, v in expected_obs_normalizer_sha256_by_embodiment.items():
            cleaned = str(v).strip().lower()
            if not _is_valid_sha256(cleaned):
                raise ValueError(
                    "Invalid expected obs_normalizer SHA-256 for {!r}: {!r}".format(k, v)
                )
            pinned_sha_map[str(k)] = cleaned

    by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    seen_sha_by_embodiment: Dict[str, str] = {}
    invalid_runs: List[Dict[str, Any]] = []
    duplicate_keys: List[str] = []
    exp_resets = [int(s) for s in expected_reset_seeds]

    for run_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        mpath = run_dir / "run_manifest.json"
        epath = run_dir / "behavior_eval.json"
        if not mpath.is_file() or not epath.is_file():
            invalid_runs.append({"run_dir": str(run_dir), "reasons": ["missing_manifest_or_eval"]})
            continue
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        ev = json.loads(epath.read_text(encoding="utf-8"))

        emb = str(manifest.get("embodiment", ""))
        mode = str(manifest.get("guidance_mode", ""))
        dim_opt = int(manifest.get("dim_option", -1))
        disc = int(manifest.get("discrete", 0))
        seed = int(manifest.get("seed", -1))

        reasons: List[str] = []
        if mode != "metra":
            reasons.append("unexpected_guidance_mode:{}".format(mode))
        cname = spec_by_tuple.get((emb, dim_opt, disc))
        if cname is None:
            reasons.append("unexpected_condition:{}:d{}:disc{}".format(emb, dim_opt, disc))

        # Bind eval report strictly to this run's final checkpoint & sweep spec
        ckpt_map = manifest.get("checkpoint_sha256s") or {}
        final_sha = str(ckpt_map.get("option_policy_final.pt", "")).strip().lower()
        ev_ckpt_sha = str(ev.get("checkpoint_sha256", "")).strip().lower()
        if not _is_valid_sha256(final_sha):
            reasons.append("missing_manifest_final_checkpoint_sha256")
        elif ev_ckpt_sha != final_sha:
            reasons.append("eval_checkpoint_sha256_mismatch")
        if str(ev.get("protocol_version", "")) != EVAL_PROTOCOL_VERSION:
            reasons.append("eval_protocol_version_mismatch")
        if str(ev.get("target_name", "")) != emb:
            reasons.append("eval_target_name_mismatch")
        if int(ev.get("dim_option", -1)) != dim_opt:
            reasons.append("eval_dim_option_mismatch")
        if bool(ev.get("discrete", False)) != bool(disc):
            reasons.append("eval_discrete_mismatch")
        exp_n_skills = dim_opt if disc == 1 else int(expected_continuous_num_skills)
        if int(ev.get("num_skills", -1)) != exp_n_skills:
            reasons.append("eval_num_skills_mismatch")
        if disc == 0 and int(ev.get("skill_seed", -1)) != int(expected_skill_seed):
            reasons.append("eval_skill_seed_mismatch")
        if [int(s) for s in (ev.get("reset_seeds") or [])] != exp_resets:
            reasons.append("eval_reset_seeds_mismatch")
        if int(ev.get("steps", -1)) != int(expected_steps):
            reasons.append("eval_steps_mismatch")
        if int(ev.get("action_repeat", -1)) != int(expected_action_repeat):
            reasons.append("eval_action_repeat_mismatch")

        if require_normalize_obs:
            if manifest.get("normalize_obs") is not True or ev.get("normalize_obs") is not True:
                reasons.append("normalize_obs_not_enabled")
            m_norm_sha = str(manifest.get("obs_normalizer_sha256", "")).strip().lower()
            ev_norm_sha = str(ev.get("obs_normalizer_sha256", "")).strip().lower()
            if not _is_valid_sha256(m_norm_sha):
                reasons.append("missing_obs_normalizer_sha256")
            elif ev_norm_sha != m_norm_sha:
                reasons.append("obs_normalizer_sha256_mismatch")
            else:
                if emb in pinned_sha_map and m_norm_sha != pinned_sha_map[emb]:
                    reasons.append("obs_normalizer_sha256_not_pinned_expected")
                elif emb in seen_sha_by_embodiment and seen_sha_by_embodiment[emb] != m_norm_sha:
                    reasons.append("inconsistent_obs_normalizer_sha256_within_embodiment")
        if expected_transitions is not None and int(manifest.get("measured_train_transitions", -1)) != int(expected_transitions):
            reasons.append(
                "transitions_mismatch:{}!={}".format(
                    manifest.get("measured_train_transitions"), expected_transitions
                )
            )
        if expected_trans_opt_epochs is not None:
            cfg = manifest.get("resolved_training_config") or {}
            if int(cfg.get("trans_optimization_epochs", -1)) != int(expected_trans_opt_epochs):
                reasons.append("trans_optimization_epochs_mismatch")
        for mkey in REQUIRED_FINITE_EVAL_METRICS:
            if not _is_finite_float(ev.get(mkey)):
                reasons.append("non_finite_metric:{}".format(mkey))

        if reasons:
            invalid_runs.append({"run_dir": str(run_dir), "reasons": reasons})
            continue

        assert cname is not None
        if require_normalize_obs and emb not in seen_sha_by_embodiment:
            seen_sha_by_embodiment[emb] = str(manifest["obs_normalizer_sha256"]).strip().lower()
        key = (cname, seed)
        if key in by_key:
            duplicate_keys.append("{}:seed{}".format(cname, seed))
            continue
        by_key[key] = {"manifest": manifest, "eval": ev, "run_dir": str(run_dir)}

    exp_seeds = [int(s) for s in expected_seeds]
    missing_cells: List[str] = []
    per_condition: Dict[str, Any] = {}

    for cname, emb, dim, disc in expected_conditions:
        cond_missing: List[str] = []
        rows: List[Dict[str, Any]] = []
        for sd in exp_seeds:
            if (cname, sd) not in by_key:
                cell = "{}:seed{}".format(cname, sd)
                cond_missing.append(cell)
                missing_cells.append(cell)
                continue
            ev = by_key[(cname, sd)]["eval"]
            m = by_key[(cname, sd)]["manifest"]
            rows.append(
                {
                    "seed": sd,
                    "primary_locomotion_mean": float(ev["primary_locomotion_mean"]),
                    "endpoint_spread_median": float(ev["endpoint_spread_median"]),
                    "net_displacement_m": float(ev["net_displacement_m"]),
                    "upright_final_half_frac": float(ev["upright_final_half_frac"]),
                    "upright_mean": float(ev["upright_mean"]),
                    "native_dmc_reward_mean": float(ev["native_dmc_reward_mean"]),
                    "obs_normalizer_sha256": m.get("obs_normalizer_sha256"),
                    "recommended_behavior_lambda_25pct": m.get("recommended_behavior_lambda_25pct"),
                }
            )

        summary_stats: Dict[str, Any] = {}
        for metric_name in (
            "primary_locomotion_mean",
            "endpoint_spread_median",
            "net_displacement_m",
            "upright_final_half_frac",
            "upright_mean",
            "native_dmc_reward_mean",
        ):
            vals = [r[metric_name] for r in rows]
            summary_stats[metric_name + "_mean"] = float(np.mean(vals)) if vals else float("nan")
            summary_stats[metric_name + "_std"] = float(np.std(vals, ddof=0)) if vals else float("nan")

        per_condition[cname] = {
            "embodiment": emb,
            "dim_option": dim,
            "discrete": disc,
            "complete": len(cond_missing) == 0,
            "missing_cells": cond_missing,
            "n_seeds": len(rows),
            **summary_stats,
            "per_seed": rows,
        }

    return {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "exp_group_dir": str(root),
        "matrix_complete": bool(not missing_cells and not duplicate_keys and not invalid_runs),
        "missing_cells": missing_cells,
        "duplicate_keys": duplicate_keys,
        "invalid_runs": invalid_runs,
        "per_condition": per_condition,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, default=None)
    parser.add_argument("--summarize_exp_dir", type=Path, default=None)
    parser.add_argument("--summarize_metra_baseline_dir", type=Path, default=None)
    parser.add_argument("--baseline_exp_dir", type=Path, default=None)
    parser.add_argument("--audit_baseline_dir", type=Path, default=None)
    parser.add_argument("--guided_mode", type=str, default="dino_additive")
    parser.add_argument("--targets", type=str, default=None)
    parser.add_argument("--local_baseline_targets", type=str, default=None)
    parser.add_argument("--expected_framediff_sha256", type=str, default=None)
    parser.add_argument("--expected_dino_sha256", type=str, default=None)
    parser.add_argument("--expected_dino_backbone_sha256", type=str, default=None)
    parser.add_argument("--expected_ready_bundle_sha256", type=str, default=None)
    parser.add_argument("--expected_behavior_lambda", type=float, default=None)
    parser.add_argument("--expected_transitions", type=int, default=None)
    parser.add_argument("--expected_obs_normalizer_sha256_map", type=str, default=None)
    parser.add_argument("--verify_locked_config", action="store_true")
    parser.add_argument("--require_final", action="store_true")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--action_repeat", type=int, default=DEFAULT_ACTION_REPEAT)
    parser.add_argument("--num_skills", type=int, default=DEFAULT_NUM_SKILLS)
    parser.add_argument("--skill_seed", type=int, default=DEFAULT_SKILL_SEED)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))

    if args.audit_baseline_dir is not None:
        audit = audit_baseline_runs(args.audit_baseline_dir)
        print(json.dumps(audit, indent=2), flush=True)
        if not audit["passed"]:
            sys.exit(2)
        return

    if args.summarize_metra_baseline_dir is not None:
        sha_map: Optional[Dict[str, str]] = None
        if args.expected_obs_normalizer_sha256_map:
            sha_map = {}
            for item in args.expected_obs_normalizer_sha256_map.split(","):
                item_s = item.strip()
                if not item_s:
                    continue
                if "=" not in item_s:
                    parser.error(
                        "Invalid --expected_obs_normalizer_sha256_map entry {!r}; expected emb=sha256.".format(item_s)
                    )
                k, v = item_s.split("=", 1)
                sha_map[k.strip()] = v.strip()
        summary = summarize_metra_baseline_sweep(
            args.summarize_metra_baseline_dir,
            expected_transitions=args.expected_transitions if args.expected_transitions is not None else 2000000,
            expected_steps=args.steps,
            expected_action_repeat=args.action_repeat,
            expected_continuous_num_skills=args.num_skills,
            expected_skill_seed=args.skill_seed,
            expected_obs_normalizer_sha256_by_embodiment=sha_map,
        )
        out_path = args.output or (args.summarize_metra_baseline_dir / "metra_baseline_summary.json")
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(out_path)
        print(json.dumps(summary, indent=2), flush=True)
        if not summary["matrix_complete"]:
            sys.exit(2)
        return

    if args.summarize_exp_dir is not None:
        exp_cfg = dict(LOCKED_1M_COMPARISON_CONFIG) if args.verify_locked_config else None
        exp_targets = (
            tuple(t.strip() for t in args.targets.split(",") if t.strip())
            if args.targets
            else DEFAULT_EXPECTED_TARGETS
        )
        local_bl_targets = (
            tuple(t.strip() for t in args.local_baseline_targets.split(",") if t.strip())
            if args.local_baseline_targets
            else None
        )
        summary = summarize_sweep(
            args.summarize_exp_dir,
            baseline_exp_dir=args.baseline_exp_dir,
            guided_mode=args.guided_mode,
            expected_targets=exp_targets,
            local_baseline_targets=local_bl_targets,
            expected_steps=args.steps,
            expected_action_repeat=args.action_repeat,
            expected_num_skills=args.num_skills,
            expected_skill_seed=args.skill_seed,
            expected_framediff_sha256=args.expected_framediff_sha256,
            expected_dino_sha256=args.expected_dino_sha256,
            expected_dino_backbone_sha256=args.expected_dino_backbone_sha256,
            expected_ready_bundle_sha256=args.expected_ready_bundle_sha256,
            expected_behavior_lambda=args.expected_behavior_lambda,
            expected_transitions=args.expected_transitions,
            expected_training_config=exp_cfg,
        )
        out_path = args.output or (args.summarize_exp_dir / "behavior_transfer_summary.json")
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(out_path)
        print(json.dumps(summary, indent=2), flush=True)
        if args.baseline_exp_dir is not None and not summary["matrix_complete"]:
            sys.exit(2)
        return

    if args.run_dir is None:
        parser.error("Provide --run_dir, --summarize_exp_dir, or --audit_baseline_dir.")

    run_dir = args.run_dir
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("run_manifest.json not found in {}".format(run_dir))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ckpt_path, expected_sha = _find_final_checkpoint(
        run_dir, manifest, require_final=bool(args.require_final)
    )

    report = evaluate_behavior_checkpoint(
        checkpoint_path=ckpt_path,
        target_name=str(manifest["embodiment"]),
        expected_sha256=expected_sha,
        manifest=manifest,
        steps=args.steps,
        action_repeat=args.action_repeat,
        num_skills=args.num_skills,
        skill_seed=args.skill_seed,
    )
    out_path = args.output or (run_dir / "behavior_eval.json")
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out_path)

    manifest["behavior_eval_path"] = str(out_path)
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
