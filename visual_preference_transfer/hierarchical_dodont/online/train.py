"""Online M6 Training CLI for METRA, DoDont Baseline, and Hierarchical DoDont.

Reuses official METRA's OptionLocalRunner, OptionMultiprocessingSampler (or
OptionLocalSampler for deterministic single-process runs), PolicyEx,
ContinuousMLPQFunctionEx, and Encoder without modifying upstream METRA files.
"""

import argparse
import datetime
import functools
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

if os.name == "nt":
    os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("WANDB_MODE", "disabled")

_ONLINE_DIR = Path(__file__).resolve().parent
_PKG_DIR = _ONLINE_DIR.parent
_PROJECT_DIR = _PKG_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dowel_wrapper  # noqa: E402, F401
import dowel  # noqa: E402
import garage.envs  # noqa: E402, F401  # break garagei.envs.akro_wrapper import cycle
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from dm_control import suite  # noqa: E402
from envs.custom_dmc_tasks import dmc  # noqa: E402
from envs.custom_dmc_tasks.pixel_wrappers import FrameStackWrapper, RenderWrapper  # noqa: E402
from envs.custom_dmc_tasks.wrappers import DMCGymWrapper  # noqa: E402
from garage import wrap_experiment  # noqa: E402
from garage.experiment.deterministic import set_seed  # noqa: E402
from garage.torch.distributions import TanhNormal  # noqa: E402
from garagei.envs.consistent_normalized_env import consistent_normalize  # noqa: E402
from garagei.experiment.option_local_runner import OptionLocalRunner  # noqa: E402
from garagei.sampler.option_local_sampler import OptionLocalSampler  # noqa: E402
from garagei.sampler.option_multiprocessing_sampler import OptionMultiprocessingSampler  # noqa: E402
from garagei.torch.modules.gaussian_mlp_module_ex import (  # noqa: E402
    GaussianMLPModuleEx,
    GaussianMLPTwoHeadedModuleEx,
)
from garagei.torch.modules.parameter_module import ParameterModule  # noqa: E402
from garagei.torch.modules.with_encoder import Encoder, WithEncoder  # noqa: E402
from garagei.torch.optimizers.optimizer_group_wrapper import OptimizerGroupWrapper  # noqa: E402
from garagei.torch.policies.policy_ex import PolicyEx  # noqa: E402
from garagei.torch.q_functions.continuous_mlp_q_function_ex import (  # noqa: E402
    ContinuousMLPQFunctionEx,
)
from garagei.torch.utils import xavier_normal_ex  # noqa: E402

from hierarchical_dodont.behavior_reward import BodyOutcomeWrapper  # noqa: E402
from hierarchical_dodont.dino_scorer import (  # noqa: E402
    DEFAULT_DINO_BACKBONE_PATH,
    DINO_VITS14_EXPECTED_SHA256,
    DinoFrameCaptureWrapper,
    load_dino_scorer,
    validate_dino_ready_bundle_descriptor,
)
from hierarchical_dodont.dodont_bridge import load_dodont_scorer  # noqa: E402
from hierarchical_dodont.framediff_scorer import (  # noqa: E402
    FrameDiffOutcomeWrapper,
    load_framediff_scorer,
)
from hierarchical_dodont.embodiments import (  # noqa: E402
    EMBODIMENT_REGISTRY,
    get_embodiment,
    make_quadruped_dmc_env,
)
from hierarchical_dodont.knowledge_package import load_knowledge_package  # noqa: E402
from hierarchical_dodont.obs_normalizer import (  # noqa: E402
    OBS_NORM_EPS,
    FrozenObsNormalizer,
    default_preset_path,
)
from hierarchical_dodont.online.guided_metra import (  # noqa: E402
    VALID_GUIDANCE_MODES,
    GuidedMETRA,
    validate_behavior_scaling_config,
)
from hierarchical_dodont.online.replay_buffer import SequencePathBufferEx  # noqa: E402
from hierarchical_dodont.online.wrappers import (  # noqa: E402
    CanonicalInfoWrapper,
    FlatStateObservationWrapper,
)
from hierarchical_dodont.vjepa_scorer import (  # noqa: E402
    DEFAULT_VJEPA_HEAD_PATH,
    DEFAULT_VJEPA_PYTHON,
    VJEPA_MODEL_SHA256,
    VJEPA_POOLINGS,
    VJEPAFrameCaptureWrapper,
    VJEPAScorerIntegrityError,
    VJEPASidecarClient,
    load_vjepa_head,
    register_vjepa_client,
    resolve_vjepa_anchor_stride,
    unregister_vjepa_client,
)


DEFAULT_DODONT_CKPT = _PROJECT_DIR / "dodont-quadruped" / "checkpoints" / "dodont_scorer.pt"
DEFAULT_EXP_DIR = _PKG_DIR / "exp"
VALID_TARGET_NAMES = tuple(sorted(list(EMBODIMENT_REGISTRY.keys()) + ["cheetah", "walker"]))
_FRAME_CAPTURE_SETTINGS = {
    "cheetah": ("side", 0.02, 50),
    "walker": ("side", 0.05, 20),
}
_QUADRUPED_FRAME_CAPTURE = ("y", 0.04, 25)


def make_walker_dmc_env(
    seed: int = 0,
    action_repeat: int = 2,
    time_limit: float = 25.0,
) -> Any:
    """Build dm_control walker/run wrapped identically to dmc.make + planar DMCGymWrapper."""
    env = suite.load(
        "walker",
        "run",
        task_kwargs={"random": int(seed), "time_limit": float(time_limit)},
        environment_kwargs={"flat_observation": True},
        visualize_reward=False,
    )
    env = dmc.ActionDTypeWrapper(env, np.float32)
    env = dmc.ActionRepeatWrapper(env, int(action_repeat))
    env = dmc.ObservationDTypeWrapper(env, np.float32)
    env = dmc.ActionScaleWrapper(env, minimum=-1.0, maximum=1.0)
    env = dmc.ExtendedTimeStepWrapper(env)
    return DMCGymWrapper(env, domain="cheetah")


def make_guided_quadruped_env(
    embodiment_name: str,
    seed: int = 0,
    encoder: int = 0,
    frame_stack: Optional[int] = None,
    capture_dodont_rgb: bool = False,
    normalize_obs: bool = False,
    obs_mean: Optional[np.ndarray] = None,
    obs_std: Optional[np.ndarray] = None,
    time_limit: float = 20.0,
) -> Any:
    """Build parameterized quadruped env with CanonicalInfoWrapper + METRA wrapper stack."""
    if normalize_obs and encoder:
        raise ValueError("normalize_obs=True is only supported for state-based runs (encoder=0).")
    if normalize_obs and (obs_mean is None or obs_std is None):
        raise ValueError("obs_mean and obs_std are required when normalize_obs=True.")
    spec = get_embodiment(embodiment_name)
    base = make_quadruped_dmc_env(spec, seed=seed, action_repeat=2, time_limit=time_limit)
    env: Any = CanonicalInfoWrapper(
        base,
        embodiment_spec=spec,
        capture_dodont_rgb=capture_dodont_rgb,
    )
    if encoder:
        env = RenderWrapper(env)
        if frame_stack is not None and frame_stack > 1:
            env = FrameStackWrapper(env, frame_stack)
    else:
        env = FlatStateObservationWrapper(env)
    return consistent_normalize(
        env,
        normalize_obs=bool(normalize_obs),
        mean=obs_mean,
        std=obs_std,
    )


def make_target_env(
    embodiment_name: str,
    seed: int = 0,
    encoder: int = 0,
    frame_stack: Optional[int] = None,
    capture_dodont_rgb: bool = False,
    use_body_outcome_wrapper: bool = False,
    framediff_checkpoint: Optional[Path] = None,
    framediff_expected_sha256: Optional[str] = None,
    allow_unpinned_framediff: bool = False,
    use_dino_capture: bool = False,
    normalize_obs: bool = False,
    obs_mean: Optional[np.ndarray] = None,
    obs_std: Optional[np.ndarray] = None,
    time_limit: float = 20.0,
    use_vjepa_capture: bool = False,
) -> Any:
    """Build quadruped, cheetah, or walker env with the mode-appropriate wrapper stack."""
    if normalize_obs and encoder:
        raise ValueError("normalize_obs=True is only supported for state-based runs (encoder=0).")
    if normalize_obs and (obs_mean is None or obs_std is None):
        raise ValueError("obs_mean and obs_std are required when normalize_obs=True.")
    if use_dino_capture or use_vjepa_capture:
        if encoder:
            mode = "vjepa_additive" if use_vjepa_capture else "dino_additive"
            raise ValueError("guidance_mode={!r} requires encoder=0.".format(mode))
        if embodiment_name == "cheetah":
            base = dmc.make(
                "cheetah_run_forward_color",
                obs_type="states",
                frame_stack=1,
                action_repeat=2,
                seed=seed,
            )
        elif embodiment_name == "walker":
            base = make_walker_dmc_env(seed=seed, action_repeat=2, time_limit=25.0)
        else:
            spec = get_embodiment(embodiment_name)
            base = make_quadruped_dmc_env(spec, seed=seed, action_repeat=2, time_limit=time_limit)
        camera_id, expected_dt, fps_int = _FRAME_CAPTURE_SETTINGS.get(
            embodiment_name, _QUADRUPED_FRAME_CAPTURE
        )
        if use_vjepa_capture:
            env: Any = VJEPAFrameCaptureWrapper(
                base, camera_id=camera_id, expected_dt=expected_dt, fps_int=fps_int
            )
        else:
            env = DinoFrameCaptureWrapper(
                base,
                camera_id=camera_id,
                expected_dt=expected_dt,
                frame_lag=2 if embodiment_name == "cheetah" else 1,
            )
        env = FlatStateObservationWrapper(env)
        return consistent_normalize(
            env,
            normalize_obs=bool(normalize_obs),
            mean=obs_mean,
            std=obs_std,
        )

    if framediff_checkpoint is not None:
        if encoder:
            raise ValueError("guidance_mode='framediff_additive' is explicitly scoped to encoder=0.")
        if embodiment_name == "walker":
            raise ValueError("guidance_mode='framediff_additive' is not supported on walker.")
        if embodiment_name == "cheetah":
            base = dmc.make(
                "cheetah_run_forward_color",
                obs_type="states",
                frame_stack=1,
                action_repeat=2,
                seed=seed,
            )
            env = FrameDiffOutcomeWrapper(
                base,
                checkpoint_path=framediff_checkpoint,
                expected_sha256=framediff_expected_sha256,
                allow_unpinned=allow_unpinned_framediff,
                camera_id="side",
                expected_dt=0.02,
            )
        else:
            spec = get_embodiment(embodiment_name)
            base = make_quadruped_dmc_env(spec, seed=seed, action_repeat=2, time_limit=time_limit)
            env = FrameDiffOutcomeWrapper(
                base,
                checkpoint_path=framediff_checkpoint,
                expected_sha256=framediff_expected_sha256,
                allow_unpinned=allow_unpinned_framediff,
                camera_id="y",
                expected_dt=0.04,
            )
        env = FlatStateObservationWrapper(env)
        return consistent_normalize(
            env,
            normalize_obs=bool(normalize_obs),
            mean=obs_mean,
            std=obs_std,
        )

    if embodiment_name == "walker":
        base = make_walker_dmc_env(seed=seed, action_repeat=2, time_limit=25.0)
        env = BodyOutcomeWrapper(base, scorer=None)
        if encoder:
            env = RenderWrapper(env)
            if frame_stack is not None and frame_stack > 1:
                env = FrameStackWrapper(env, frame_stack)
        else:
            env = FlatStateObservationWrapper(env)
        return consistent_normalize(
            env,
            normalize_obs=bool(normalize_obs),
            mean=obs_mean,
            std=obs_std,
        )

    if embodiment_name == "cheetah":
        base = dmc.make(
            "cheetah_run_forward_color",
            obs_type="states",
            frame_stack=1,
            action_repeat=2,
            seed=seed,
        )
        env = BodyOutcomeWrapper(base, scorer=None)
        if encoder:
            env = RenderWrapper(env)
            if frame_stack is not None and frame_stack > 1:
                env = FrameStackWrapper(env, frame_stack)
        else:
            env = FlatStateObservationWrapper(env)
        return consistent_normalize(
            env,
            normalize_obs=bool(normalize_obs),
            mean=obs_mean,
            std=obs_std,
        )

    if use_body_outcome_wrapper:
        spec = get_embodiment(embodiment_name)
        base = make_quadruped_dmc_env(spec, seed=seed, action_repeat=2, time_limit=time_limit)
        env = BodyOutcomeWrapper(base, scorer=None)
        if encoder:
            env = RenderWrapper(env)
            if frame_stack is not None and frame_stack > 1:
                env = FrameStackWrapper(env, frame_stack)
        else:
            env = FlatStateObservationWrapper(env)
        return consistent_normalize(
            env,
            normalize_obs=bool(normalize_obs),
            mean=obs_mean,
            std=obs_std,
        )

    return make_guided_quadruped_env(
        embodiment_name=embodiment_name,
        seed=seed,
        encoder=encoder,
        frame_stack=frame_stack,
        capture_dodont_rgb=capture_dodont_rgb,
        normalize_obs=normalize_obs,
        obs_mean=obs_mean,
        obs_std=obs_std,
        time_limit=time_limit,
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run_group", type=str, default="HierarchicalDoDont")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--exp_dir", type=Path, default=DEFAULT_EXP_DIR)
    parser.add_argument(
        "--embodiment",
        type=str,
        default="quad_target_long_light",
        choices=list(VALID_TARGET_NAMES),
    )
    parser.add_argument(
        "--guidance_mode",
        type=str,
        default="hierarchical_dodont",
        choices=list(VALID_GUIDANCE_MODES),
    )
    parser.add_argument("--knowledge_package", type=Path, default=None)
    parser.add_argument("--expected_package_sha256", type=str, default=None)
    parser.add_argument("--allow_unpinned_package", action="store_true")
    parser.add_argument("--dodont_checkpoint", type=Path, default=DEFAULT_DODONT_CKPT)
    parser.add_argument("--expected_dodont_sha256", type=str, default=None)
    parser.add_argument("--guidance_eta", type=float, default=1.0)
    parser.add_argument("--guidance_beta_global", type=float, default=0.0)
    parser.add_argument("--behavior_lambda", type=float, default=0.0)
    parser.add_argument("--behavior_ratio", type=float, default=None)
    parser.add_argument("--behavior_ratio_momentum", type=float, default=0.005)
    parser.add_argument("--behavior_ratio_eps", type=float, default=1e-4)
    parser.add_argument("--behavior_ratio_max_lambda", type=float, default=10.0)
    parser.add_argument("--framediff_checkpoint", type=Path, default=None)
    parser.add_argument("--expected_framediff_sha256", type=str, default=None)
    parser.add_argument("--allow_unpinned_framediff", action="store_true")
    parser.add_argument("--dino_checkpoint", type=Path, default=None)
    parser.add_argument("--expected_dino_sha256", type=str, default=None)
    parser.add_argument("--dino_backbone_weights", type=Path, default=DEFAULT_DINO_BACKBONE_PATH)
    parser.add_argument(
        "--expected_dino_backbone_sha256", type=str, default=DINO_VITS14_EXPECTED_SHA256
    )
    parser.add_argument("--allow_unpinned_dino", action="store_true")
    parser.add_argument("--dino_batch_size", type=int, default=256)
    parser.add_argument("--vjepa_checkpoint", type=Path, default=DEFAULT_VJEPA_HEAD_PATH)
    parser.add_argument("--expected_vjepa_sha256", type=str, default=None)
    parser.add_argument("--expected_vjepa_model_sha256", type=str, default=VJEPA_MODEL_SHA256)
    parser.add_argument("--vjepa_python", type=Path, default=DEFAULT_VJEPA_PYTHON)
    parser.add_argument("--vjepa_model_dir", type=Path, default=None)
    parser.add_argument("--vjepa_pooling", type=str, choices=VJEPA_POOLINGS, default="center_gauss")
    parser.add_argument("--vjepa_batch_size", type=int, default=16)
    parser.add_argument("--vjepa_internal_batch_size", type=int, default=8)
    parser.add_argument("--vjepa_anchor_stride", type=int, default=None)
    parser.add_argument("--allow_unpinned_vjepa", action="store_true")
    parser.add_argument("--ready_bundle", type=Path, default=None)
    parser.add_argument("--expected_ready_bundle_sha256", type=str, default=None)

    parser.add_argument("--encoder", type=int, default=0, choices=[0, 1])
    parser.add_argument("--frame_stack", type=int, default=3)
    parser.add_argument(
        "--normalizer_type", type=str, default="off", choices=["off", "preset"]
    )
    parser.add_argument("--obs_normalizer_preset", type=Path, default=None)
    parser.add_argument("--expected_obs_normalizer_sha256", type=str, default=None)
    parser.add_argument("--allow_unpinned_obs_normalizer", action="store_true")
    parser.add_argument("--allow_cross_embodiment_obs_normalizer", action="store_true")
    parser.add_argument("--dim_option", type=int, default=4)
    parser.add_argument("--discrete", type=int, default=0, choices=[0, 1])
    parser.add_argument("--unit_length", type=int, default=1, choices=[0, 1])
    parser.add_argument("--max_path_length", type=int, default=100)
    parser.add_argument("--n_epochs", type=int, default=8)
    parser.add_argument("--traj_batch_size", type=int, default=4)
    parser.add_argument("--trans_minibatch_size", type=int, default=64)
    parser.add_argument("--trans_optimization_epochs", type=int, default=16)
    parser.add_argument("--sac_min_buffer_size", type=int, default=256)
    parser.add_argument("--sac_max_buffer_size", type=int, default=100000)
    parser.add_argument("--model_master_dim", type=int, default=256)
    parser.add_argument("--model_master_num_layers", type=int, default=2)
    parser.add_argument("--common_lr", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--sac_tau", type=float, default=5e-3)
    parser.add_argument("--sac_discount", type=float, default=0.99)
    parser.add_argument("--dual_lam", type=float, default=30.0)
    parser.add_argument("--dual_slack", type=float, default=1e-3)
    parser.add_argument("--dual_dist", type=str, default="one", choices=["l2", "one"])

    parser.add_argument("--n_epochs_per_eval", type=int, default=4)
    parser.add_argument("--n_epochs_per_log", type=int, default=1)
    parser.add_argument("--n_epochs_per_save", type=int, default=4)
    parser.add_argument("--n_epochs_per_pt_save", type=int, default=4)
    parser.add_argument("--num_random_trajectories", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_gpu", type=int, default=0, choices=[0, 1])
    parser.add_argument("--n_parallel", type=int, default=1)
    parser.add_argument("--n_thread", type=int, default=4)
    parser.add_argument("--local_sampler", action="store_true")
    return parser


def run_online_training(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute one METRA / DoDont / Hierarchical DoDont training run and write manifest."""
    scaling_cfg = validate_behavior_scaling_config(
        guidance_mode=str(args.guidance_mode),
        behavior_lambda=float(getattr(args, "behavior_lambda", 0.0)),
        behavior_ratio=getattr(args, "behavior_ratio", None),
        behavior_ratio_momentum=float(getattr(args, "behavior_ratio_momentum", 0.005)),
        behavior_ratio_eps=float(getattr(args, "behavior_ratio_eps", 1e-4)),
        behavior_ratio_max_lambda=float(getattr(args, "behavior_ratio_max_lambda", 10.0)),
    )
    if (
        getattr(args, "ready_bundle", None) is not None
        and scaling_cfg["behavior_ratio"] is not None
    ):
        raise ValueError(
            "--ready_bundle pins a fixed behavior_lambda and cannot be combined with "
            "--behavior_ratio; pass --dino_checkpoint and --expected_dino_sha256 directly."
        )

    torch.set_num_threads(max(1, args.n_thread))
    set_seed(args.seed)
    device = torch.device("cuda" if (args.use_gpu and torch.cuda.is_available()) else "cpu")

    knowledge_package = None
    package_sha256 = ""
    digest_pinned = False
    dodont_scorer = None
    dodont_sha256 = ""
    framediff_checkpoint_path: Optional[Path] = None
    framediff_sha256 = ""
    dino_scorer = None
    dino_checkpoint_path: Optional[Path] = None
    dino_sha256 = ""
    dino_backbone_path: Optional[Path] = None
    dino_backbone_sha256 = ""
    verified_ready_bundle_sha256 = ""
    use_vjepa_capture = args.guidance_mode == "vjepa_additive"
    vjepa_head = None
    vjepa_checkpoint_path: Optional[Path] = None
    vjepa_head_sha256 = ""
    vjepa_model_sha256 = ""
    vjepa_client_token: Optional[str] = None
    vjepa_pooling = getattr(args, "vjepa_pooling", "center_gauss")
    vjepa_batch_size = getattr(args, "vjepa_batch_size", 16)
    vjepa_internal_batch_size = getattr(args, "vjepa_internal_batch_size", 8)
    vjepa_anchor_stride: Optional[int] = None

    normalizer_type = str(getattr(args, "normalizer_type", "off"))
    if normalizer_type not in ("off", "preset"):
        raise ValueError("Unsupported --normalizer_type: {!r}".format(normalizer_type))
    normalize_obs = normalizer_type == "preset"
    obs_normalizer: Optional[FrozenObsNormalizer] = None
    obs_normalizer_preset_path: Optional[Path] = None
    obs_normalizer_sha256 = ""
    obs_normalizer_embodiment: Optional[str] = None
    obs_mean: Optional[np.ndarray] = None
    obs_std: Optional[np.ndarray] = None
    if normalize_obs:
        if int(args.encoder) != 0:
            raise ValueError("--normalizer_type preset requires --encoder 0.")
        preset_arg = getattr(args, "obs_normalizer_preset", None)
        obs_normalizer_preset_path = (
            Path(preset_arg).resolve()
            if preset_arg is not None
            else default_preset_path(args.embodiment).resolve()
        )
        allow_cross_emb = bool(getattr(args, "allow_cross_embodiment_obs_normalizer", False))
        obs_normalizer = FrozenObsNormalizer.load(
            obs_normalizer_preset_path,
            expected_sha256=getattr(args, "expected_obs_normalizer_sha256", None),
            expected_embodiment=(None if allow_cross_emb else args.embodiment),
            allow_unpinned=bool(getattr(args, "allow_unpinned_obs_normalizer", False)),
        )
        obs_normalizer_sha256 = obs_normalizer.artifact_sha256
        obs_normalizer_embodiment = obs_normalizer.embodiment
        obs_mean = obs_normalizer.mean.copy()
        obs_std = obs_normalizer.std.copy()

    discrete_flag = int(getattr(args, "discrete", 0))
    if discrete_flag not in (0, 1):
        raise ValueError("--discrete must be 0 or 1, got {!r}.".format(discrete_flag))
    if discrete_flag == 1 and int(args.dim_option) < 2:
        raise ValueError(
            "--discrete 1 requires --dim_option >= 2, got {}.".format(args.dim_option)
        )
    unit_length_flag = (
        0 if discrete_flag == 1 else int(getattr(args, "unit_length", 1))
    )
    if unit_length_flag not in (0, 1):
        raise ValueError("--unit_length must be 0 or 1, got {!r}.".format(unit_length_flag))

    if args.embodiment == "cheetah" and args.guidance_mode in ("dodont", "hierarchical_dodont"):
        raise ValueError(
            "guidance_mode={!r} is quadruped-only; use 'metra' or an additive mode for cheetah.".format(
                args.guidance_mode
            )
        )
    if args.embodiment == "walker" and args.guidance_mode not in ("metra", "dino_additive", "vjepa_additive"):
        raise ValueError(
            "embodiment='walker' supports 'metra', 'dino_additive', and 'vjepa_additive', got {!r}.".format(
                args.guidance_mode
            )
        )
    if args.guidance_mode in ("framediff_additive", "dino_additive", "vjepa_additive") and int(args.encoder) != 0:
        raise ValueError(
            "guidance_mode={!r} requires --encoder 0.".format(args.guidance_mode)
        )
    if args.guidance_mode in ("dino_additive", "vjepa_additive") and int(args.use_gpu) == 1 and device.type != "cuda":
        raise RuntimeError(
            "guidance_mode={!r} with --use_gpu 1 requires CUDA, but torch.cuda.is_available() is False.".format(
                args.guidance_mode
            )
        )

    if args.guidance_mode == "hierarchical_dodont":
        if args.knowledge_package is None:
            raise ValueError(
                "--knowledge_package is required for guidance_mode='hierarchical_dodont'."
            )
        knowledge_package = load_knowledge_package(
            args.knowledge_package,
            expected_sha256=args.expected_package_sha256,
            allow_unpinned=bool(args.allow_unpinned_package),
            device=str(device),
        )
        package_sha256 = knowledge_package.package_sha256
        digest_pinned = args.expected_package_sha256 is not None
    elif args.guidance_mode == "dodont":
        dodont_scorer, dodont_sha256 = load_dodont_scorer(
            args.dodont_checkpoint,
            expected_sha256=args.expected_dodont_sha256,
            device=str(device),
        )
        digest_pinned = args.expected_dodont_sha256 is not None
    elif args.guidance_mode == "framediff_additive":
        if getattr(args, "framediff_checkpoint", None) is None:
            raise ValueError(
                "--framediff_checkpoint is required for guidance_mode='framediff_additive'."
            )
        framediff_checkpoint_path = Path(args.framediff_checkpoint).resolve()
        _fd_model, framediff_sha256, _fd_meta = load_framediff_scorer(
            framediff_checkpoint_path,
            expected_sha256=getattr(args, "expected_framediff_sha256", None),
            allow_unpinned=bool(getattr(args, "allow_unpinned_framediff", False)),
            device="cpu",
        )
        del _fd_model  # workers lazily load from pinned path + SHA-256
        digest_pinned = getattr(args, "expected_framediff_sha256", None) is not None
    elif args.guidance_mode == "dino_additive":
        rb_path = getattr(args, "ready_bundle", None)
        exp_rb_sha = getattr(args, "expected_ready_bundle_sha256", None)
        if exp_rb_sha is not None and rb_path is None:
            raise ValueError(
                "--expected_ready_bundle_sha256 requires --ready_bundle so the descriptor is verified on disk."
            )
        if rb_path is not None:
            rb_doc = validate_dino_ready_bundle_descriptor(Path(rb_path))
            verified_ready_bundle_sha256 = str(rb_doc["descriptor_sha256"]).strip().lower()
            if exp_rb_sha is not None and verified_ready_bundle_sha256 != str(exp_rb_sha).strip().lower():
                raise ValueError(
                    "READY_BUNDLE descriptor_sha256 ({}) != --expected_ready_bundle_sha256 ({}).".format(
                        verified_ready_bundle_sha256, exp_rb_sha
                    )
                )
            pf_entry = rb_doc["preflight_report"].get(args.embodiment)
            if pf_entry is None:
                raise ValueError(
                    "READY_BUNDLE has no preflight report for embodiment {!r}.".format(args.embodiment)
                )
            if int(getattr(args, "dino_batch_size", 256)) != int(pf_entry["dino_batch_size"]):
                raise ValueError(
                    "--dino_batch_size ({}) != READY_BUNDLE preflight ({}).".format(
                        getattr(args, "dino_batch_size", 256), pf_entry["dino_batch_size"]
                    )
                )
            if device.type != str(pf_entry["device"]):
                raise ValueError(
                    "Resolved device ({!r}) != READY_BUNDLE preflight ({!r}).".format(
                        device.type, pf_entry["device"]
                    )
                )
            if str(mp.get_start_method(allow_none=True) or "") != str(pf_entry["start_method"]):
                raise ValueError(
                    "Multiprocessing start_method ({!r}) != READY_BUNDLE preflight ({!r}).".format(
                        mp.get_start_method(allow_none=True), pf_entry["start_method"]
                    )
                )
            if str(os.environ.get("MUJOCO_GL", "")).lower() != str(pf_entry["mujoco_gl"]).lower():
                raise ValueError(
                    "MUJOCO_GL ({!r}) != READY_BUNDLE preflight ({!r}).".format(
                        os.environ.get("MUJOCO_GL", ""), pf_entry["mujoco_gl"]
                    )
                )
            if int(args.n_parallel) != int(pf_entry["n_parallel"]) or bool(args.local_sampler) != bool(pf_entry["local_sampler"]):
                raise ValueError("Training worker/sampler settings do not match READY_BUNDLE preflight.")
            canonical_lam = float(rb_doc["behavior_lambda_str"])
            supplied_lam = float(getattr(args, "behavior_lambda", 0.0))
            if supplied_lam != canonical_lam:
                raise ValueError(
                    "--behavior_lambda ({!r}) != canonical READY_BUNDLE value ({!r}).".format(
                        supplied_lam, canonical_lam
                    )
                )
            args.behavior_lambda = canonical_lam
            if getattr(args, "dino_checkpoint", None) is not None and Path(args.dino_checkpoint).resolve() != Path(rb_doc["head_path"]).resolve():
                raise ValueError("--dino_checkpoint path conflicts with READY_BUNDLE.")
            if getattr(args, "expected_dino_sha256", None) is not None and str(args.expected_dino_sha256).strip().lower() != str(rb_doc["head_sha256"]).lower():
                raise ValueError("--expected_dino_sha256 conflicts with READY_BUNDLE.")
            if getattr(args, "expected_dino_backbone_sha256", None) is not None and str(args.expected_dino_backbone_sha256).strip().lower() != str(rb_doc["backbone_sha256"]).lower():
                raise ValueError("--expected_dino_backbone_sha256 conflicts with READY_BUNDLE.")
            dino_checkpoint_path = Path(rb_doc["head_path"]).resolve()
            dino_backbone_path = Path(rb_doc["backbone_path"]).resolve()
            exp_head = str(rb_doc["head_sha256"]).lower()
            exp_bb = str(rb_doc["backbone_sha256"]).lower()
        else:
            if getattr(args, "dino_checkpoint", None) is None:
                raise ValueError(
                    "--dino_checkpoint (or --ready_bundle) is required for guidance_mode='dino_additive'."
                )
            dino_checkpoint_path = Path(args.dino_checkpoint).resolve()
            dino_backbone_path = Path(
                getattr(args, "dino_backbone_weights", DEFAULT_DINO_BACKBONE_PATH)
            ).resolve()
            exp_head = getattr(args, "expected_dino_sha256", None)
            exp_bb = getattr(
                args, "expected_dino_backbone_sha256", DINO_VITS14_EXPECTED_SHA256
            )
        dino_scorer, dino_sha256, dino_backbone_sha256, _dino_meta = load_dino_scorer(
            dino_checkpoint_path,
            backbone_path=dino_backbone_path,
            expected_head_sha256=exp_head,
            expected_backbone_sha256=exp_bb,
            allow_unpinned=bool(getattr(args, "allow_unpinned_dino", False)),
            device=device,
        )
        digest_pinned = exp_head is not None and exp_bb is not None
    elif use_vjepa_capture:
        exp_head = getattr(args, "expected_vjepa_sha256", None)
        exp_model = getattr(args, "expected_vjepa_model_sha256", VJEPA_MODEL_SHA256)
        if not (exp_head and exp_model) and not getattr(args, "allow_unpinned_vjepa", False):
            raise ValueError(
                "--expected_vjepa_sha256 and --expected_vjepa_model_sha256 are required "
                "unless --allow_unpinned_vjepa is set."
            )
        if vjepa_pooling not in VJEPA_POOLINGS:
            raise ValueError("--vjepa_pooling must be one of {}.".format(VJEPA_POOLINGS))
        for flag, batch in (
            ("--vjepa_batch_size", vjepa_batch_size),
            ("--vjepa_internal_batch_size", vjepa_internal_batch_size),
        ):
            if type(batch) is not int or batch < 1:
                raise ValueError("{} must be a positive integer.".format(flag))
        _, _, fps_int = _FRAME_CAPTURE_SETTINGS.get(args.embodiment, _QUADRUPED_FRAME_CAPTURE)
        vjepa_anchor_stride = resolve_vjepa_anchor_stride(
            fps_int, getattr(args, "vjepa_anchor_stride", None)
        )
        vjepa_checkpoint_path = Path(getattr(args, "vjepa_checkpoint", DEFAULT_VJEPA_HEAD_PATH)).resolve()
        vjepa_head = load_vjepa_head(vjepa_checkpoint_path, expected_sha256=exp_head)
        vjepa_head_sha256 = vjepa_head.sha256
        vjepa_model_sha256 = vjepa_head.model_sha256
        if exp_model is not None and str(exp_model).strip().lower() != vjepa_model_sha256:
            raise VJEPAScorerIntegrityError("Expected V-JEPA model SHA-256 does not match the head.")
        digest_pinned = bool(exp_head and exp_model)

    timestamp = int(datetime.datetime.now().timestamp())
    if getattr(args, "run_name", None):
        exp_name = str(args.run_name)
    else:
        slurm_tag = ""
        if "SLURM_JOB_ID" in os.environ:
            slurm_tag += "j{}_".format(os.environ["SLURM_JOB_ID"])
        if "SLURM_ARRAY_TASK_ID" in os.environ:
            slurm_tag += "t{}_".format(os.environ["SLURM_ARRAY_TASK_ID"])
        exp_name = "sd{:03d}_{}{}_{}_{}".format(
            args.seed, slurm_tag, timestamp, args.embodiment, args.guidance_mode
        )
    log_dir = Path(args.exp_dir) / args.run_group / exp_name
    log_dir.parent.mkdir(parents=True, exist_ok=True)
    actual_log_dir_holder = [log_dir]
    measured_stats_holder: Dict[str, Any] = {
        "measured_train_transitions": 0,
        "measured_routed_transitions": 0,
        "measured_fallback_transitions": 0,
        "measured_behavior_warmup_transitions": 0,
        "measured_behavior_scored_transitions": 0,
        "measured_vjepa_anchor_clips": 0,
        "post_warmup_abs_raw_reward_mean": None,
        "final_effective_behavior_lambda": None,
        "mean_effective_behavior_lambda": None,
        "final_ema_raw_reward_std": None,
        "final_ema_behavior_score_std": None,
        "behavior_ratio_updates": 0,
    }

    capture_dodont_rgb = args.guidance_mode == "dodont"
    use_dino_capture = args.guidance_mode == "dino_additive"
    use_body_outcome_wrapper = (
        args.embodiment in ("cheetah", "walker")
        and args.guidance_mode not in ("framediff_additive", "dino_additive", "vjepa_additive")
    )
    make_env_fn = functools.partial(
        make_target_env,
        embodiment_name=args.embodiment,
        seed=args.seed,
        encoder=args.encoder,
        frame_stack=args.frame_stack if args.encoder else None,
        capture_dodont_rgb=capture_dodont_rgb,
        use_body_outcome_wrapper=use_body_outcome_wrapper,
        framediff_checkpoint=framediff_checkpoint_path,
        framediff_expected_sha256=framediff_sha256 if framediff_sha256 else None,
        allow_unpinned_framediff=bool(getattr(args, "allow_unpinned_framediff", False)),
        use_dino_capture=use_dino_capture,
        use_vjepa_capture=use_vjepa_capture,
        normalize_obs=normalize_obs,
        obs_mean=obs_mean,
        obs_std=obs_std,
    )

    @wrap_experiment(
        log_dir=str(log_dir),
        name=exp_name,
        archive_launch_repo=False,
    )
    def _run_experiment(ctxt: Any = None) -> Optional[BaseException]:
        if ctxt is not None and getattr(ctxt, "snapshot_dir", None):
            actual_log_dir_holder[0] = Path(ctxt.snapshot_dir)
        dowel.logger.log("ARGS: " + str(args))
        runner = OptionLocalRunner(ctxt)
        env = make_env_fn()
        example_ob = env.reset()

        if args.encoder:
            pixel_shape = env.ob_info["pixel_shape"]
            def make_enc(**kwargs: Any) -> Encoder:
                return Encoder(pixel_shape=pixel_shape, **kwargs)
            def with_enc(module: Any, enc: Any = None) -> WithEncoder:
                return WithEncoder(encoder=enc or make_enc(), module=module)
            example_enc = make_enc()
            module_obs_dim = int(
                example_enc(torch.as_tensor(example_ob).float().unsqueeze(0)).shape[-1]
            )
        else:
            pixel_shape = None
            module_obs_dim = int(env.spec.observation_space.flat_dim)
            if obs_normalizer is not None and obs_normalizer.obs_dim != module_obs_dim:
                raise ValueError(
                    "Obs normalizer obs_dim ({}) != environment observation dim ({}) for {!r}.".format(
                        obs_normalizer.obs_dim, module_obs_dim, args.embodiment
                    )
                )

        action_dim = int(env.spec.action_space.flat_dim)
        master_dims = [args.model_master_dim] * args.model_master_num_layers
        policy_q_input_dim = module_obs_dim + args.dim_option

        policy_module: Any = GaussianMLPTwoHeadedModuleEx(
            input_dim=policy_q_input_dim,
            output_dim=action_dim,
            hidden_sizes=master_dims,
            layer_normalization=False,
            max_std=np.exp(2.0),
            normal_distribution_cls=TanhNormal,
            output_w_init=functools.partial(xavier_normal_ex, gain=1.0),
            init_std=1.0,
        )
        if args.encoder:
            policy_module = with_enc(policy_module)
        option_policy = PolicyEx(
            name="option_policy",
            option_info={"dim_option": args.dim_option},
            module=policy_module,
        )

        traj_encoder: Any = GaussianMLPModuleEx(
            input_dim=module_obs_dim,
            output_dim=args.dim_option,
            hidden_sizes=master_dims,
            hidden_nonlinearity=torch.relu,
            hidden_w_init=torch.nn.init.xavier_uniform_,
            output_w_init=torch.nn.init.xavier_uniform_,
            learn_std=False,
            init_std=1.0,
            std_parameterization="exp",
            bias=True,
            spectral_normalization=0,
        )
        if args.encoder:
            traj_encoder = with_enc(traj_encoder)

        dual_lam = ParameterModule(torch.Tensor([np.log(args.dual_lam)]))

        qf1: Any = ContinuousMLPQFunctionEx(
            obs_dim=policy_q_input_dim,
            action_dim=action_dim,
            hidden_sizes=master_dims,
            hidden_nonlinearity=torch.relu,
        )
        qf2: Any = ContinuousMLPQFunctionEx(
            obs_dim=policy_q_input_dim,
            action_dim=action_dim,
            hidden_sizes=master_dims,
            hidden_nonlinearity=torch.relu,
        )
        if args.encoder:
            qf1 = with_enc(qf1)
            qf2 = with_enc(qf2)
        log_alpha = ParameterModule(torch.Tensor([np.log(args.alpha)]))

        optimizers = {
            "option_policy": torch.optim.Adam(
                [{"params": option_policy.parameters(), "lr": args.common_lr}]
            ),
            "traj_encoder": torch.optim.Adam(
                [{"params": traj_encoder.parameters(), "lr": args.common_lr}]
            ),
            "dual_lam": torch.optim.Adam(
                [{"params": dual_lam.parameters(), "lr": args.common_lr}]
            ),
            "qf": torch.optim.Adam(
                [
                    {
                        "params": list(qf1.parameters()) + list(qf2.parameters()),
                        "lr": args.common_lr,
                    }
                ]
            ),
            "log_alpha": torch.optim.Adam(
                [{"params": log_alpha.parameters(), "lr": args.common_lr}]
            ),
        }
        optimizer = OptimizerGroupWrapper(
            optimizers=optimizers, max_optimization_epochs=None
        )
        replay_buffer = SequencePathBufferEx(
            capacity_in_transitions=int(args.sac_max_buffer_size),
            pixel_shape=pixel_shape,
        )

        if args.embodiment == "cheetah":
            env_label = "dmc_cheetah"
        elif args.embodiment == "walker":
            env_label = "dmc_walker_run"
        else:
            env_label = "dmc_quadruped_" + args.embodiment
        algo = GuidedMETRA(
            guidance_mode=args.guidance_mode,
            knowledge_package=knowledge_package,
            dodont_scorer=dodont_scorer,
            dodont_scorer_sha256=dodont_sha256,
            guidance_eta=args.guidance_eta,
            guidance_beta_global=args.guidance_beta_global,
            behavior_lambda=float(scaling_cfg["behavior_lambda"]),
            behavior_ratio=scaling_cfg["behavior_ratio"],
            behavior_ratio_momentum=float(scaling_cfg["behavior_ratio_momentum"]),
            behavior_ratio_eps=float(scaling_cfg["behavior_ratio_eps"]),
            behavior_ratio_max_lambda=float(scaling_cfg["behavior_ratio_max_lambda"]),
            framediff_scorer_sha256=framediff_sha256,
            dino_scorer=dino_scorer,
            dino_scorer_sha256=dino_sha256,
            dino_backbone_sha256=dino_backbone_sha256,
            dino_batch_size=int(getattr(args, "dino_batch_size", 256)),
            vjepa_client_token=vjepa_client_token,
            vjepa_head=vjepa_head,
            vjepa_head_sha256=vjepa_head_sha256,
            vjepa_model_sha256=vjepa_model_sha256,
            vjepa_pooling=vjepa_pooling,
            vjepa_batch_size=vjepa_batch_size,
            vjepa_anchor_stride=vjepa_anchor_stride,
            env_name=env_label,
            algo="metra",
            env_spec=env.spec,
            option_policy=option_policy,
            traj_encoder=traj_encoder,
            skill_dynamics=None,
            dist_predictor=None,
            dual_lam=dual_lam,
            optimizer=optimizer,
            alpha=args.alpha,
            max_path_length=args.max_path_length,
            n_epochs_per_eval=args.n_epochs_per_eval,
            n_epochs_per_log=args.n_epochs_per_log,
            n_epochs_per_tb=args.n_epochs_per_log,
            n_epochs_per_save=args.n_epochs_per_save,
            n_epochs_per_pt_save=args.n_epochs_per_pt_save,
            n_epochs_per_pkl_update=args.n_epochs_per_eval,
            dim_option=args.dim_option,
            num_random_trajectories=args.num_random_trajectories,
            num_video_repeats=1,
            eval_record_video=0,
            video_skip_frames=1,
            eval_plot_axis=[-15.0, 15.0, -15.0, 15.0],
            name="GuidedMETRA",
            device=device,
            sample_cpu=True,
            num_train_per_epoch=1,
            sd_batch_norm=0,
            skill_dynamics_obs_dim=module_obs_dim,
            trans_minibatch_size=args.trans_minibatch_size,
            trans_optimization_epochs=args.trans_optimization_epochs,
            discount=args.sac_discount,
            discrete=discrete_flag,
            unit_length=unit_length_flag,
            qf1=qf1,
            qf2=qf2,
            log_alpha=log_alpha,
            tau=args.sac_tau,
            scale_reward=1.0,
            target_coef=1.0,
            replay_buffer=replay_buffer,
            min_buffer_size=args.sac_min_buffer_size,
            inner=1,
            num_alt_samples=100,
            split_group=65536,
            dual_reg=1,
            dual_slack=args.dual_slack,
            dual_dist=args.dual_dist,
            pixel_shape=pixel_shape,
        )

        algo.option_policy.cpu()
        sampler_cls = (
            OptionLocalSampler if args.local_sampler else OptionMultiprocessingSampler
        )
        sampler_args = {} if args.local_sampler else dict(n_thread=args.n_thread)
        runner.setup(
            algo=algo,
            env=env,
            make_env=make_env_fn,
            sampler_cls=sampler_cls,
            sampler_args=sampler_args,
            n_workers=1 if args.local_sampler else args.n_parallel,
        )
        algo.option_policy.to(device)
        try:
            runner.train(n_epochs=args.n_epochs, batch_size=args.traj_batch_size)
        except BaseException as exc:
            try:
                runner._shutdown_worker()
            finally:
                env.close()
            # Garage tears down its training logger only after the callback returns.
            return exc
        # Save exact final trained policy checkpoint matched to final measured transitions
        final_ckpt_path = actual_log_dir_holder[0] / "option_policy_final.pt"
        torch.save(
            {
                "discrete": int(algo.discrete),
                "unit_length": int(algo.unit_length),
                "dim_option": int(algo.dim_option),
                "policy": algo.option_policy,
                "normalize_obs": bool(normalize_obs),
                "obs_mean": obs_mean.astype(np.float64) if obs_mean is not None else None,
                "obs_std": obs_std.astype(np.float64) if obs_std is not None else None,
                "obs_norm_eps": float(OBS_NORM_EPS),
                "obs_normalizer_sha256": obs_normalizer_sha256 if obs_normalizer_sha256 else None,
                "obs_normalizer_embodiment": obs_normalizer_embodiment,
            },
            str(final_ckpt_path),
        )
        measured_stats_holder["measured_train_transitions"] = int(
            algo.measured_train_transitions
        )
        measured_stats_holder["measured_routed_transitions"] = int(
            algo.measured_routed_transitions
        )
        measured_stats_holder["measured_fallback_transitions"] = int(
            algo.measured_fallback_transitions
        )
        measured_stats_holder["measured_behavior_warmup_transitions"] = int(
            algo.measured_behavior_warmup_transitions
        )
        measured_stats_holder["measured_behavior_scored_transitions"] = int(
            algo.measured_behavior_scored_transitions
        )
        measured_stats_holder["measured_vjepa_anchor_clips"] = algo.measured_vjepa_anchor_clips
        measured_stats_holder["post_warmup_abs_raw_reward_mean"] = (
            algo.post_warmup_abs_raw_reward_mean
        )
        measured_stats_holder["final_effective_behavior_lambda"] = (
            algo.final_effective_behavior_lambda
        )
        measured_stats_holder["mean_effective_behavior_lambda"] = (
            algo.mean_effective_behavior_lambda
        )
        measured_stats_holder["final_ema_raw_reward_std"] = algo.final_ema_raw_reward_std
        measured_stats_holder["final_ema_behavior_score_std"] = (
            algo.final_ema_behavior_score_std
        )
        measured_stats_holder["behavior_ratio_updates"] = int(algo.behavior_ratio_updates)
        replay_keys = getattr(replay_buffer, "_buffer", {})
        measured_stats_holder["replay_has_rgb"] = any(
            key in replay_keys for key in ("dino_rgb", "vjepa_rgb")
        )
        measured_stats_holder["sac_updates_ran"] = bool(
            algo.post_warmup_abs_raw_reward_mean is not None
        )
        env.close()
        return None

    vjepa_client = None
    try:
        if use_vjepa_capture:
            vjepa_client = VJEPASidecarClient(
                getattr(args, "vjepa_python", DEFAULT_VJEPA_PYTHON),
                model_dir=getattr(args, "vjepa_model_dir", None),
                expected_model_sha256=vjepa_model_sha256,
                internal_batch_size=vjepa_internal_batch_size,
            )
            vjepa_client.__enter__()
            if vjepa_client.model_sha256 != vjepa_model_sha256:
                raise VJEPAScorerIntegrityError("V-JEPA sidecar model SHA-256 does not match the head.")
            vjepa_client_token = register_vjepa_client(vjepa_client)
        try:
            experiment_error = _run_experiment()
        finally:
            if use_vjepa_capture:
                # Garage's wrapper leaves the evaluation and plot outputs open.
                dowel_wrapper.get_logger("eval").remove_all()
                dowel_wrapper.get_logger("plot").remove_all()
        if experiment_error is not None:
            raise experiment_error
    finally:
        try:
            if vjepa_client_token is not None:
                unregister_vjepa_client(vjepa_client_token)
        finally:
            if vjepa_client is not None:
                vjepa_client.close()
    actual_log_dir = actual_log_dir_holder[0]

    # Hash all saved option_policy checkpoints so Gate 1/3/4 can bind evaluation to manifest
    ckpt_files = sorted(
        actual_log_dir.glob("option_policy*.pt"),
        key=lambda p: (
            1 if p.name == "option_policy_final.pt" else 0,
            int("".join(ch for ch in p.stem if ch.isdigit()) or "0"),
        ),
    )
    checkpoint_sha256s = {
        p.name: sha256(p.read_bytes()).hexdigest() for p in ckpt_files
    }
    latest_ckpt_name = ckpt_files[-1].name if ckpt_files else None
    latest_ckpt_sha256 = checkpoint_sha256s[latest_ckpt_name] if latest_ckpt_name else None

    configured_max_env_steps = int(
        args.n_epochs * args.traj_batch_size * args.max_path_length
    )
    measured_train_transitions = int(measured_stats_holder["measured_train_transitions"])
    measured_routed = int(measured_stats_holder["measured_routed_transitions"])
    measured_fallback = int(measured_stats_holder["measured_fallback_transitions"])
    fallback_rate = (
        float(measured_fallback / float(measured_routed))
        if measured_routed > 0
        else None
    )
    measured_beh_wu = int(measured_stats_holder["measured_behavior_warmup_transitions"])
    measured_beh_sc = int(measured_stats_holder["measured_behavior_scored_transitions"])
    behavior_warmup_rate = (
        float(measured_beh_wu / float(measured_beh_sc)) if measured_beh_sc > 0 else None
    )
    abs_raw_mean = measured_stats_holder["post_warmup_abs_raw_reward_mean"]
    rec_lambda = float(0.25 * abs_raw_mean) if abs_raw_mean is not None else None
    if args.embodiment == "cheetah":
        emb_spec_dict = {"name": "cheetah", "split": "target", "domain": "cheetah"}
    elif args.embodiment == "walker":
        emb_spec_dict = {
            "name": "walker",
            "split": "target",
            "domain": "walker",
            "task": "run",
            "action_repeat": 2,
        }
    else:
        emb_spec_dict = get_embodiment(args.embodiment).to_dict()

    if knowledge_package is not None:
        preference_source = knowledge_package.provenance.get("preference_source")
    elif use_vjepa_capture:
        preference_source = "vjepa2_{}_quad_nominal_8clips".format(vjepa_pooling)
    else:
        preference_source = {
            "dodont": "dodont_binary_clips",
            "framediff_additive": "framediff_quad_nominal_8clips",
            "dino_additive": "dinov2_quad_nominal_8clips",
        }.get(args.guidance_mode)

    manifest: Dict[str, Any] = {
        "exp_name": exp_name,
        "log_dir": str(actual_log_dir),
        "embodiment": args.embodiment,
        "embodiment_spec": emb_spec_dict,
        "guidance_mode": args.guidance_mode,
        "encoder": int(args.encoder),
        "frame_stack": int(args.frame_stack) if args.encoder else None,
        "normalizer_type": normalizer_type,
        "normalize_obs": bool(normalize_obs),
        "obs_normalizer_preset_path": (
            str(obs_normalizer_preset_path) if obs_normalizer_preset_path is not None else None
        ),
        "obs_normalizer_sha256": obs_normalizer_sha256 if obs_normalizer_sha256 else None,
        "obs_normalizer_embodiment": obs_normalizer_embodiment,
        "obs_mean": [float(v) for v in obs_mean] if obs_mean is not None else None,
        "obs_std": [float(v) for v in obs_std] if obs_std is not None else None,
        "obs_norm_eps": float(OBS_NORM_EPS),
        "dim_option": int(args.dim_option),
        "discrete": int(discrete_flag),
        "unit_length": int(unit_length_flag),
        "seed": int(args.seed),
        "n_epochs": int(args.n_epochs),
        "traj_batch_size": int(args.traj_batch_size),
        "max_path_length": int(args.max_path_length),
        "configured_max_env_steps": configured_max_env_steps,
        "measured_train_transitions": measured_train_transitions,
        "total_env_steps": measured_train_transitions,
        "measured_routed_transitions": measured_routed,
        "measured_fallback_transitions": measured_fallback,
        "fallback_rate": fallback_rate,
        "measured_behavior_warmup_transitions": measured_beh_wu,
        "measured_behavior_scored_transitions": measured_beh_sc,
        "measured_vjepa_anchor_clips": measured_stats_holder["measured_vjepa_anchor_clips"],
        "behavior_warmup_rate": behavior_warmup_rate,
        "post_warmup_abs_raw_reward_mean": abs_raw_mean,
        "recommended_behavior_lambda_25pct": rec_lambda,
        "checkpoint_sha256s": checkpoint_sha256s,
        "latest_checkpoint_file": latest_ckpt_name,
        "latest_checkpoint_sha256": latest_ckpt_sha256,
        "guidance_eta": float(args.guidance_eta),
        "guidance_beta_global": float(args.guidance_beta_global),
        "behavior_scaling_mode": str(scaling_cfg["behavior_scaling_mode"]),
        "behavior_lambda": float(scaling_cfg["behavior_lambda"]),
        "behavior_ratio": scaling_cfg["behavior_ratio"],
        "behavior_ratio_momentum": float(scaling_cfg["behavior_ratio_momentum"]),
        "behavior_ratio_eps": float(scaling_cfg["behavior_ratio_eps"]),
        "behavior_ratio_max_lambda": float(scaling_cfg["behavior_ratio_max_lambda"]),
        "final_effective_behavior_lambda": measured_stats_holder[
            "final_effective_behavior_lambda"
        ],
        "mean_effective_behavior_lambda": measured_stats_holder[
            "mean_effective_behavior_lambda"
        ],
        "final_ema_raw_reward_std": measured_stats_holder["final_ema_raw_reward_std"],
        "final_ema_behavior_score_std": measured_stats_holder[
            "final_ema_behavior_score_std"
        ],
        "behavior_ratio_updates": int(measured_stats_holder["behavior_ratio_updates"]),
        "framediff_checkpoint_path": (
            str(framediff_checkpoint_path) if framediff_checkpoint_path is not None else None
        ),
        "framediff_scorer_sha256": framediff_sha256,
        "dino_checkpoint_path": (
            str(dino_checkpoint_path) if dino_checkpoint_path is not None else None
        ),
        "dino_scorer_sha256": dino_sha256,
        "dino_backbone_path": (
            str(dino_backbone_path) if dino_backbone_path is not None else None
        ),
        "dino_backbone_sha256": dino_backbone_sha256,
        "vjepa_checkpoint_path": str(vjepa_checkpoint_path) if vjepa_checkpoint_path else None,
        "vjepa_head_sha256": vjepa_head_sha256,
        "vjepa_model_sha256": vjepa_model_sha256,
        "vjepa_pooling": vjepa_pooling if use_vjepa_capture else None,
        "vjepa_anchor_stride": vjepa_anchor_stride,
        "vjepa_batch_size": vjepa_batch_size if use_vjepa_capture else None,
        "vjepa_internal_batch_size": vjepa_internal_batch_size if use_vjepa_capture else None,
        "replay_has_rgb": measured_stats_holder["replay_has_rgb"],
        "ready_bundle_sha256": verified_ready_bundle_sha256,
        "execution_env": {
            "device": str(device.type),
            "n_parallel": int(args.n_parallel),
            "local_sampler": bool(args.local_sampler),
            "start_method": str(mp.get_start_method(allow_none=True) or ""),
            "mujoco_gl": str(os.environ.get("MUJOCO_GL", "")).lower(),
            "replay_has_rgb": bool(measured_stats_holder.get("replay_has_rgb", False)),
            "sac_updates_ran": bool(measured_stats_holder.get("sac_updates_ran", False)),
            "vjepa_batch_size": vjepa_batch_size if use_vjepa_capture else None,
            "vjepa_pooling": vjepa_pooling if use_vjepa_capture else None,
            "vjepa_anchor_stride": vjepa_anchor_stride,
            "dino_batch_size": (
                int(getattr(args, "dino_batch_size", 256))
                if args.guidance_mode == "dino_additive"
                else None
            ),
        },
        "action_repeat": 2,
        "resolved_training_config": {
            "encoder": int(args.encoder),
            "normalizer_type": normalizer_type,
            "dim_option": int(args.dim_option),
            "discrete": int(discrete_flag),
            "unit_length": int(unit_length_flag),
            "max_path_length": int(args.max_path_length),
            "n_epochs": int(args.n_epochs),
            "traj_batch_size": int(args.traj_batch_size),
            "trans_minibatch_size": int(args.trans_minibatch_size),
            "trans_optimization_epochs": int(args.trans_optimization_epochs),
            "sac_min_buffer_size": int(args.sac_min_buffer_size),
            "sac_max_buffer_size": int(args.sac_max_buffer_size),
            "model_master_dim": int(args.model_master_dim),
            "model_master_num_layers": int(args.model_master_num_layers),
            "common_lr": float(args.common_lr),
            "alpha": float(args.alpha),
            "sac_tau": float(args.sac_tau),
            "sac_discount": float(args.sac_discount),
            "dual_lam": float(args.dual_lam),
            "dual_slack": float(args.dual_slack),
            "dual_dist": str(args.dual_dist),
            "n_epochs_per_eval": int(args.n_epochs_per_eval),
            "n_epochs_per_log": int(args.n_epochs_per_log),
            "n_epochs_per_save": int(args.n_epochs_per_save),
            "n_epochs_per_pt_save": int(args.n_epochs_per_pt_save),
            "num_random_trajectories": int(args.num_random_trajectories),
            "use_gpu": int(args.use_gpu),
            "n_parallel": int(args.n_parallel),
            "n_thread": int(args.n_thread),
            "local_sampler": bool(args.local_sampler),
            "action_repeat": 2,
        },
        "package_path": str(args.knowledge_package) if args.knowledge_package else None,
        "package_sha256": package_sha256,
        "dodont_scorer_sha256": dodont_sha256,
        "digest_pinned": bool(digest_pinned),
        "preference_source": preference_source,
        "active_phases": (
            dict(knowledge_package.active_phases)
            if knowledge_package is not None
            else None
        ),
    }
    manifest_path = actual_log_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    mp.set_start_method("spawn", force=True)
    args = build_argparser().parse_args()
    manifest = run_online_training(args)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
