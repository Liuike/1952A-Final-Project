"""M6 GuidedMETRA: Vanilla METRA, Frozen DoDont Baseline & Hierarchical DoDont.

Subclasses official METRA (Project Idea-code/METRA/iod/metra.py) without
modifying upstream METRA files. Enforces all scientific invariants:
  - METRA traj_encoder (phi_theta) and dual_lam constraint remain 100% unchanged.
  - Multiplicative reward modulation w_t * r_M (detached) is applied to SAC only.
  - Offline knowledge package / DoDontScorer parameters are strictly frozen and
    verified absent from all online optimizers.
  - Incoming rollout fragments are sorted by (episode_uid, episode_step) and
    routed sequentially with persistent per-episode FSM state across mid-episode
    sampler cutoffs, evicting only on explicit episode_terminated or LRU cap.
"""

from collections import OrderedDict, deque
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from iod.metra import METRA
from hierarchical_dodont.dataset import IDX_TO_PHASE, PHASES
from hierarchical_dodont.dino_scorer import score_dino_epoch_paths
from hierarchical_dodont.dodont_bridge import DoDontScorer, score_rgb_pairs
from hierarchical_dodont.knowledge_package import FrozenKnowledgePackage
from hierarchical_dodont.router import FSMState
from hierarchical_dodont.vjepa_scorer import (
    VJEPA_POOLINGS,
    get_vjepa_client,
    score_vjepa_epoch_paths,
)


VALID_GUIDANCE_MODES = (
    "metra",
    "dodont",
    "hierarchical_dodont",
    "framediff_additive",
    "dino_additive",
    "vjepa_additive",
)
ADDITIVE_GUIDANCE_MODES = ("framediff_additive", "dino_additive", "vjepa_additive")
MIN_BEHAVIOR_RATIO_MOMENTUM = 1e-6


def _compute_capped_ratio_lambda(
    ratio: float,
    raw_std: float,
    denom: float,
    max_lambda: float,
) -> float:
    """Compute min(ratio * raw_std / denom, max_lambda) without intermediate overflow."""
    if raw_std < 0.0 or not math.isfinite(raw_std):
        raise RuntimeError("Invalid raw_std for ratio scaling: {!r}.".format(raw_std))
    if denom <= 0.0 or not math.isfinite(denom):
        raise RuntimeError("Invalid denominator for ratio scaling: {!r}.".format(denom))
    if ratio <= 0.0 or not math.isfinite(ratio):
        raise RuntimeError("Invalid ratio for ratio scaling: {!r}.".format(ratio))
    if max_lambda <= 0.0 or not math.isfinite(max_lambda):
        raise RuntimeError("Invalid max_lambda for ratio scaling: {!r}.".format(max_lambda))
    if raw_std == 0.0:
        return 0.0

    m_rho, e_rho = math.frexp(ratio)
    m_raw, e_raw = math.frexp(raw_std)
    m_den, e_den = math.frexp(denom)
    m_cap, e_cap = math.frexp(max_lambda)

    # All mantissas are in [0.5, 1.0), so q_m is strictly in (0.25, 2.0).
    q_m = (m_rho * m_raw) / m_den
    q_m_norm, dq = math.frexp(q_m)
    q_e = e_rho + e_raw - e_den + dq

    if q_e > e_cap or (q_e == e_cap and q_m_norm >= m_cap):
        return float(max_lambda)
    if q_e < -1074:
        return 0.0
    return min(float(math.ldexp(q_m_norm, q_e)), float(max_lambda))


def validate_behavior_scaling_config(
    *,
    guidance_mode: str,
    behavior_lambda: float = 0.0,
    behavior_ratio: Optional[float] = None,
    behavior_ratio_momentum: float = 0.005,
    behavior_ratio_eps: float = 1e-4,
    behavior_ratio_max_lambda: float = 10.0,
) -> Dict[str, Any]:
    """Fail-closed validation of fixed-lambda vs dimensionless-ratio additive scaling."""
    if guidance_mode not in VALID_GUIDANCE_MODES:
        raise ValueError(
            "guidance_mode must be one of {}, got {!r}.".format(
                VALID_GUIDANCE_MODES, guidance_mode
            )
        )
    lam = float(behavior_lambda)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(
            "behavior_lambda must be finite and >= 0.0, got {!r}.".format(behavior_lambda)
        )
    mom = float(behavior_ratio_momentum)
    if not math.isfinite(mom) or mom < MIN_BEHAVIOR_RATIO_MOMENTUM or mom > 1.0:
        raise ValueError(
            "behavior_ratio_momentum must be finite and in [{}, 1.0], got {!r}.".format(
                MIN_BEHAVIOR_RATIO_MOMENTUM, behavior_ratio_momentum
            )
        )
    eps = float(behavior_ratio_eps)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(
            "behavior_ratio_eps must be finite and > 0.0, got {!r}.".format(
                behavior_ratio_eps
            )
        )
    max_lam = float(behavior_ratio_max_lambda)
    if not math.isfinite(max_lam) or max_lam <= 0.0:
        raise ValueError(
            "behavior_ratio_max_lambda must be finite and > 0.0, got {!r}.".format(
                behavior_ratio_max_lambda
            )
        )
    ratio: Optional[float] = None
    if behavior_ratio is not None:
        ratio = float(behavior_ratio)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(
                "behavior_ratio must be finite and > 0.0 when provided, got {!r}.".format(
                    behavior_ratio
                )
            )

    if guidance_mode in ADDITIVE_GUIDANCE_MODES:
        has_lam = lam > 0.0
        has_ratio = ratio is not None
        if has_lam and has_ratio:
            raise ValueError(
                "Specify exactly one of behavior_lambda (> 0) or behavior_ratio (> 0) "
                "for guidance_mode={!r}, got both (behavior_lambda={!r}, behavior_ratio={!r}).".format(
                    guidance_mode, behavior_lambda, behavior_ratio
                )
            )
        if not has_lam and not has_ratio:
            raise ValueError(
                "Additive guidance_mode={!r} requires either behavior_lambda > 0.0 or "
                "behavior_ratio > 0.0, got behavior_lambda={!r}, behavior_ratio={!r}.".format(
                    guidance_mode, behavior_lambda, behavior_ratio
                )
            )
        scaling_mode = "ratio_ema_std" if has_ratio else "fixed_lambda"
    else:
        if ratio is not None:
            raise ValueError(
                "behavior_ratio is only supported for additive guidance modes {}, "
                "got guidance_mode={!r}, behavior_ratio={!r}.".format(
                    ADDITIVE_GUIDANCE_MODES, guidance_mode, behavior_ratio
                )
            )
        scaling_mode = "none"

    return {
        "behavior_lambda": lam,
        "behavior_ratio": ratio,
        "behavior_ratio_momentum": mom,
        "behavior_ratio_eps": eps,
        "behavior_ratio_max_lambda": max_lam,
        "behavior_scaling_mode": scaling_mode,
    }


class GuidedMETRA(METRA):
    """METRA subclass adding frozen DoDont, Hierarchical DoDont, and additive behavior guidance."""

    def __init__(
        self,
        *,
        guidance_mode: str = "metra",
        knowledge_package: Optional[FrozenKnowledgePackage] = None,
        dodont_scorer: Optional[DoDontScorer] = None,
        dodont_scorer_sha256: str = "",
        guidance_eta: float = 1.0,
        guidance_beta_global: float = 0.0,
        behavior_lambda: float = 0.0,
        behavior_ratio: Optional[float] = None,
        behavior_ratio_momentum: float = 0.005,
        behavior_ratio_eps: float = 1e-4,
        behavior_ratio_max_lambda: float = 10.0,
        framediff_scorer_sha256: str = "",
        dino_scorer: Optional[Any] = None,
        dino_scorer_sha256: str = "",
        dino_backbone_sha256: str = "",
        dino_batch_size: int = 256,
        vjepa_client_token: Optional[str] = None,
        vjepa_head: Optional[Any] = None,
        vjepa_pooling: str = "center_gauss",
        vjepa_head_sha256: str = "",
        vjepa_model_sha256: str = "",
        vjepa_batch_size: int = 16,
        vjepa_anchor_stride: Optional[int] = None,
        max_live_episodes: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        scaling_cfg = validate_behavior_scaling_config(
            guidance_mode=guidance_mode,
            behavior_lambda=behavior_lambda,
            behavior_ratio=behavior_ratio,
            behavior_ratio_momentum=behavior_ratio_momentum,
            behavior_ratio_eps=behavior_ratio_eps,
            behavior_ratio_max_lambda=behavior_ratio_max_lambda,
        )
        self.guidance_mode = guidance_mode
        self.guidance_eta = float(guidance_eta)
        self.guidance_beta_global = float(guidance_beta_global)
        self.behavior_lambda = float(scaling_cfg["behavior_lambda"])
        self.behavior_ratio: Optional[float] = scaling_cfg["behavior_ratio"]
        self.behavior_ratio_momentum = float(scaling_cfg["behavior_ratio_momentum"])
        self.behavior_ratio_eps = float(scaling_cfg["behavior_ratio_eps"])
        self.behavior_ratio_max_lambda = float(scaling_cfg["behavior_ratio_max_lambda"])
        self.behavior_scaling_mode = str(scaling_cfg["behavior_scaling_mode"])
        self.framediff_scorer_sha256 = str(framediff_scorer_sha256)
        self.dino_scorer = dino_scorer
        self.dino_scorer_sha256 = str(dino_scorer_sha256)
        self.dino_backbone_sha256 = str(dino_backbone_sha256)
        self.dino_batch_size = int(dino_batch_size)
        self._last_dino_static_mean: float = 0.0
        self._last_dino_motion_mean: float = 0.0
        if vjepa_client_token is not None and not isinstance(vjepa_client_token, str):
            raise TypeError("vjepa_client_token must be a registry token string.")
        self._vjepa_client_token = vjepa_client_token
        self.vjepa_head = vjepa_head
        self.vjepa_pooling = vjepa_pooling
        self.vjepa_head_sha256 = str(vjepa_head_sha256)
        self.vjepa_model_sha256 = str(vjepa_model_sha256)
        self.vjepa_batch_size = vjepa_batch_size
        self.vjepa_anchor_stride = vjepa_anchor_stride
        self._last_vjepa_static_mean: float = 0.0
        self._last_vjepa_motion_mean: float = 0.0
        self._last_vjepa_anchor_clips: int = 0
        self.max_live_episodes = (
            int(max_live_episodes) if max_live_episodes is not None else None
        )

        self.knowledge_package = knowledge_package
        self.dodont_scorer = dodont_scorer
        self.dodont_scorer_sha256 = str(dodont_scorer_sha256)

        if self.guidance_mode == "hierarchical_dodont":
            if self.knowledge_package is None:
                raise ValueError(
                    "knowledge_package is required when guidance_mode='hierarchical_dodont'."
                )
            self.knowledge_package.verify_frozen()
            self._window_size = int(self.knowledge_package.phase_rule_config.window_size)
        elif self.guidance_mode == "dodont":
            if self.dodont_scorer is None:
                raise ValueError(
                    "dodont_scorer is required when guidance_mode='dodont'."
                )
            self.dodont_scorer.eval().requires_grad_(False)
            self._window_size = 1
        elif self.guidance_mode in ADDITIVE_GUIDANCE_MODES:
            if self.guidance_mode == "dino_additive":
                if self.dino_scorer is None:
                    raise ValueError(
                        "dino_scorer is required when guidance_mode='dino_additive'."
                    )
                self.dino_scorer.eval().requires_grad_(False)
            elif self.guidance_mode == "vjepa_additive":
                if self.vjepa_head is None or not self._vjepa_client_token:
                    raise ValueError("V-JEPA guidance requires a head and a sidecar registry token.")
                if self.vjepa_pooling not in VJEPA_POOLINGS:
                    raise ValueError("vjepa_pooling must be one of {}.".format(VJEPA_POOLINGS))
                self.vjepa_head.eval().requires_grad_(False)
            self._window_size = 1
        else:
            self._window_size = 1

        # Fragment-safe live cache keyed by episode_uid
        self._episode_router_cache: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
        # Exact measured training counters (updated strictly on training rollouts, never eval)
        self.measured_train_transitions: int = 0
        self.measured_routed_transitions: int = 0
        self.measured_fallback_transitions: int = 0
        self.measured_behavior_warmup_transitions: int = 0
        self.measured_behavior_scored_transitions: int = 0
        self.measured_vjepa_anchor_clips: int = 0
        self._post_warmup_abs_raw_r_sum: float = 0.0
        self._post_warmup_abs_raw_r_count: int = 0
        # Bias-corrected slow-EMA std scaling state (detached, SAC-only)
        self._ema_raw_r_std_num: float = 0.0
        self._ema_b_score_std_num: float = 0.0
        self._behavior_ratio_updates: int = 0
        self._last_effective_behavior_lambda: Optional[float] = (
            float(self.behavior_lambda) if self.behavior_scaling_mode == "fixed_lambda" else None
        )
        self._last_ema_raw_r_std: Optional[float] = None
        self._last_ema_b_score_std: Optional[float] = None
        self._eff_lambda_sum: float = 0.0
        self._eff_lambda_count: int = 0
        self._verify_frozen_excluded_from_optimizers()

    def _verify_frozen_excluded_from_optimizers(self) -> None:
        """Fail fast if any frozen offline parameter leaked into online optimizers."""
        frozen_ids = set()
        if self.knowledge_package is not None:
            self.knowledge_package.verify_frozen()
            for mod in (
                self.knowledge_package.manifold,
                self.knowledge_package.experts,
                self.knowledge_package.stage_classifier,
            ):
                for p in mod.parameters():
                    frozen_ids.add(id(p))
        if self.dodont_scorer is not None:
            for p in self.dodont_scorer.parameters():
                if p.requires_grad:
                    raise RuntimeError("dodont_scorer parameter has requires_grad=True.")
                frozen_ids.add(id(p))
        if self.dino_scorer is not None:
            for p in self.dino_scorer.parameters():
                if p.requires_grad:
                    raise RuntimeError("dino_scorer parameter has requires_grad=True.")
                frozen_ids.add(id(p))
        if getattr(self, "vjepa_head", None) is not None:
            for p in self.vjepa_head.parameters():
                if p.requires_grad:
                    raise RuntimeError("vjepa_head parameter has requires_grad=True.")
                frozen_ids.add(id(p))

        if not frozen_ids:
            return

        for mname, mod in self.param_modules.items():
            for p in mod.parameters():
                if id(p) in frozen_ids:
                    raise RuntimeError(
                        "Frozen offline parameter leaked into param_modules[{!r}].".format(
                            mname
                        )
                    )
        for opt_key, opt in self._optimizer._optimizers.items():
            for group in opt.param_groups:
                for p in group["params"]:
                    if id(p) in frozen_ids:
                        raise RuntimeError(
                            "Frozen offline parameter leaked into optimizer[{!r}].".format(
                                opt_key
                            )
                        )

    def reset_router_cache(self) -> None:
        self._episode_router_cache.clear()

    def _score_hierarchical_path(self, path: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Advance frozen (E -> OOD/Router FSM -> Calibrated Experts) in exact episode order."""
        assert self.knowledge_package is not None
        env_infos = path["env_infos"]
        ep_uids = np.asarray(env_infos["episode_uid"], dtype=np.int64).reshape(-1)
        ep_steps = np.asarray(env_infos["episode_step"], dtype=np.int64).reshape(-1)
        ep_terms = np.asarray(env_infos["episode_terminated"], dtype=np.bool_).reshape(-1)
        c_prev = np.asarray(env_infos["canonical_prev"], dtype=np.float32)
        m_prev = np.asarray(env_infos["canonical_mask_prev"], dtype=np.float32)
        c_next = np.asarray(env_infos["canonical_next"], dtype=np.float32)
        m_next = np.asarray(env_infos["canonical_mask_next"], dtype=np.float32)

        T = len(ep_steps)
        if T == 0:
            raise ValueError("Empty path passed to _score_hierarchical_path.")
        uid = int(ep_uids[0])
        if not np.all(ep_uids == uid):
            raise ValueError(
                "Path mixes multiple episode_uids ({}) inside a single trajectory.".format(
                    np.unique(ep_uids).tolist()
                )
            )
        if T > 1 and not np.all(np.diff(ep_steps) == 1):
            raise ValueError(
                "Non-contiguous episode_step sequence in path for episode {}: {}.".format(
                    uid, ep_steps[:10].tolist()
                )
            )

        W = self._window_size
        start_step = int(ep_steps[0])
        if start_step == 0:
            feat_buf = deque([c_prev[0].copy()], maxlen=W)
            mask_buf = deque([m_prev[0].copy()], maxlen=W)
            fsm_state = FSMState()
        else:
            cached = self._episode_router_cache.get(uid)
            if cached is None:
                raise RuntimeError(
                    "Mid-episode fragment for episode_uid={} starting at step {} arrived "
                    "without prior cached router state.".format(uid, start_step)
                )
            if int(cached["last_step"]) + 1 != start_step:
                raise RuntimeError(
                    "Fragment step discontinuity for episode_uid={}: cached last_step={}, "
                    "incoming start_step={}.".format(uid, cached["last_step"], start_step)
                )
            feat_buf = cached["feat_buf"]
            mask_buf = cached["mask_buf"]
            fsm_state = cached["fsm_state"]
            self._episode_router_cache.move_to_end(uid)

        weights = np.ones(T, dtype=np.float32)
        confs = np.zeros(T, dtype=np.float32)
        p_mixes = np.zeros(T, dtype=np.float32)
        phases = np.full(T, -1, dtype=np.int64)
        fallbacks = np.zeros(T, dtype=np.float32)
        unknowns = np.zeros(T, dtype=np.float32)
        hard_oods = np.zeros(T, dtype=np.float32)

        for t in range(T):
            feat_buf.append(c_next[t].copy())
            mask_buf.append(m_next[t].copy())
            # Left-pad with oldest frame in buffer (guaranteed step 0 when step < W - 1)
            if len(feat_buf) < W:
                pad_count = W - len(feat_buf)
                win_feats = np.stack([feat_buf[0]] * pad_count + list(feat_buf), axis=0)
                win_masks = np.stack([mask_buf[0]] * pad_count + list(mask_buf), axis=0)
            else:
                win_feats = np.stack(list(feat_buf), axis=0)
                win_masks = np.stack(list(mask_buf), axis=0)

            fsm_state, g_info = self.knowledge_package.compute_step_guidance(
                win_feats,
                win_masks,
                fsm_state,
                eta=self.guidance_eta,
                beta_global=self.guidance_beta_global,
            )
            weights[t] = float(g_info["weight"])
            confs[t] = float(g_info["confidence"])
            p_mixes[t] = float(g_info["p_mix"])
            phases[t] = int(g_info["phase_idx"])
            fallbacks[t] = 1.0 if g_info["is_fallback"] else 0.0
            unknowns[t] = 1.0 if g_info["is_unknown"] else 0.0
            hard_oods[t] = 1.0 if g_info["is_hard_ood"] else 0.0

        # Evict ONLY on explicit environment termination (NOT on sampler-only cuts!).
        # Never silently drop a live episode that may still resume; fail fast if an
        # explicit max_live_episodes bound is breached.
        if bool(ep_terms[-1]):
            self._episode_router_cache.pop(uid, None)
        else:
            if (
                self.max_live_episodes is not None
                and uid not in self._episode_router_cache
                and len(self._episode_router_cache) >= self.max_live_episodes
            ):
                raise RuntimeError(
                    "Live episode router cache reached max_live_episodes={} without "
                    "explicit episode_terminated events; refusing to silently evict "
                    "active episode state.".format(self.max_live_episodes)
                )
            self._episode_router_cache[uid] = {
                "last_step": int(ep_steps[-1]),
                "feat_buf": feat_buf,
                "mask_buf": mask_buf,
                "fsm_state": fsm_state,
            }
            self._episode_router_cache.move_to_end(uid)

        return {
            "guidance_weights": weights,
            "router_confs": confs,
            "router_p_mix": p_mixes,
            "router_phases": phases,
            "router_fallbacks": fallbacks,
            "router_unknowns": unknowns,
            "router_hard_oods": hard_oods,
        }

    def _score_dodont_path(self, path: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Score adjacent rendered RGB pairs using frozen DoDontScorer -> w_t = p_hat."""
        assert self.dodont_scorer is not None
        env_infos = path["env_infos"]
        if "dodont_rgb_prev" not in env_infos or "dodont_rgb_next" not in env_infos:
            raise KeyError(
                "dodont_rgb_prev/dodont_rgb_next missing from env_infos; enable "
                "capture_dodont_rgb=True in CanonicalInfoWrapper for guidance_mode='dodont'."
            )
        rgb_prev = np.asarray(env_infos["dodont_rgb_prev"], dtype=np.uint8)
        rgb_next = np.asarray(env_infos["dodont_rgb_next"], dtype=np.uint8)
        probs = score_rgb_pairs(
            self.dodont_scorer,
            rgb_prev,
            rgb_next,
            device=str(self.device),
        )
        T = len(probs)
        return {
            "guidance_weights": probs.astype(np.float32),
            "router_confs": np.ones(T, dtype=np.float32),
            "router_p_mix": probs.astype(np.float32),
            "router_phases": np.full(T, -1, dtype=np.int64),
            "router_fallbacks": np.zeros(T, dtype=np.float32),
            "router_unknowns": np.zeros(T, dtype=np.float32),
            "router_hard_oods": np.zeros(T, dtype=np.float32),
        }

    def _sort_paths_by_episode(self, paths: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not paths:
            return paths
        if all(
            "env_infos" in p
            and "episode_uid" in p["env_infos"]
            and "episode_step" in p["env_infos"]
            for p in paths
        ):
            return sorted(
                paths,
                key=lambda p: (
                    int(np.asarray(p["env_infos"]["episode_uid"]).reshape(-1)[0]),
                    int(np.asarray(p["env_infos"]["episode_step"]).reshape(-1)[0]),
                ),
            )
        return paths

    def process_samples(self, paths: List[Dict[str, Any]]) -> Dict[str, List[np.ndarray]]:
        """Score rollouts before building transition data in the original path order."""
        path_list = list(paths)

        # For dino_additive, pop raw RGB from env_infos BEFORE super().process_samples()
        # and run bounded GPU microbatches once per epoch, injecting scalar rewards only.
        if self.guidance_mode == "dino_additive" and path_list:
            assert self.dino_scorer is not None
            dino_stats = score_dino_epoch_paths(
                self.dino_scorer,
                path_list,
                device=torch.device(self.device),
                batch_size=self.dino_batch_size,
            )
            self._last_dino_static_mean = float(dino_stats["dino_static_mean"])
            self._last_dino_motion_mean = float(dino_stats["dino_motion_mean"])
            for p in path_list:
                if "dino_rgb" in p.get("env_infos", {}):
                    raise RuntimeError("dino_rgb leaked past epoch scoring into path env_infos.")
        if self.guidance_mode == "vjepa_additive" and path_list:
            assert self._vjepa_client_token is not None and self.vjepa_head is not None
            vjepa_stats = score_vjepa_epoch_paths(
                get_vjepa_client(self._vjepa_client_token),
                self.vjepa_head,
                path_list,
                pooling=self.vjepa_pooling,
                batch_size=self.vjepa_batch_size,
                anchor_stride=self.vjepa_anchor_stride,
            )
            self._last_vjepa_static_mean = float(vjepa_stats["vjepa_static_mean"])
            self._last_vjepa_motion_mean = float(vjepa_stats["vjepa_motion_mean"])
            self._last_vjepa_anchor_clips = int(vjepa_stats["vjepa_anchor_clips"])
            if any("vjepa_rgb" in p["env_infos"] for p in path_list):
                raise RuntimeError("vjepa_rgb leaked past epoch scoring into path env_infos.")

        data = super().process_samples(path_list)
        for rgb_key in ("dino_rgb", "vjepa_rgb"):
            if rgb_key in data:
                raise RuntimeError("{} must never enter replay data.".format(rgb_key))

        # Pre-score hierarchical fragments in chronological (episode_uid, episode_step) order
        # and map results back to original indices so replay insertion order is unchanged.
        hier_results: Dict[int, Dict[str, np.ndarray]] = {}
        if self.guidance_mode == "hierarchical_dodont" and path_list:
            indexed = list(enumerate(path_list))
            if all(
                "env_infos" in p
                and "episode_uid" in p["env_infos"]
                and "episode_step" in p["env_infos"]
                for _, p in indexed
            ):
                indexed.sort(
                    key=lambda item: (
                        int(np.asarray(item[1]["env_infos"]["episode_uid"]).reshape(-1)[0]),
                        int(np.asarray(item[1]["env_infos"]["episode_step"]).reshape(-1)[0]),
                    )
                )
            for orig_idx, path in indexed:
                hier_results[orig_idx] = self._score_hierarchical_path(path)

        for orig_idx, path in enumerate(path_list):
            T = len(path["actions"])
            env_infos = path.get("env_infos", {})

            if "episode_uid" in env_infos and "episode_step" in env_infos:
                data["episode_uid"].append(
                    np.asarray(env_infos["episode_uid"], dtype=np.int64).reshape(-1)
                )
                data["episode_step"].append(
                    np.asarray(env_infos["episode_step"], dtype=np.int64).reshape(-1)
                )
            if "episode_terminated" in env_infos:
                data["episode_terminated"].append(
                    np.asarray(env_infos["episode_terminated"], dtype=np.bool_).reshape(-1)
                )
            if "canonical_next" in env_infos:
                data["canonical_next"].append(
                    np.asarray(env_infos["canonical_next"], dtype=np.float32)
                )
                data["canonical_mask_next"].append(
                    np.asarray(env_infos["canonical_mask_next"], dtype=np.float32)
                )

            if self.guidance_mode == "hierarchical_dodont":
                g = hier_results[orig_idx]
            elif self.guidance_mode == "dodont":
                g = self._score_dodont_path(path)
            elif self.guidance_mode in ADDITIVE_GUIDANCE_MODES:
                if "behavior_score" not in env_infos:
                    raise KeyError(
                        "behavior_score missing from env_infos; wrap env with "
                        "the capture or scoring wrapper for guidance_mode={!r}.".format(
                            self.guidance_mode
                        )
                    )
                b_scores = np.asarray(env_infos["behavior_score"], dtype=np.float32).reshape(-1)
                if b_scores.shape != (T,) or not bool(np.all(np.isfinite(b_scores))):
                    raise ValueError(
                        "Invalid behavior_score array: expected finite shape ({},), got {}.".format(
                            T, b_scores.shape
                        )
                    )
                b_probs = np.asarray(
                    env_infos.get("behavior_prob", 0.5 * (b_scores + 1.0)), dtype=np.float32
                ).reshape(-1)
                b_warmups = np.asarray(
                    env_infos.get("behavior_warmup", np.zeros(T, dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
                if b_probs.shape != (T,) or b_warmups.shape != (T,):
                    raise ValueError(
                        "Shape mismatch in behavior_prob/behavior_warmup for T={}.".format(T)
                    )
                g = {
                    "behavior_score": b_scores,
                    "behavior_prob": b_probs,
                    "behavior_warmup": b_warmups,
                }
                if self.guidance_mode == "vjepa_additive":
                    g["vjepa_is_anchor"] = env_infos["vjepa_is_anchor"]
            else:
                g = {
                    "guidance_weights": np.ones(T, dtype=np.float32),
                    "router_confs": np.zeros(T, dtype=np.float32),
                    "router_p_mix": np.zeros(T, dtype=np.float32),
                    "router_phases": np.full(T, -1, dtype=np.int64),
                    "router_fallbacks": np.ones(T, dtype=np.float32),
                    "router_unknowns": np.ones(T, dtype=np.float32),
                    "router_hard_oods": np.zeros(T, dtype=np.float32),
                }

            for k, arr in g.items():
                data[k].append(arr)

        return data

    def _train_once_inner(self, path_data: Dict[str, List[np.ndarray]]) -> Dict[str, torch.Tensor]:
        """Record exact measured training transition & routing counts before replay/updates."""
        if "actions" in path_data:
            n_trans = sum(int(len(a)) for a in path_data["actions"])
            self.measured_train_transitions += n_trans
        if "router_fallbacks" in path_data:
            fb_total = sum(int(np.sum(np.asarray(fb) > 0.5)) for fb in path_data["router_fallbacks"])
            rt_total = sum(int(len(fb)) for fb in path_data["router_fallbacks"])
            self.measured_fallback_transitions += fb_total
            self.measured_routed_transitions += rt_total
        if "behavior_warmup" in path_data:
            wu_total = sum(int(np.sum(np.asarray(w) > 0.5)) for w in path_data["behavior_warmup"])
            sc_total = sum(int(len(w)) for w in path_data["behavior_warmup"])
            self.measured_behavior_warmup_transitions += wu_total
            self.measured_behavior_scored_transitions += sc_total
        # METRA also calls process_samples for evaluation. Count only training paths,
        # and keep these accounting flags out of replay.
        if "vjepa_is_anchor" in path_data:
            anchors = path_data.pop("vjepa_is_anchor")
            self.measured_vjepa_anchor_clips += sum(int(np.count_nonzero(a)) for a in anchors)
        return super()._train_once_inner(path_data)

    @property
    def post_warmup_abs_raw_reward_mean(self) -> Optional[float]:
        if self._post_warmup_abs_raw_r_count <= 0:
            return None
        return float(self._post_warmup_abs_raw_r_sum / float(self._post_warmup_abs_raw_r_count))

    @property
    def final_effective_behavior_lambda(self) -> Optional[float]:
        return self._last_effective_behavior_lambda

    @property
    def mean_effective_behavior_lambda(self) -> Optional[float]:
        if self._eff_lambda_count <= 0:
            return None
        return float(self._eff_lambda_sum / float(self._eff_lambda_count))

    @property
    def final_ema_raw_reward_std(self) -> Optional[float]:
        return self._last_ema_raw_r_std

    @property
    def final_ema_behavior_score_std(self) -> Optional[float]:
        return self._last_ema_b_score_std

    @property
    def behavior_ratio_updates(self) -> int:
        return int(self._behavior_ratio_updates)

    def _apply_guidance_to_sac_rewards(
        self,
        tensors: Dict[str, torch.Tensor],
        v: Dict[str, torch.Tensor],
    ) -> None:
        """Apply detached SAC reward guidance (multiplicative or additive) + signed logs."""
        raw_r = v["rewards"]
        pos_mask = raw_r > 0
        neg_mask = raw_r < 0

        abs_raw_r = raw_r.abs()
        self._post_warmup_abs_raw_r_sum += float(abs_raw_r.sum().item())
        self._post_warmup_abs_raw_r_count += int(raw_r.numel())

        tensors["PureRewardAbsMean"] = abs_raw_r.mean()
        tensors["PureRewardFracPos"] = pos_mask.float().mean()
        tensors["PureRewardFracNeg"] = neg_mask.float().mean()
        tensors["PureRewardPosMean"] = (
            raw_r[pos_mask].mean()
            if bool(pos_mask.any())
            else torch.tensor(0.0, device=raw_r.device)
        )
        tensors["PureRewardNegMean"] = (
            raw_r[neg_mask].mean()
            if bool(neg_mask.any())
            else torch.tensor(0.0, device=raw_r.device)
        )

        if self.guidance_mode in ADDITIVE_GUIDANCE_MODES:
            if "behavior_score" not in v:
                raise KeyError(
                    "behavior_score missing from replay batch in guidance_mode={!r}.".format(
                        self.guidance_mode
                    )
                )
            if raw_r.ndim != 1:
                raise ValueError(
                    "Expected rank-1 raw rewards tensor (B,), got shape {}.".format(
                        tuple(raw_r.shape)
                    )
                )
            raw_b = v["behavior_score"].detach().to(raw_r.dtype)
            if raw_b.ndim == 1 and raw_b.shape == raw_r.shape:
                b_score = raw_b
            elif raw_b.ndim == 2 and raw_b.shape == (raw_r.shape[0], 1):
                b_score = raw_b.squeeze(1)
            else:
                raise ValueError(
                    "behavior_score shape {} incompatible with raw rewards shape {} (expected (B,) or (B, 1)).".format(
                        tuple(raw_b.shape), tuple(raw_r.shape)
                    )
                )
            if b_score.shape != raw_r.shape:
                raise ValueError(
                    "Post-squeeze behavior_score shape {} != raw rewards shape {}.".format(
                        tuple(b_score.shape), tuple(raw_r.shape)
                    )
                )
            if not bool(torch.isfinite(b_score).all()):
                raise RuntimeError("Non-finite behavior_score encountered during SAC reward update.")
            raw_r_std_f64 = raw_r.detach().double().std(unbiased=False)
            b_score_std_f64 = b_score.detach().double().std(unbiased=False)
            raw_r_std_t = raw_r_std_f64.to(raw_r.dtype)
            b_score_std_t = b_score_std_f64.to(raw_r.dtype)

            behavior_ratio = getattr(self, "behavior_ratio", None)
            hat_raw_std: Optional[float] = None
            hat_b_std: Optional[float] = None
            next_ema_raw_num: Optional[float] = None
            next_ema_b_num: Optional[float] = None
            next_updates: Optional[int] = None
            if behavior_ratio is not None:
                batch_raw_r_std = float(raw_r_std_f64.item())
                batch_b_std = float(b_score_std_f64.item())
                if not math.isfinite(batch_raw_r_std) or not math.isfinite(batch_b_std):
                    raise RuntimeError(
                        "Non-finite batch std encountered during ratio scaling "
                        "(raw_r_std={!r}, b_score_std={!r}).".format(
                            batch_raw_r_std, batch_b_std
                        )
                    )
                m = float(self.behavior_ratio_momentum)
                t = int(self._behavior_ratio_updates) + 1
                next_ema_raw_num = (1.0 - m) * float(self._ema_raw_r_std_num) + m * batch_raw_r_std
                next_ema_b_num = (1.0 - m) * float(self._ema_b_score_std_num) + m * batch_b_std
                corr = 1.0 if m == 1.0 else -math.expm1(float(t) * math.log1p(-m))
                hat_raw_std = next_ema_raw_num / corr
                hat_b_std = next_ema_b_num / corr
                denom = max(hat_b_std, float(self.behavior_ratio_eps))
                eff_lambda = _compute_capped_ratio_lambda(
                    float(behavior_ratio),
                    hat_raw_std,
                    denom,
                    float(self.behavior_ratio_max_lambda),
                )
                if not math.isfinite(eff_lambda) or eff_lambda < 0.0:
                    raise RuntimeError(
                        "Invalid effective behavior lambda computed: {!r}.".format(eff_lambda)
                    )
                next_updates = t
            else:
                eff_lambda = float(self.behavior_lambda)

            bonus = (eff_lambda * b_score).detach()
            guided_r = (raw_r + bonus).detach()
            if not bool(torch.isfinite(bonus).all()) or not bool(torch.isfinite(guided_r).all()):
                raise RuntimeError(
                    "Non-finite bonus or guided SAC reward encountered "
                    "(eff_lambda={!r}).".format(eff_lambda)
                )

            if next_updates is not None and next_ema_raw_num is not None and next_ema_b_num is not None:
                self._ema_raw_r_std_num = next_ema_raw_num
                self._ema_b_score_std_num = next_ema_b_num
                self._behavior_ratio_updates = next_updates
                self._last_ema_raw_r_std = hat_raw_std
                self._last_ema_b_score_std = hat_b_std
            if hasattr(self, "_eff_lambda_sum"):
                self._last_effective_behavior_lambda = eff_lambda
                self._eff_lambda_sum += eff_lambda
                self._eff_lambda_count += 1
            v["raw_metra_rewards"] = raw_r
            v["rewards"] = guided_r

            bonus_std_t = bonus.std(unbiased=False)
            if float(raw_r_std_t.item()) > 1e-8:
                bonus_to_raw_std_ratio = bonus_std_t / raw_r_std_t
            else:
                bonus_to_raw_std_ratio = torch.tensor(0.0, device=raw_r.device, dtype=raw_r.dtype)

            tensors["GuidedRewardMean"] = guided_r.mean()
            tensors["GuidedRewardStd"] = guided_r.std(unbiased=False)
            tensors["PureRewardStd"] = raw_r_std_t
            tensors["EffectiveBehaviorLambda"] = torch.tensor(
                eff_lambda, device=raw_r.device, dtype=raw_r.dtype
            )
            tensors["BehaviorScoreMean"] = b_score.mean()
            tensors["BehaviorScoreStd"] = b_score_std_t
            tensors["BehaviorBonusMean"] = bonus.mean()
            tensors["BehaviorBonusAbsMean"] = bonus.abs().mean()
            tensors["BehaviorBonusToRawAbsRatio"] = bonus.abs().mean() / abs_raw_r.mean().clamp_min(1e-8)
            tensors["BehaviorBonusToRawStdRatio"] = bonus_to_raw_std_ratio
            tensors["BehaviorSatFrac"] = (b_score.abs() >= 0.95).float().mean()
            if behavior_ratio is not None and hat_raw_std is not None and hat_b_std is not None:
                tensors["BehaviorRatioTarget"] = torch.tensor(
                    float(behavior_ratio), device=raw_r.device, dtype=raw_r.dtype
                )
                tensors["BehaviorEmaRawRewardStd"] = torch.tensor(
                    hat_raw_std, device=raw_r.device, dtype=raw_r.dtype
                )
                tensors["BehaviorEmaScoreStd"] = torch.tensor(
                    hat_b_std, device=raw_r.device, dtype=raw_r.dtype
                )
            if "behavior_warmup" in v:
                tensors["BehaviorWarmupRate"] = v["behavior_warmup"].detach().float().reshape(-1).mean()
            if self.guidance_mode == "dino_additive":
                tensors["DinoStaticMean"] = torch.tensor(
                    self._last_dino_static_mean, device=raw_r.device, dtype=raw_r.dtype
                )
                tensors["DinoMotionMean"] = torch.tensor(
                    self._last_dino_motion_mean, device=raw_r.device, dtype=raw_r.dtype
                )
            elif self.guidance_mode == "vjepa_additive":
                tensors["VJEPAStaticMean"] = raw_r.new_tensor(self._last_vjepa_static_mean)
                tensors["VJEPAMotionMean"] = raw_r.new_tensor(self._last_vjepa_motion_mean)
                tensors["VJEPAAnchorClips"] = raw_r.new_tensor(self._last_vjepa_anchor_clips)
            return

        if self.guidance_mode == "metra" or "guidance_weights" not in v:
            tensors["GuidedRewardMean"] = raw_r.mean()
            tensors["GuidanceWeightMean"] = torch.tensor(1.0, device=raw_r.device)
            tensors["GuidanceWeightMin"] = torch.tensor(1.0, device=raw_r.device)
            tensors["GuidanceWeightMax"] = torch.tensor(1.0, device=raw_r.device)
            return

        weights = v["guidance_weights"].detach().to(raw_r.dtype)
        # Enforce strict detachment on SAC reward even on all-fallback (w_t == 1.0) batches,
        # while preserving bit-for-bit identical reward values to upstream METRA.
        if bool(torch.all(weights == 1.0)):
            guided_r = raw_r.detach()
        else:
            guided_r = (weights * raw_r).detach()

        v["raw_metra_rewards"] = raw_r
        v["rewards"] = guided_r

        tensors["GuidedRewardMean"] = guided_r.mean()
        tensors["GuidedRewardStd"] = guided_r.std()
        tensors["GuidanceWeightMean"] = weights.mean()
        tensors["GuidanceWeightMin"] = weights.min()
        tensors["GuidanceWeightMax"] = weights.max()

        if "router_confs" in v:
            tensors["RouterConfidenceMean"] = v["router_confs"].mean()
        if "router_unknowns" in v:
            tensors["RouterUnknownRate"] = v["router_unknowns"].mean()
        if "router_fallbacks" in v:
            tensors["RouterFallbackRate"] = v["router_fallbacks"].mean()
        if "router_hard_oods" in v:
            tensors["RouterHardOODRate"] = v["router_hard_oods"].mean()

        if "router_phases" in v:
            phases = v["router_phases"].long()
            for k, pname in enumerate(PHASES):
                pmask = phases == k
                rate = pmask.float().mean()
                tensors["Phase_{}_Rate".format(pname)] = rate
                if bool(pmask.any()):
                    r_p = raw_r[pmask]
                    w_p = weights[pmask]
                    tensors["Phase_{}_WeightMean".format(pname)] = w_p.mean()
                    tensors["Phase_{}_PureRewardPosMean".format(pname)] = (
                        r_p[r_p > 0].mean()
                        if bool((r_p > 0).any())
                        else torch.tensor(0.0, device=raw_r.device)
                    )
                    tensors["Phase_{}_PureRewardNegMean".format(pname)] = (
                        r_p[r_p < 0].mean()
                        if bool((r_p < 0).any())
                        else torch.tensor(0.0, device=raw_r.device)
                    )
                else:
                    tensors["Phase_{}_WeightMean".format(pname)] = torch.tensor(
                        0.0, device=raw_r.device
                    )
                    tensors["Phase_{}_PureRewardPosMean".format(pname)] = torch.tensor(
                        0.0, device=raw_r.device
                    )
                    tensors["Phase_{}_PureRewardNegMean".format(pname)] = torch.tensor(
                        0.0, device=raw_r.device
                    )

    def _train_components(self, epoch_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if (
            self.replay_buffer is not None
            and self.replay_buffer.n_transitions_stored < self.min_buffer_size
        ):
            return {}

        tensors: Dict[str, torch.Tensor] = {}
        for _ in range(self._trans_optimization_epochs):
            tensors = {}
            if self.replay_buffer is None:
                v = self._get_mini_tensors(epoch_data)
            else:
                v = self._sample_replay_buffer()

            # 1. METRA traj_encoder & dual_lam update (100% UNCHANGED raw r_M)
            self._optimize_te(tensors, v)
            # 2. Recompute r_M with updated phi_theta
            self._update_rewards(tensors, v)
            # 3. Apply detached guidance weight w_t to SAC reward ONLY
            self._apply_guidance_to_sac_rewards(tensors, v)
            # 4. SAC critic, actor, and alpha updates
            self._optimize_op(tensors, v)

        return tensors
