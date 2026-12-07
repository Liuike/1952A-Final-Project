"""M1 Offline Hierarchical Dataset, Strictly Causal Phase Labeler & Preference Pairs.

Enforces episode-first train/validation splitting BEFORE kinematic retargeting,
strict allowlists rejecting held-out target embodiments, window-local causal
kinematic phase labeling (kinematic_phase_v1), and strict same-phase Bradley-Terry
preference pairing (supporting human JSONL labels and tagged kinematic proxies).
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hierarchical_dodont.canonical import (
    CANONICAL_DIM,
    CanonicalFKExtractor,
    retarget_source_trajectory,
)
from hierarchical_dodont.embodiments import (
    SOURCE_FIT_EMBODIMENTS,
    SOURCE_VAL_EMBODIMENTS,
    get_embodiment,
    make_quadruped_physics,
)


PHASE_RULE_VERSION = "kinematic_phase_v1"
PHASES = ("idle", "startup", "steady", "transition", "stop")
PHASE_TO_IDX = {name: idx for idx, name in enumerate(PHASES)}
IDX_TO_PHASE = {idx: name for idx, name in enumerate(PHASES)}
UNLABELED_IDX = -1
UNKNOWN_IDX = -1

SOURCE_FIT_EPISODES = (
    "expert_000001.npz",
    "expert_000006.npz",
    "expert_000013.npz",
    "episode_000001_1000.npz",
    "episode_000201_1000.npz",
    "episode_000301_1000.npz",
)

SOURCE_VAL_EPISODES = (
    "expert_000015.npz",
    "episode_000501_1000.npz",
)

EXPECTED_RAW_STEPS = 1001
EXPECTED_PHYSICS_DIM = 57
EXPECTED_DT_SIM = 0.02
CONTROL_STRIDE = 2
EXPECTED_DT_CTRL = EXPECTED_DT_SIM * CONTROL_STRIDE  # 0.04s (25 Hz)


@dataclass(frozen=True)
class PhaseRuleConfig:
    """Frozen versioned rule table for window-local causal kinematic phase labeling."""

    rule_version: str = PHASE_RULE_VERSION
    window_size: int = 25  # 1.0s at 25 Hz
    stride: int = 5  # 0.2s
    dt: float = EXPECTED_DT_CTRL
    smooth_kernel: int = 5  # 0.2s window-local moving average
    mixed_half_dv_min: float = 1.2  # L/s opposite half-window speed reversal
    startup_v_start_max: float = 2.2  # L/s
    startup_dv_min: float = 1.2  # L/s
    startup_a_min: float = 0.8  # L/s^2
    startup_v_end_min: float = 1.8  # L/s
    startup_u_end_min: float = 0.70
    stop_v_start_min: float = 1.8  # L/s
    stop_dv_max: float = -1.2  # L/s
    stop_a_max: float = -0.8  # L/s^2
    stop_v_end_max: float = 1.5  # L/s
    stop_u_mean_min: float = 0.70
    transition_v_start_min: float = 1.5  # L/s
    transition_abs_dv_min: float = 1.2  # L/s
    transition_yaw_min: float = 0.70  # rad
    transition_u_mean_min: float = 0.70
    steady_v_mean_min: float = 2.0  # L/s
    steady_abs_dv_max: float = 1.2  # L/s
    steady_cv_max: float = 0.35
    steady_yaw_max: float = 0.70
    steady_u_mean_min: float = 0.75
    idle_v_mean_max: float = 1.0  # L/s
    idle_abs_dv_max: float = 0.8  # L/s
    idle_u_mean_min: float = 0.75
    failed_u_mean_max: float = 0.50

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PhaseRuleConfig":
        return cls(**dict(data))


def _window_local_smooth(values: np.ndarray, kernel: int) -> np.ndarray:
    """Strictly window-local edge-replicated centered moving average."""
    arr = np.asarray(values, dtype=np.float64)
    if kernel <= 1 or arr.size == 0:
        return arr.copy()
    pad_left = kernel // 2
    pad_right = kernel - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    weights = np.ones(kernel, dtype=np.float64) / float(kernel)
    return np.convolve(padded, weights, mode="valid")


def _window_local_diff(values: np.ndarray, dt: float) -> np.ndarray:
    """Strictly window-local finite difference (centered interior, one-sided edges)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n < 2:
        return np.zeros_like(arr)
    out = np.zeros_like(arr)
    out[0] = (arr[1] - arr[0]) / dt
    out[-1] = (arr[-1] - arr[-2]) / dt
    if n > 2:
        out[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dt)
    return out


def classify_causal_window(
    window_feats: np.ndarray,
    config: Optional[PhaseRuleConfig] = None,
) -> Tuple[int, str, Dict[str, float]]:
    """Classify a single causal canonical window (W, 83) into a phase.

    All smoothing and finite differences are strictly window-local so changing
    any frame after t_end has zero effect on the returned phase label.
    Overturned / failed clips receive phase_idx = UNLABELED_IDX and
    sub_label = "failed_locomotion" so they never enter clean same-phase BT
    pairs and remain strictly in the binary Do/Don't pool.
    """
    cfg = config or PhaseRuleConfig()
    feats = np.asarray(window_feats, dtype=np.float64)
    if feats.ndim != 2 or feats.shape[1] != CANONICAL_DIM:
        raise ValueError(
            "Expected window_feats shape (W, {}), got {}.".format(
                CANONICAL_DIM, feats.shape
            )
        )
    if feats.shape[0] < 5:
        raise ValueError("Window length must be >= 5, got {}.".format(feats.shape[0]))

    v_xy = np.linalg.norm(feats[:, 69:71], axis=-1)
    u = feats[:, 64]
    omega_z = feats[:, 74]

    v_s = _window_local_smooth(v_xy, cfg.smooth_kernel)
    a_s = _window_local_diff(v_s, cfg.dt)

    edge = min(5, feats.shape[0])
    mid_lo = max(0, feats.shape[0] // 2 - edge // 2)
    mid_hi = min(feats.shape[0], mid_lo + edge)
    v_start = float(np.mean(v_s[:edge]))
    v_mid = float(np.mean(v_s[mid_lo:mid_hi]))
    v_end = float(np.mean(v_s[-edge:]))
    v_mean = float(np.mean(v_s))
    v_std = float(np.std(v_s))
    dv = v_end - v_start
    dv_first = v_mid - v_start
    dv_second = v_end - v_mid
    a_mean = float(np.mean(a_s))
    u_mean = float(np.mean(u))
    u_min = float(np.min(u))
    u_end = float(np.mean(u[-edge:]))
    d_yaw = float(abs(np.sum(omega_z) * cfg.dt))
    cv = v_std / max(v_mean, 1e-6)

    stats = {
        "v_start": v_start,
        "v_mid": v_mid,
        "v_end": v_end,
        "v_mean": v_mean,
        "v_std": v_std,
        "dv": dv,
        "dv_first": dv_first,
        "dv_second": dv_second,
        "a_mean": a_mean,
        "u_mean": u_mean,
        "u_min": u_min,
        "u_end": u_end,
        "d_yaw": d_yaw,
        "cv": cv,
    }

    # 1. Failed / overturned locomotion guard FIRST so down/recovering windows never enter
    #    clean phase labels, same-phase BT pairs, or positive binary labels.
    if u_mean < cfg.failed_u_mean_max:
        return UNLABELED_IDX, "failed_locomotion", stats

    # 2. Mixed-phase boundary guard: opposite macro speed trends across first vs second half
    #    (avoids misclassifying normal periodic stride velocity ripple during steady running)
    if (
        dv_first * dv_second < 0.0
        and min(abs(dv_first), abs(dv_second)) >= cfg.mixed_half_dv_min
    ):
        return UNLABELED_IDX, "mixed", stats

    # 3. Startup: accelerating from slow/rest into upright motion
    if (
        v_start < cfg.startup_v_start_max
        and dv >= cfg.startup_dv_min
        and a_mean >= cfg.startup_a_min
        and v_end >= cfg.startup_v_end_min
        and u_end >= cfg.startup_u_end_min
    ):
        return PHASE_TO_IDX["startup"], "startup", stats

    # 4. Stop: decelerating from motion toward rest while upright
    if (
        v_start >= cfg.stop_v_start_min
        and dv <= cfg.stop_dv_max
        and a_mean <= cfg.stop_a_max
        and v_end < cfg.stop_v_end_max
        and u_mean >= cfg.stop_u_mean_min
    ):
        return PHASE_TO_IDX["stop"], "stop", stats

    # 5. Transition: speed change or heading turn while already moving & upright
    if (
        v_start >= cfg.transition_v_start_min
        and (abs(dv) >= cfg.transition_abs_dv_min or d_yaw >= cfg.transition_yaw_min)
        and u_mean >= cfg.transition_u_mean_min
    ):
        return PHASE_TO_IDX["transition"], "transition", stats

    # 6. Steady: sustained upright locomotion
    if (
        v_mean >= cfg.steady_v_mean_min
        and abs(dv) < cfg.steady_abs_dv_max
        and cv < cfg.steady_cv_max
        and d_yaw < cfg.steady_yaw_max
        and u_mean >= cfg.steady_u_mean_min
    ):
        return PHASE_TO_IDX["steady"], "steady", stats

    # 7. Idle: upright low-motion stand
    if (
        v_mean < cfg.idle_v_mean_max
        and abs(dv) < cfg.idle_abs_dv_max
        and u_mean >= cfg.idle_u_mean_min
    ):
        return PHASE_TO_IDX["idle"], "idle", stats

    # 8. Unlabeled / ambiguous
    return UNLABELED_IDX, "unlabeled", stats


def compute_kinematic_quality(
    window_feats: np.ndarray,
    phase_idx: int,
    stats: Dict[str, float],
) -> float:
    """Deterministic within-phase kinematic quality proxy (proxy_kinematic_v1)."""
    feats = np.asarray(window_feats, dtype=np.float64)
    roll_pitch_pen = float(np.mean(feats[:, 65] ** 2 + feats[:, 66] ** 2))
    ang_vel_pen = float(np.mean(feats[:, 72:74] ** 2))
    upright = stats["u_mean"]

    if phase_idx == PHASE_TO_IDX["steady"]:
        return (
            2.0 * upright
            + 0.45 * stats["v_mean"]
            - 1.2 * stats["cv"]
            - 0.8 * roll_pitch_pen
            - 0.1 * ang_vel_pen
        )
    if phase_idx == PHASE_TO_IDX["startup"]:
        return (
            1.8 * upright
            + 0.6 * stats["dv"]
            + 0.4 * stats["a_mean"]
            - 0.8 * roll_pitch_pen
            - 0.1 * ang_vel_pen
        )
    if phase_idx == PHASE_TO_IDX["idle"]:
        return (
            2.5 * upright
            - 1.0 * stats["v_mean"]
            - 1.0 * roll_pitch_pen
            - 0.25 * ang_vel_pen
        )
    if phase_idx == PHASE_TO_IDX["stop"]:
        return (
            2.0 * upright
            - 0.6 * stats["v_end"]
            - 0.8 * roll_pitch_pen
            - 0.1 * ang_vel_pen
        )
    if phase_idx == PHASE_TO_IDX["transition"]:
        return (
            2.0 * upright
            + 0.3 * stats["v_mean"]
            - 0.8 * roll_pitch_pen
            - 0.1 * ang_vel_pen
        )
    return float(upright - roll_pitch_pen)


@dataclass
class SourceEpisode:
    episode_id: str
    filename: str
    source_sha256: str
    is_expert: bool
    split: str  # "fit" or "val_calib"
    physics_states: np.ndarray  # (T_ctrl, 57) at 25 Hz
    dt: float


@dataclass
class MotionWindow:
    window_id: str
    feats: np.ndarray  # (W, 83) float32
    masks: np.ndarray  # (W, 83) float32
    phase_idx: int
    sub_label: str
    episode_id: str
    embodiment_name: str
    split: str
    start_step: int
    end_step: int
    quality_score: float
    binary_do_label: Optional[int]
    paired_group_id: Tuple[str, int]
    stats: Dict[str, float]


@dataclass
class PreferencePair:
    idx_a: int
    idx_b: int
    phase_idx: int
    label: float  # 1.0 (A > B), 0.0 (B > A), 0.5 (tie)
    preference_source: str


@dataclass
class OfflineDataset:
    phase_config: PhaseRuleConfig
    preference_source: str
    fit_embodiments: Tuple[str, ...]
    val_embodiments: Tuple[str, ...]
    episode_hashes: Dict[str, str]
    fit_windows: List[MotionWindow]
    val_windows: List[MotionWindow]
    fit_paired_indices: List[Tuple[int, int]]
    val_paired_indices: List[Tuple[int, int]]
    fit_bt_pairs: List[PreferencePair]
    val_bt_pairs: List[PreferencePair]
    fit_binary_indices: List[Tuple[int, int]]
    val_binary_indices: List[Tuple[int, int]]

    def summary(self) -> Dict[str, Any]:
        def _count_phases(windows: Sequence[MotionWindow]) -> Dict[str, int]:
            counts = {p: 0 for p in PHASES}
            counts["unlabeled"] = 0
            counts["failed_locomotion"] = 0
            for w in windows:
                if w.phase_idx >= 0:
                    counts[IDX_TO_PHASE[w.phase_idx]] += 1
                elif w.sub_label == "failed_locomotion":
                    counts["failed_locomotion"] += 1
                else:
                    counts["unlabeled"] += 1
            return counts

        def _count_pairs(pairs: Sequence[PreferencePair]) -> Dict[str, int]:
            counts = {p: 0 for p in PHASES}
            for pair in pairs:
                counts[IDX_TO_PHASE[pair.phase_idx]] += 1
            return counts

        return {
            "phase_rule_version": self.phase_config.rule_version,
            "preference_source": self.preference_source,
            "fit_embodiments": list(self.fit_embodiments),
            "val_embodiments": list(self.val_embodiments),
            "fit_window_count": len(self.fit_windows),
            "val_window_count": len(self.val_windows),
            "fit_phase_counts": _count_phases(self.fit_windows),
            "val_phase_counts": _count_phases(self.val_windows),
            "fit_paired_count": len(self.fit_paired_indices),
            "val_paired_count": len(self.val_paired_indices),
            "fit_bt_pair_counts": _count_pairs(self.fit_bt_pairs),
            "val_bt_pair_counts": _count_pairs(self.val_bt_pairs),
            "fit_binary_count": len(self.fit_binary_indices),
            "val_binary_count": len(self.val_binary_indices),
        }


def load_cached_source_episodes(source_dir: Path) -> Dict[str, SourceEpisode]:
    """Validate and load all 8 cached DMC Quadruped source trajectories."""
    source_path = Path(source_dir)
    episodes: Dict[str, SourceEpisode] = {}
    nominal_physics = make_quadruped_physics(get_embodiment("quad_nominal"))
    expected_state_dim = nominal_physics.get_state().size
    if expected_state_dim != EXPECTED_PHYSICS_DIM:
        raise RuntimeError(
            "Nominal MuJoCo state dim {} != expected {}.".format(
                expected_state_dim, EXPECTED_PHYSICS_DIM
            )
        )

    split_map: List[Tuple[str, str]] = [
        (fn, "fit") for fn in SOURCE_FIT_EPISODES
    ] + [(fn, "val_calib") for fn in SOURCE_VAL_EPISODES]

    for filename, split in split_map:
        fpath = source_path / filename
        if not fpath.is_file():
            raise FileNotFoundError(
                "Required cached source episode missing: {}".format(fpath)
            )
        raw_bytes = fpath.read_bytes()
        digest = sha256(raw_bytes).hexdigest()
        with np.load(fpath, allow_pickle=False) as data:
            if "physics" not in data.files:
                raise ValueError("Missing 'physics' array in {}.".format(filename))
            physics = np.asarray(data["physics"], dtype=np.float64)
        if physics.shape != (EXPECTED_RAW_STEPS, EXPECTED_PHYSICS_DIM):
            raise ValueError(
                "Invalid physics shape {} in {}; expected ({}, {}).".format(
                    physics.shape, filename, EXPECTED_RAW_STEPS, EXPECTED_PHYSICS_DIM
                )
            )
        if not np.isfinite(physics).all():
            raise ValueError("Non-finite physics states in {}.".format(filename))

        # Validate state reconstruction on nominal MuJoCo physics (sample endpoints)
        for check_idx in (0, EXPECTED_RAW_STEPS // 2, EXPECTED_RAW_STEPS - 1):
            nominal_physics.set_state(physics[check_idx])
            nominal_physics.forward()
            if not np.isfinite(nominal_physics.data.xpos).all():
                raise ValueError(
                    "MuJoCo FK produced non-finite xpos in {} at step {}.".format(
                        filename, check_idx
                    )
                )

        subsampled = physics[::CONTROL_STRIDE].copy()  # 501 steps @ 25 Hz (dt=0.04s)
        ep_id = filename.replace(".npz", "")
        episodes[ep_id] = SourceEpisode(
            episode_id=ep_id,
            filename=filename,
            source_sha256=digest,
            is_expert=filename.startswith("expert_"),
            split=split,
            physics_states=subsampled,
            dt=EXPECTED_DT_CTRL,
        )
    return episodes


def _extract_windows_for_split(
    episodes: Sequence[SourceEpisode],
    embodiment_names: Sequence[str],
    split_name: str,
    phase_config: PhaseRuleConfig,
    allow_locked_audit: bool = False,
) -> Tuple[List[MotionWindow], List[Tuple[int, int]]]:
    nominal_physics = make_quadruped_physics(get_embodiment("quad_nominal"))
    physics_map = {}
    extractor_map = {}
    spec_map = {}
    for emb_name in embodiment_names:
        spec = get_embodiment(emb_name)
        if spec.split == "target" and not allow_locked_audit:
            raise ValueError(
                "Held-out target embodiment {!r} cannot enter split {!r}.".format(
                    emb_name, split_name
                )
            )
        phys = make_quadruped_physics(spec)
        spec_map[emb_name] = spec
        physics_map[emb_name] = phys
        extractor_map[emb_name] = CanonicalFKExtractor(phys)

    windows: List[MotionWindow] = []
    group_to_indices: Dict[Tuple[str, int], List[int]] = {}
    W = phase_config.window_size
    S = phase_config.stride

    for ep in episodes:
        for emb_name in embodiment_names:
            spec = spec_map[emb_name]
            phys = physics_map[emb_name]
            if emb_name == "quad_nominal":
                states = ep.physics_states
            else:
                states = retarget_source_trajectory(
                    ep.physics_states,
                    nominal_physics,
                    phys,
                    spec,
                    allow_locked_audit=allow_locked_audit,
                )
            feats, masks = extractor_map[emb_name].extract_sequence(phys, states)
            num_frames = feats.shape[0]
            for start in range(0, num_frames - W + 1, S):
                end = start + W - 1
                w_feats = feats[start : start + W]
                w_masks = masks[start : start + W]
                phase_idx, sub_label, stats = classify_causal_window(
                    w_feats, phase_config
                )
                quality = compute_kinematic_quality(w_feats, phase_idx, stats)
                if sub_label == "failed_locomotion":
                    binary_label: Optional[int] = 0
                elif ep.is_expert and phase_idx in (
                    PHASE_TO_IDX["steady"],
                    PHASE_TO_IDX["startup"],
                ):
                    binary_label = 1
                else:
                    binary_label = None

                group_id = (ep.episode_id, start)
                win_id = "{}__{}__{:04d}".format(ep.episode_id, emb_name, start)
                win_idx = len(windows)
                windows.append(
                    MotionWindow(
                        window_id=win_id,
                        feats=w_feats.astype(np.float32),
                        masks=w_masks.astype(np.float32),
                        phase_idx=phase_idx,
                        sub_label=sub_label,
                        episode_id=ep.episode_id,
                        embodiment_name=emb_name,
                        split=split_name,
                        start_step=start,
                        end_step=end,
                        quality_score=float(quality),
                        binary_do_label=binary_label,
                        paired_group_id=group_id,
                        stats=stats,
                    )
                )
                group_to_indices.setdefault(group_id, []).append(win_idx)

    paired_indices: List[Tuple[int, int]] = []
    for indices in group_to_indices.values():
        if len(indices) < 2:
            continue
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                if (
                    windows[indices[i]].embodiment_name
                    != windows[indices[j]].embodiment_name
                ):
                    paired_indices.append((indices[i], indices[j]))

    return windows, paired_indices


def _build_proxy_bt_pairs(
    windows: Sequence[MotionWindow],
    max_pairs_per_phase: int = 300,
    tie_margin: float = 0.05,
    seed: int = 17,
) -> List[PreferencePair]:
    """Build strictly same-phase pairwise BT comparisons from kinematic quality proxy.

    Only admits windows that independently qualified for phase k (phase_idx == k >= 0).
    Failed/overturned windows (phase_idx == -1) are never admitted to per-phase BT pairs.
    """
    rng = np.random.RandomState(seed)
    pairs: List[PreferencePair] = []
    for phase_idx in range(len(PHASES)):
        idxs = [i for i, w in enumerate(windows) if w.phase_idx == phase_idx]
        if len(idxs) < 2:
            continue
        candidates: List[Tuple[int, int]] = []
        for a_pos in range(len(idxs)):
            ia = idxs[a_pos]
            for b_pos in range(a_pos + 1, len(idxs)):
                ib = idxs[b_pos]
                # Skip identical paired-group copies of the exact same clip slice
                if windows[ia].paired_group_id == windows[ib].paired_group_id:
                    continue
                candidates.append((ia, ib))
        if not candidates:
            continue
        rng.shuffle(candidates)
        for ia, ib in candidates[:max_pairs_per_phase]:
            qa = windows[ia].quality_score
            qb = windows[ib].quality_score
            diff = qa - qb
            if abs(diff) <= tie_margin:
                label = 0.5
            elif diff > 0.0:
                label = 1.0
            else:
                label = 0.0
            # Randomly swap ordering for symmetry
            if rng.rand() < 0.5:
                ia, ib = ib, ia
                label = 1.0 - label
            pairs.append(
                PreferencePair(
                    idx_a=ia,
                    idx_b=ib,
                    phase_idx=phase_idx,
                    label=float(label),
                    preference_source="proxy_kinematic_v1",
                )
            )
    return pairs


def load_human_preferences_jsonl(
    jsonl_path: Path,
    fit_windows: Sequence[MotionWindow],
    val_windows: Sequence[MotionWindow],
) -> Tuple[List[PreferencePair], List[PreferencePair]]:
    """Load human preference pairs from JSONL, enforcing same-split & same-phase hygiene."""
    fit_lookup = {w.window_id: i for i, w in enumerate(fit_windows)}
    val_lookup = {w.window_id: i for i, w in enumerate(val_windows)}
    fit_pairs: List[PreferencePair] = []
    val_pairs: List[PreferencePair] = []

    for line_no, raw_line in enumerate(
        Path(jsonl_path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        raw_label = row.get("label")
        if raw_label == "uncertain" or raw_label is None:
            continue
        if raw_label not in (0, 1, 0.0, 0.5, 1.0):
            raise ValueError(
                "Invalid human label {!r} at line {}.".format(raw_label, line_no)
            )
        phase_name = row.get("phase")
        if phase_name not in PHASE_TO_IDX:
            raise ValueError(
                "Invalid phase {!r} at line {}.".format(phase_name, line_no)
            )
        phase_idx = PHASE_TO_IDX[phase_name]
        wa = row["window_a_id"]
        wb = row["window_b_id"]

        if wa in fit_lookup and wb in fit_lookup:
            ia, ib = fit_lookup[wa], fit_lookup[wb]
            if (
                fit_windows[ia].phase_idx != phase_idx
                or fit_windows[ib].phase_idx != phase_idx
            ):
                raise ValueError(
                    "Human pair ({}, {}) at line {} does not independently qualify "
                    "for phase {!r}.".format(wa, wb, line_no, phase_name)
                )
            fit_pairs.append(
                PreferencePair(
                    idx_a=ia,
                    idx_b=ib,
                    phase_idx=phase_idx,
                    label=float(raw_label),
                    preference_source="human_jsonl",
                )
            )
        elif wa in val_lookup and wb in val_lookup:
            ia, ib = val_lookup[wa], val_lookup[wb]
            if (
                val_windows[ia].phase_idx != phase_idx
                or val_windows[ib].phase_idx != phase_idx
            ):
                raise ValueError(
                    "Human pair ({}, {}) at line {} does not independently qualify "
                    "for phase {!r}.".format(wa, wb, line_no, phase_name)
                )
            val_pairs.append(
                PreferencePair(
                    idx_a=ia,
                    idx_b=ib,
                    phase_idx=phase_idx,
                    label=float(raw_label),
                    preference_source="human_jsonl",
                )
            )
        else:
            raise ValueError(
                "Human pair ({}, {}) at line {} crosses splits or references unknown window.".format(
                    wa, wb, line_no
                )
            )
    return fit_pairs, val_pairs


def build_offline_dataset(
    source_dir: Path,
    fit_embodiments: Sequence[str] = SOURCE_FIT_EMBODIMENTS,
    val_embodiments: Sequence[str] = SOURCE_VAL_EMBODIMENTS,
    phase_config: Optional[PhaseRuleConfig] = None,
    human_preferences_jsonl: Optional[Path] = None,
    max_pairs_per_phase: int = 300,
    seed: int = 17,
) -> OfflineDataset:
    """Build strictly episode-first split offline dataset on source embodiments only."""
    cfg = phase_config or PhaseRuleConfig()
    fit_embs = tuple(fit_embodiments)
    val_embs = tuple(val_embodiments)

    for emb_name in fit_embs + val_embs:
        spec = get_embodiment(emb_name)
        if spec.split == "target":
            raise ValueError(
                "Target embodiment {!r} is strictly forbidden in build_offline_dataset().".format(
                    emb_name
                )
            )

    all_episodes = load_cached_source_episodes(source_dir)
    fit_eps = [ep for ep in all_episodes.values() if ep.split == "fit"]
    val_eps = [ep for ep in all_episodes.values() if ep.split == "val_calib"]

    # Double-check zero episode overlap before retargeting
    fit_ep_ids = {ep.episode_id for ep in fit_eps}
    val_ep_ids = {ep.episode_id for ep in val_eps}
    if fit_ep_ids & val_ep_ids:
        raise RuntimeError("Episode leakage detected between fit and val_calib splits.")

    fit_windows, fit_paired = _extract_windows_for_split(
        fit_eps, fit_embs, "fit", cfg, allow_locked_audit=False
    )
    val_windows, val_paired = _extract_windows_for_split(
        val_eps, val_embs, "val_calib", cfg, allow_locked_audit=False
    )

    if human_preferences_jsonl is not None:
        fit_bt, val_bt = load_human_preferences_jsonl(
            human_preferences_jsonl, fit_windows, val_windows
        )
        pref_source = "human_jsonl"
    else:
        fit_bt = _build_proxy_bt_pairs(
            fit_windows, max_pairs_per_phase=max_pairs_per_phase, seed=seed
        )
        val_bt = _build_proxy_bt_pairs(
            val_windows, max_pairs_per_phase=max_pairs_per_phase, seed=seed + 1000
        )
        pref_source = "proxy_kinematic_v1"

    fit_binary = [
        (i, int(w.binary_do_label))
        for i, w in enumerate(fit_windows)
        if w.binary_do_label is not None
    ]
    val_binary = [
        (i, int(w.binary_do_label))
        for i, w in enumerate(val_windows)
        if w.binary_do_label is not None
    ]

    return OfflineDataset(
        phase_config=cfg,
        preference_source=pref_source,
        fit_embodiments=fit_embs,
        val_embodiments=val_embs,
        episode_hashes={ep.episode_id: ep.source_sha256 for ep in all_episodes.values()},
        fit_windows=fit_windows,
        val_windows=val_windows,
        fit_paired_indices=fit_paired,
        val_paired_indices=val_paired,
        fit_bt_pairs=fit_bt,
        val_bt_pairs=val_bt,
        fit_binary_indices=fit_binary,
        val_binary_indices=val_binary,
    )


def load_single_split_human_preferences_jsonl(
    jsonl_path: Path,
    windows: Sequence[MotionWindow],
    required_embodiments: Optional[Sequence[str]] = None,
) -> List[PreferencePair]:
    """Load post-lock audit-only human preference pairs strictly within one window set.

    When required_embodiments is provided (e.g. ONLINE_TARGET_EMBODIMENTS for a
    locked target audit), every comparison MUST involve at least one window from
    required_embodiments so nominal-only source-validation pairs cannot be reused
    as held-out target evidence.
    """
    lookup = {w.window_id: i for i, w in enumerate(windows)}
    req_embs = set(required_embodiments) if required_embodiments is not None else None
    pairs: List[PreferencePair] = []
    for line_no, raw_line in enumerate(
        Path(jsonl_path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        raw_label = row.get("label")
        if raw_label == "uncertain" or raw_label is None:
            continue
        if raw_label not in (0, 1, 0.0, 0.5, 1.0):
            raise ValueError(
                "Invalid human label {!r} at line {}.".format(raw_label, line_no)
            )
        phase_name = row.get("phase")
        if phase_name not in PHASE_TO_IDX:
            raise ValueError(
                "Invalid phase {!r} at line {}.".format(phase_name, line_no)
            )
        phase_idx = PHASE_TO_IDX[phase_name]
        wa = row["window_a_id"]
        wb = row["window_b_id"]
        if wa not in lookup or wb not in lookup:
            raise ValueError(
                "Audit human pair ({}, {}) at line {} references unknown audit window.".format(
                    wa, wb, line_no
                )
            )
        ia, ib = lookup[wa], lookup[wb]
        if windows[ia].phase_idx != phase_idx or windows[ib].phase_idx != phase_idx:
            raise ValueError(
                "Audit human pair ({}, {}) at line {} does not independently qualify "
                "for phase {!r}.".format(wa, wb, line_no, phase_name)
            )
        if req_embs is not None:
            if (
                windows[ia].embodiment_name not in req_embs
                and windows[ib].embodiment_name not in req_embs
            ):
                raise ValueError(
                    "Audit human pair ({}, {}) at line {} contains no held-out target "
                    "embodiment window (nominal-only calibration pairs are forbidden in "
                    "locked_target_audit).".format(wa, wb, line_no)
                )
        pairs.append(
            PreferencePair(
                idx_a=ia,
                idx_b=ib,
                phase_idx=phase_idx,
                label=float(raw_label),
                preference_source="human_jsonl",
            )
        )
    if not pairs:
        raise ValueError("Human audit JSONL {} contained zero usable preference pairs.".format(jsonl_path))
    return pairs


def build_locked_audit_dataset(
    source_dir: Path,
    target_embodiments: Sequence[str],
    phase_config: PhaseRuleConfig,
    human_audit_preferences_jsonl: Optional[Path] = None,
    max_pairs_per_phase: int = 300,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Build read-only post-lock Gate 2 audit windows on held-out target embodiments.

    Uses ONLY held-out source-val episodes retargeted onto target embodiments
    solely for post-lock diagnostics (never for training, selection, or calibration).
    Supports optional post-lock audit-only human preference JSONL for Gate 2 eligibility,
    strictly requiring every comparison to include at least one held-out target window.
    """
    all_episodes = load_cached_source_episodes(source_dir)
    val_eps = [ep for ep in all_episodes.values() if ep.split == "val_calib"]
    target_only = tuple(e for e in target_embodiments if e != "quad_nominal")
    if not target_only:
        raise ValueError("build_locked_audit_dataset requires at least one held-out target embodiment.")
    emb_list = tuple(["quad_nominal"] + list(target_only))
    windows, paired = _extract_windows_for_split(
        val_eps, emb_list, "locked_target_audit", phase_config, allow_locked_audit=True
    )
    if human_audit_preferences_jsonl is not None:
        bt_pairs = load_single_split_human_preferences_jsonl(
            human_audit_preferences_jsonl,
            windows,
            required_embodiments=target_only,
        )
        pref_source = "human_jsonl"
    else:
        raw_pairs = _build_proxy_bt_pairs(
            windows, max_pairs_per_phase=max_pairs_per_phase, seed=seed
        )
        target_set = set(target_only)
        bt_pairs = [
            p
            for p in raw_pairs
            if (
                windows[p.idx_a].embodiment_name in target_set
                or windows[p.idx_b].embodiment_name in target_set
            )
        ]
        pref_source = "proxy_kinematic_v1"
    return {
        "windows": windows,
        "paired_indices": paired,
        "bt_pairs": bt_pairs,
        "embodiments": emb_list,
        "target_embodiments": target_only,
        "preference_source": pref_source,
    }
