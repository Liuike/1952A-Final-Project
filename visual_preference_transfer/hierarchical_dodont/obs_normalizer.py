"""Fixed observation normalizer presets for state-based METRA environments.

Computes, saves, SHA-256-verifies, and loads fixed `(mean, std)` statistics from
deterministic random rollouts (default: 10,000 rollouts x 50 steps at
action_repeat=2, matching `METRA/iod/utils.py::get_normalizer_preset`), compatible
with `ConsistentNormalizedEnv(env, normalize_obs=True, mean=mean, std=std)`.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
from time import perf_counter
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

import dowel_wrapper  # noqa: E402, F401  # must precede importing dowel / garage
import dowel  # noqa: E402, F401
from dm_control import suite  # noqa: E402
import numpy as np  # noqa: E402

from envs.custom_dmc_tasks import dmc  # noqa: E402
from envs.custom_dmc_tasks.wrappers import DMCGymWrapper  # noqa: E402
from hierarchical_dodont.embodiments import (  # noqa: E402
    EMBODIMENT_REGISTRY,
    get_embodiment,
    make_quadruped_dmc_env,
)


OBS_NORMALIZER_FORMAT_VERSION = 1
OBS_NORM_EPS = 1e-8  # Exact match to ConsistentNormalizedEnv._apply_normalize_obs
DEFAULT_NUM_ROLLOUTS = 10000
DEFAULT_ROLLOUT_LENGTH = 50
DEFAULT_ACTION_REPEAT = 2
DEFAULT_BASE_SEED = 2026
DEFAULT_NUM_CHUNKS = 20
DEFAULT_PRESET_DIR = _THIS_DIR / "artifacts" / "obs_normalizer_presets"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ObsNormalizerIntegrityError(RuntimeError):
    """Raised when an observation normalizer preset fails SHA-256 or schema checks."""


def validate_sha256_hex(digest: str, label: str = "sha256") -> str:
    cleaned = str(digest).strip().lower()
    if not _SHA256_RE.match(cleaned):
        raise ObsNormalizerIntegrityError(
            "Invalid {} format (expected 64 lowercase hex chars): {!r}".format(
                label, digest
            )
        )
    return cleaned


def default_preset_path(
    embodiment: str,
    preset_dir: Path = DEFAULT_PRESET_DIR,
) -> Path:
    return Path(preset_dir) / "{}.json".format(str(embodiment))


def read_companion_sha256(preset_path: Path) -> str:
    sha_path = Path(preset_path).with_suffix(".sha256")
    if not sha_path.is_file():
        raise FileNotFoundError(
            "Companion SHA-256 file not found for preset: {}".format(sha_path)
        )
    return validate_sha256_hex(
        sha_path.read_text(encoding="utf-8").strip(),
        label="companion_obs_normalizer_sha256",
    )


def _make_raw_state_env(
    embodiment_name: str,
    seed: int = 0,
    action_repeat: int = DEFAULT_ACTION_REPEAT,
) -> Any:
    """Create the exact unnormalized state environment matching online/train.py."""
    if embodiment_name == "cheetah":
        return dmc.make(
            "cheetah_run_forward_color",
            obs_type="states",
            frame_stack=1,
            action_repeat=int(action_repeat),
            seed=int(seed),
        )

    if embodiment_name == "walker":
        env = suite.load(
            "walker",
            "run",
            task_kwargs={"random": int(seed), "time_limit": 25.0},
            environment_kwargs={"flat_observation": True},
            visualize_reward=False,
        )
        env = dmc.ActionDTypeWrapper(env, np.float32)
        env = dmc.ActionRepeatWrapper(env, int(action_repeat))
        env = dmc.ObservationDTypeWrapper(env, np.float32)
        env = dmc.ActionScaleWrapper(env, minimum=-1.0, maximum=1.0)
        env = dmc.ExtendedTimeStepWrapper(env)
        return DMCGymWrapper(env, domain="cheetah")

    if embodiment_name in EMBODIMENT_REGISTRY:
        spec = get_embodiment(embodiment_name)
        return make_quadruped_dmc_env(
            spec,
            seed=int(seed),
            action_repeat=int(action_repeat),
            time_limit=20.0,
        )

    raise ValueError("Unsupported embodiment {!r} for observation normalization.".format(embodiment_name))


def apply_fixed_obs_normalization(
    obs: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    eps: float = OBS_NORM_EPS,
) -> np.ndarray:
    """Apply fixed z-score matching ConsistentNormalizedEnv._apply_normalize_obs."""
    obs_arr = np.asarray(obs, dtype=np.float64)
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.asarray(std, dtype=np.float64)
    if obs_arr.shape[-1] != mean_arr.shape[0] or mean_arr.shape != std_arr.shape:
        raise ValueError(
            "Observation normalization shape mismatch: obs={}, mean={}, std={}.".format(
                obs_arr.shape, mean_arr.shape, std_arr.shape
            )
        )
    normed = (obs_arr - mean_arr) / (std_arr + float(eps))
    return normed.astype(np.float32)


class FrozenObsNormalizer:
    """Immutable fixed (mean, std) observation normalizer with SHA-256 verification."""

    def __init__(
        self,
        *,
        embodiment: str,
        mean: Sequence[float],
        std: Sequence[float],
        obs_dim: Optional[int] = None,
        eps: float = OBS_NORM_EPS,
        action_repeat: int = DEFAULT_ACTION_REPEAT,
        num_rollouts: int = DEFAULT_NUM_ROLLOUTS,
        rollout_length: int = DEFAULT_ROLLOUT_LENGTH,
        num_samples: int = 0,
        base_seed: int = DEFAULT_BASE_SEED,
        metadata: Optional[Dict[str, Any]] = None,
        artifact_sha256: str = "",
    ) -> None:
        self.embodiment = str(embodiment)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        if self.mean.ndim != 1 or self.std.ndim != 1:
            raise ObsNormalizerIntegrityError("mean and std must be one-dimensional arrays.")
        inferred_obs_dim = int(self.mean.shape[0])
        if obs_dim is not None and (isinstance(obs_dim, bool) or int(obs_dim) != obs_dim):
            raise ObsNormalizerIntegrityError("obs_dim must be a positive integer.")
        self.obs_dim = inferred_obs_dim if obs_dim is None else int(obs_dim)
        self.eps = float(eps)
        self.action_repeat = int(action_repeat)
        self.num_rollouts = int(num_rollouts)
        self.rollout_length = int(rollout_length)
        self.num_samples = int(num_samples)
        self.base_seed = int(base_seed)
        if metadata is not None and not isinstance(metadata, dict):
            raise ObsNormalizerIntegrityError("metadata must be a dictionary.")
        self.metadata = dict(metadata or {})
        self.artifact_sha256 = str(artifact_sha256)

        if (
            self.obs_dim <= 0
            or self.mean.shape != (self.obs_dim,)
            or self.std.shape != (self.obs_dim,)
        ):
            raise ObsNormalizerIntegrityError(
                "Invalid normalizer shapes: mean={}, std={}.".format(
                    self.mean.shape, self.std.shape
                )
            )
        if not (
            bool(np.all(np.isfinite(self.mean)))
            and bool(np.all(np.isfinite(self.std)))
            and bool(np.all(self.std >= 0.0))
            and math.isfinite(self.eps)
            and self.eps > 0.0
            and self.action_repeat >= 1
        ):
            raise ObsNormalizerIntegrityError(
                "Invalid or non-finite observation normalizer parameters for {!r}.".format(
                    self.embodiment
                )
            )

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        return apply_fixed_obs_normalization(obs, self.mean, self.std, eps=self.eps)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "format_version": OBS_NORMALIZER_FORMAT_VERSION,
            "embodiment": self.embodiment,
            "obs_dim": int(self.obs_dim),
            "eps": float(self.eps),
            "action_repeat": int(self.action_repeat),
            "num_rollouts": int(self.num_rollouts),
            "rollout_length": int(self.rollout_length),
            "num_samples": int(self.num_samples),
            "base_seed": int(self.base_seed),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "metadata": self.metadata,
        }

    @staticmethod
    def default_preset_path(
        embodiment: str,
        preset_dir: Path = DEFAULT_PRESET_DIR,
    ) -> Path:
        return default_preset_path(embodiment, preset_dir=preset_dir)

    @staticmethod
    def read_companion_sha256(preset_path: Path) -> str:
        return read_companion_sha256(preset_path)

    def save(self, path: Path) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw_text = json.dumps(
            self.to_payload(), indent=2, sort_keys=True, allow_nan=False
        ) + "\n"
        raw_bytes = raw_text.encode("utf-8")
        digest = sha256(raw_bytes).hexdigest()

        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_bytes(raw_bytes)
        tmp_path.replace(target)

        sha_path = target.with_suffix(".sha256")
        sha_tmp = target.with_suffix(".sha256.tmp")
        sha_tmp.write_text(digest + "\n", encoding="utf-8")
        sha_tmp.replace(sha_path)

        self.artifact_sha256 = digest
        return digest

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        expected_sha256: Optional[str] = None,
        expected_embodiment: Optional[str] = None,
        expected_obs_dim: Optional[int] = None,
        allow_unpinned: bool = False,
    ) -> "FrozenObsNormalizer":
        """Read raw bytes ONCE, verify SHA-256 BEFORE JSON parsing, and instantiate."""
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError("Observation normalizer preset not found: {}".format(target))
        raw_bytes = target.read_bytes()
        actual_sha256 = sha256(raw_bytes).hexdigest()

        if expected_sha256 is not None:
            exp = validate_sha256_hex(expected_sha256, label="expected_obs_normalizer_sha256")
            if actual_sha256 != exp:
                raise ObsNormalizerIntegrityError(
                    "Obs normalizer SHA-256 mismatch for {}: expected {}, got {}.".format(
                        target, exp, actual_sha256
                    )
                )
        elif not allow_unpinned:
            raise ObsNormalizerIntegrityError(
                "expected_obs_normalizer_sha256 must be pinned when loading {} "
                "(pass allow_unpinned=True only for local development).".format(target)
            )

        payload = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ObsNormalizerIntegrityError("Obs normalizer preset must be a JSON object.")
        if payload.get("format_version") != OBS_NORMALIZER_FORMAT_VERSION:
            raise ObsNormalizerIntegrityError(
                "Unsupported obs normalizer format_version: {!r}".format(
                    payload.get("format_version")
                )
            )

        emb = str(payload.get("embodiment", ""))
        if expected_embodiment is not None and emb != str(expected_embodiment):
            raise ObsNormalizerIntegrityError(
                "Obs normalizer embodiment mismatch in {}: expected {!r}, got {!r}.".format(
                    target, expected_embodiment, emb
                )
            )

        norm = cls(
            embodiment=emb,
            obs_dim=payload.get("obs_dim"),
            mean=payload["mean"],
            std=payload["std"],
            eps=float(payload.get("eps", OBS_NORM_EPS)),
            action_repeat=int(payload.get("action_repeat", DEFAULT_ACTION_REPEAT)),
            num_rollouts=int(payload.get("num_rollouts", 0)),
            rollout_length=int(payload.get("rollout_length", 0)),
            num_samples=int(payload.get("num_samples", 0)),
            base_seed=int(payload.get("base_seed", 0)),
            metadata=payload.get("metadata", {}),
            artifact_sha256=actual_sha256,
        )
        if int(payload.get("obs_dim", -1)) != norm.obs_dim:
            raise ObsNormalizerIntegrityError(
                "Obs normalizer obs_dim ({!r}) != len(mean) ({}) in {}.".format(
                    payload.get("obs_dim"), norm.obs_dim, target
                )
            )
        if expected_obs_dim is not None and norm.obs_dim != int(expected_obs_dim):
            raise ObsNormalizerIntegrityError(
                "Obs normalizer obs_dim mismatch for {!r}: expected {}, got {}.".format(
                    emb, expected_obs_dim, norm.obs_dim
                )
            )
        return norm


def _collect_chunk_moments(
    args: Tuple[str, int, int, int, int]
) -> Tuple[int, np.ndarray, np.ndarray, int]:
    """Worker entrypoint collecting exact float64 (count, mean, M2, early_terminations)."""
    embodiment, n_rollouts, rollout_length, action_repeat, chunk_seed = args
    env = _make_raw_state_env(
        embodiment, seed=chunk_seed, action_repeat=action_repeat
    )
    try:
        act_low = np.asarray(env.action_space.low, dtype=np.float64)
        act_high = np.asarray(env.action_space.high, dtype=np.float64)
        act_rng = np.random.RandomState(int(chunk_seed) + 7)
        obs_dim = int(np.prod(env.observation_space.shape))

        total_count = 0
        mean = np.zeros(obs_dim, dtype=np.float64)
        m2 = np.zeros(obs_dim, dtype=np.float64)
        early_terms = 0

        # Accumulate per rollout in float64 (after float32 cast matching FlatStateObservationWrapper)
        buf = np.empty((rollout_length + 1, obs_dim), dtype=np.float64)
        for _ in range(int(n_rollouts)):
            obs = np.asarray(env.reset(), dtype=np.float32).reshape(obs_dim).astype(np.float64)
            buf[0] = obs
            filled = 1
            for step_idx in range(int(rollout_length)):
                action = act_rng.uniform(act_low, act_high).astype(np.float32)
                next_obs, _rew, done, _info = env.step(action)
                buf[filled] = (
                    np.asarray(next_obs, dtype=np.float32).reshape(obs_dim).astype(np.float64)
                )
                filled += 1
                if done:
                    if step_idx + 1 < int(rollout_length):
                        early_terms += 1
                    break

            batch = buf[:filled]
            b_count = int(batch.shape[0])
            b_mean = batch.mean(axis=0)
            b_m2 = np.sum((batch - b_mean[None, :]) ** 2, axis=0)

            if total_count == 0:
                total_count = b_count
                mean = b_mean
                m2 = b_m2
            else:
                new_count = total_count + b_count
                delta = b_mean - mean
                mean = mean + delta * (float(b_count) / float(new_count))
                m2 = m2 + b_m2 + (delta ** 2) * (
                    float(total_count * b_count) / float(new_count)
                )
                total_count = new_count

        return total_count, mean, m2, early_terms
    finally:
        env.close()


def _merge_moments(
    chunk_results: Sequence[Tuple[int, np.ndarray, np.ndarray, int]]
) -> Tuple[int, np.ndarray, np.ndarray, int]:
    """Merge chunk (count, mean, M2) tuples deterministically via Chan's formula."""
    if not chunk_results:
        raise ValueError("Cannot merge empty chunk_results.")
    total_count = 0
    mean: Optional[np.ndarray] = None
    m2: Optional[np.ndarray] = None
    total_early_terms = 0

    for c_count, c_mean, c_m2, c_early in chunk_results:
        total_early_terms += int(c_early)
        if c_count <= 0:
            continue
        if total_count == 0 or mean is None or m2 is None:
            total_count = int(c_count)
            mean = c_mean.astype(np.float64).copy()
            m2 = c_m2.astype(np.float64).copy()
        else:
            new_count = total_count + int(c_count)
            delta = c_mean - mean
            mean = mean + delta * (float(c_count) / float(new_count))
            m2 = m2 + c_m2 + (delta ** 2) * (
                float(total_count * c_count) / float(new_count)
            )
            total_count = new_count

    if total_count <= 0 or mean is None or m2 is None:
        raise RuntimeError("No observation samples collected for normalizer preset.")
    var = np.maximum(m2 / float(total_count), 0.0)
    std = np.sqrt(var)
    return total_count, mean, std, total_early_terms


def compute_obs_normalizer_preset(
    embodiment: str,
    *,
    num_rollouts: int = DEFAULT_NUM_ROLLOUTS,
    rollout_length: int = DEFAULT_ROLLOUT_LENGTH,
    action_repeat: int = DEFAULT_ACTION_REPEAT,
    base_seed: int = DEFAULT_BASE_SEED,
    num_chunks: int = DEFAULT_NUM_CHUNKS,
    workers: int = 1,
) -> FrozenObsNormalizer:
    """Collect random rollouts and compute deterministic fixed (mean, std) statistics."""
    n_roll = int(num_rollouts)
    r_len = int(rollout_length)
    a_rep = int(action_repeat)
    if n_roll <= 0 or r_len <= 0 or a_rep <= 0:
        raise ValueError(
            "num_rollouts, rollout_length, and action_repeat must all be positive."
        )
    if int(num_chunks) <= 0 or int(workers) <= 0:
        raise ValueError("num_chunks and workers must both be positive.")

    eff_chunks = max(1, min(int(num_chunks), n_roll))
    base_per_chunk = n_roll // eff_chunks
    remainder = n_roll % eff_chunks
    chunk_specs: List[Tuple[str, int, int, int, int]] = []
    for c_idx in range(eff_chunks):
        c_n = base_per_chunk + (1 if c_idx < remainder else 0)
        c_seed = int(base_seed) + c_idx * 100003
        chunk_specs.append((str(embodiment), c_n, r_len, a_rep, c_seed))

    eff_workers = max(1, int(workers))
    if eff_workers > 1 and len(chunk_specs) > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as ex:
            chunk_results = list(ex.map(_collect_chunk_moments, chunk_specs))
    else:
        chunk_results = [_collect_chunk_moments(spec) for spec in chunk_specs]
    total_count, mean, std, early_terms = _merge_moments(chunk_results)
    return FrozenObsNormalizer(
        embodiment=str(embodiment),
        mean=mean,
        std=std,
        eps=OBS_NORM_EPS,
        action_repeat=a_rep,
        num_rollouts=n_roll,
        rollout_length=r_len,
        num_samples=total_count,
        base_seed=int(base_seed),
        metadata={
            "num_chunks": int(eff_chunks),
            "early_terminations": int(early_terms),
            "min_mean": float(np.min(mean)),
            "max_mean": float(np.max(mean)),
            "min_std": float(np.min(std)),
            "max_std": float(np.max(std)),
        },
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embodiments",
        nargs="+",
        default=["quad_nominal", "quad_target_long_light", "cheetah"],
    )
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_PRESET_DIR)
    parser.add_argument("--num_rollouts", type=int, default=DEFAULT_NUM_ROLLOUTS)
    parser.add_argument("--rollout_length", type=int, default=DEFAULT_ROLLOUT_LENGTH)
    parser.add_argument("--action_repeat", type=int, default=DEFAULT_ACTION_REPEAT)
    parser.add_argument("--base_seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--num_chunks", type=int, default=DEFAULT_NUM_CHUNKS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    summaries: List[Dict[str, Any]] = []
    for emb in args.embodiments:
        started = perf_counter()
        norm = compute_obs_normalizer_preset(
            emb,
            num_rollouts=args.num_rollouts,
            rollout_length=args.rollout_length,
            action_repeat=args.action_repeat,
            base_seed=args.base_seed,
            num_chunks=args.num_chunks,
            workers=args.workers,
        )
        out_path = default_preset_path(emb, preset_dir=args.output_dir)
        digest = norm.save(out_path)
        summaries.append(
            {
                "embodiment": emb,
                "preset_path": str(out_path),
                "sha256": digest,
                "obs_dim": norm.obs_dim,
                "num_samples": norm.num_samples,
                "min_mean": float(np.min(norm.mean)),
                "max_mean": float(np.max(norm.mean)),
                "min_std": float(np.min(norm.std)),
                "max_std": float(np.max(norm.std)),
                "elapsed_sec": float(perf_counter() - started),
            }
        )
    print(json.dumps(summaries, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
