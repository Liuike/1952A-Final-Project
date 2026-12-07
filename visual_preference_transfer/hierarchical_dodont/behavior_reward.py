"""Shared torso snapshot and trailing-window episode metadata helpers.

Provides `extract_torso_snapshot` (used by `evaluate_behavior_transfer.py` and
`framediff_scorer.py`) and `BodyOutcomeWrapper` (used for unguided `cheetah` and
`walker` METRA baselines).
"""

from collections import deque
from hashlib import blake2b
import math
import os
from typing import Any, Deque, Dict, Optional, Tuple

import gym
import numpy as np


DEFAULT_WINDOW_SECONDS = 0.2


def extract_torso_snapshot(physics: Any) -> Tuple[np.ndarray, float]:
    """Read world-frame horizontal subtree CoM (2,) and torso uprightness R_zz."""
    com_xy = np.asarray(
        physics.named.data.subtree_com["torso"][:2], dtype=np.float64
    ).copy()
    xmat = np.asarray(physics.named.data.xmat["torso"], dtype=np.float64).reshape(3, 3)
    upright = float(xmat[2, 2])
    if com_xy.shape != (2,) or not bool(np.all(np.isfinite(com_xy))):
        raise ValueError("Non-finite or invalid torso subtree_com: {!r}".format(com_xy))
    if not math.isfinite(upright):
        raise ValueError("Non-finite torso uprightness: {!r}".format(upright))
    return com_xy, upright


class TrailingOutcomeBuffer:
    """Simulation-time-indexed trailing window computing (horiz_com_speed, torso_upright)."""

    def __init__(self, window_seconds: float = DEFAULT_WINDOW_SECONDS) -> None:
        w = float(window_seconds)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError("window_seconds must be finite and positive, got {!r}.".format(window_seconds))
        self.window_seconds: float = w
        self._samples: Deque[Tuple[float, np.ndarray, float]] = deque()

    def clear(self) -> None:
        self._samples.clear()

    def reset(self, t: float, com_xy: np.ndarray, upright: float) -> None:
        t_f = float(t)
        c = np.asarray(com_xy, dtype=np.float64).reshape(2).copy()
        u = float(upright)
        if not (math.isfinite(t_f) and bool(np.all(np.isfinite(c))) and math.isfinite(u)):
            raise ValueError("Non-finite sample passed to TrailingOutcomeBuffer.reset().")
        self._samples.clear()
        self._samples.append((t_f, c, u))

    def append_and_extract(
        self,
        t: float,
        com_xy: np.ndarray,
        upright: float,
    ) -> Optional[np.ndarray]:
        """Append (t, com_xy, upright) and return [horiz_com_speed, mean_upright] or None during warmup."""
        t_f = float(t)
        c = np.asarray(com_xy, dtype=np.float64).reshape(2).copy()
        u = float(upright)
        if not (math.isfinite(t_f) and bool(np.all(np.isfinite(c))) and math.isfinite(u)):
            raise ValueError("Non-finite sample passed to TrailingOutcomeBuffer.")

        if self._samples:
            prev_t = self._samples[-1][0]
            if t_f <= prev_t:
                raise ValueError(
                    "Timestamps must strictly increase: prev_t={}, new_t={}.".format(
                        prev_t, t_f
                    )
                )
        self._samples.append((t_f, c, u))

        t0 = self._samples[0][0]
        if (t_f - t0) < (self.window_seconds - 1e-9):
            return None

        t_start = t_f - self.window_seconds

        # Find largest index i with samples[i].t <= t_start (clamped to >= 0)
        samples_list = list(self._samples)
        start_idx = 0
        for idx in range(len(samples_list) - 1):
            if samples_list[idx][0] <= t_start + 1e-12:
                start_idx = idx
            else:
                break

        # Interpolate (com_xy, upright) at exact t_start
        t_a, c_a, u_a = samples_list[start_idx]
        if start_idx + 1 < len(samples_list) and t_start > t_a + 1e-12:
            t_b, c_b, u_b = samples_list[start_idx + 1]
            alpha = float(np.clip((t_start - t_a) / max(t_b - t_a, 1e-12), 0.0, 1.0))
            c_start = c_a + alpha * (c_b - c_a)
            u_start = u_a + alpha * (u_b - u_a)
            first_next_idx = start_idx + 1
        else:
            c_start = c_a
            u_start = u_a
            first_next_idx = start_idx + 1

        horiz_speed = float(np.linalg.norm(c - c_start) / self.window_seconds)

        # Exact time-weighted trapezoidal mean of upright over [t_start, t_f]
        area = 0.0
        cur_t = max(t_start, t_a)
        cur_u = u_start
        for idx in range(first_next_idx, len(samples_list)):
            nxt_t, _, nxt_u = samples_list[idx]
            dt_seg = nxt_t - cur_t
            if dt_seg > 0.0:
                area += 0.5 * (cur_u + nxt_u) * dt_seg
            cur_t = nxt_t
            cur_u = nxt_u
        mean_upright = float(area / max(cur_t - max(t_start, t_a), 1e-12))

        # Prune entries strictly older than start_idx
        for _ in range(start_idx):
            self._samples.popleft()

        return np.array([horiz_speed, mean_upright], dtype=np.float64)


class BodyOutcomeWrapper(gym.Wrapper):
    """Trailing-window episode-tracking wrapper for DMCGymWrapper with a `torso` body."""

    def __init__(
        self,
        env: Any,
        scorer: Optional[Any] = None,
        window_seconds: Optional[float] = None,
        worker_tag: Optional[int] = None,
    ) -> None:
        super().__init__(env)
        self.scorer = scorer
        self._domain = getattr(env, "_domain", "")
        env_dt = float(getattr(self.env, "dt", 0.0))
        if not math.isfinite(env_dt) or env_dt <= 0.0:
            raise ValueError(
                "Wrapped environment must expose a positive finite .dt, got {!r}.".format(env_dt)
            )
        self.dt = env_dt

        if scorer is not None:
            win_s = float(scorer.window_seconds)
        elif window_seconds is not None:
            win_s = float(window_seconds)
        else:
            win_s = DEFAULT_WINDOW_SECONDS
        self._buffer = TrailingOutcomeBuffer(window_seconds=win_s)

        if worker_tag is None:
            seed_bytes = "{}:{}:{}".format(
                os.getpid(), id(self), self._domain
            ).encode("utf-8")
            digest = blake2b(seed_bytes, digest_size=4).digest()
            worker_tag = int.from_bytes(digest, "little") & 0x7FFFFFFF
        self._worker_tag = int(worker_tag) & 0x7FFFFFFF
        self._episode_counter = 0
        self._episode_uid = 0
        self._step_idx = 0
        self._episode_start_time = 0.0
        self._last_sim_time = 0.0
        self._initialized = False

    def _current_sim_time(self) -> float:
        t = float(self.env.physics.data.time)
        if not math.isfinite(t):
            raise ValueError("Non-finite simulator physics.data.time: {!r}".format(t))
        return t

    def reset(self, **kwargs: Any) -> Any:
        obs = self.env.reset(**kwargs)
        self._episode_counter += 1
        self._episode_uid = (self._worker_tag << 32) | (self._episode_counter & 0xFFFFFFFF)
        self._step_idx = 0
        self._episode_start_time = self._current_sim_time()
        self._last_sim_time = 0.0
        com_xy, upright = extract_torso_snapshot(self.env.physics)
        self._buffer.reset(0.0, com_xy, upright)
        self._initialized = True
        return obs

    def step(self, action: np.ndarray, **kwargs: Any) -> Tuple[Any, float, bool, Dict[str, Any]]:
        if not self._initialized:
            raise RuntimeError("BodyOutcomeWrapper.reset() must be called before step().")
        next_obs, reward, done, info = self.env.step(action, **kwargs)
        sim_time = self._current_sim_time() - self._episode_start_time
        if sim_time <= self._last_sim_time + 1e-12:
            raise RuntimeError(
                "Simulator clock did not advance across step: prev={}, cur={}.".format(
                    self._last_sim_time, sim_time
                )
            )
        self._last_sim_time = sim_time
        com_xy, upright = extract_torso_snapshot(self.env.physics)
        feats = self._buffer.append_and_extract(sim_time, com_xy, upright)

        if feats is None:
            behavior_prob = 0.5
            behavior_score = 0.0
            behavior_warmup = 1.0
            behavior_speed = 0.0
            behavior_upright = upright
        elif self.scorer is not None:
            behavior_prob, behavior_score = self.scorer.score_features(feats)
            behavior_warmup = 0.0
            behavior_speed = float(feats[0])
            behavior_upright = float(feats[1])
        else:
            behavior_prob = 0.5
            behavior_score = 0.0
            behavior_warmup = 0.0
            behavior_speed = float(feats[0])
            behavior_upright = float(feats[1])

        out_info = dict(info)
        out_info["behavior_score"] = np.float32(behavior_score)
        out_info["behavior_prob"] = np.float32(behavior_prob)
        out_info["behavior_warmup"] = np.float32(behavior_warmup)
        out_info["behavior_speed"] = np.float32(behavior_speed)
        out_info["behavior_upright"] = np.float32(behavior_upright)
        out_info["behavior_sim_time"] = np.float32(sim_time)
        out_info["torso_upright"] = np.float32(upright)
        out_info["episode_uid"] = np.int64(self._episode_uid)
        out_info["episode_step"] = np.int64(self._step_idx)
        out_info["episode_terminated"] = np.bool_(done)

        self._step_idx += 1
        return next_obs, reward, done, out_info
