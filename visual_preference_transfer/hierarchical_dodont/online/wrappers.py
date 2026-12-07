"""Environment wrappers capturing canonical FK, episode identity, and optional RGB pairs.

CanonicalInfoWrapper sits directly above DMCGymWrapper (and BELOW RenderWrapper /
FrameStackWrapper), so it captures true reset and post-step physics states in
both state-based (encoder=0) and pixel-based (encoder=1) METRA runs without
modifying upstream METRA code.
"""

from hashlib import blake2b
import os
from typing import Any, Dict, Optional, Tuple

import akro
import garage.envs  # noqa: F401  # must precede garagei.envs.akro_wrapper
import gym
import numpy as np

from garagei.envs.akro_wrapper import AkroWrapperTrait
from hierarchical_dodont.canonical import CanonicalFKExtractor
from hierarchical_dodont.embodiments import EmbodimentSpec


class CanonicalInfoWrapper(gym.Wrapper):
    """Attach canonical FK features, episode_uid, episode_step, and terminal flag to info."""

    def __init__(
        self,
        env: Any,
        embodiment_spec: EmbodimentSpec,
        worker_tag: Optional[int] = None,
        capture_dodont_rgb: bool = False,
        dodont_camera: str = "y",
        dodont_rgb_size: int = 84,
        expected_dt: float = 0.04,
    ) -> None:
        super().__init__(env)
        self._domain = getattr(env, "_domain", "quadruped")
        self.embodiment_spec = embodiment_spec
        self.extractor = CanonicalFKExtractor(self.env.physics)
        self.capture_dodont_rgb = bool(capture_dodont_rgb)
        self.dodont_camera = dodont_camera
        self.dodont_rgb_size = int(dodont_rgb_size)

        # Verify control timestep matches offline canonical cadence
        env_dt = float(getattr(self.env, "dt", expected_dt))
        if not np.isclose(env_dt, expected_dt, rtol=1e-3, atol=1e-4):
            raise ValueError(
                "Environment control dt ({}) does not match expected offline dt ({}).".format(
                    env_dt, expected_dt
                )
            )
        self.dt = env_dt

        if worker_tag is None:
            seed_bytes = "{}:{}:{}".format(
                os.getpid(), id(self), embodiment_spec.name
            ).encode("utf-8")
            digest = blake2b(seed_bytes, digest_size=4).digest()
            worker_tag = int.from_bytes(digest, "little") & 0x7FFFFFFF
        self._worker_tag = int(worker_tag) & 0x7FFFFFFF
        self._episode_counter = 0
        self._episode_uid = 0
        self._step_idx = 0
        self._last_canonical: Optional[np.ndarray] = None
        self._last_mask: Optional[np.ndarray] = None
        self._last_rgb: Optional[np.ndarray] = None

    def _render_dodont_rgb(self) -> np.ndarray:
        frame = self.env.physics.render(
            height=self.dodont_rgb_size,
            width=self.dodont_rgb_size,
            camera_id=self.dodont_camera,
        )
        return np.ascontiguousarray(frame, dtype=np.uint8)

    def reset(self, **kwargs: Any) -> Any:
        obs = self.env.reset(**kwargs)
        self._episode_counter += 1
        self._episode_uid = (self._worker_tag << 32) | (self._episode_counter & 0xFFFFFFFF)
        self._step_idx = 0
        self._last_canonical, self._last_mask = self.extractor.extract_from_physics(
            self.env.physics
        )
        if self.capture_dodont_rgb:
            self._last_rgb = self._render_dodont_rgb()
        else:
            self._last_rgb = None
        return obs

    def step(self, action: np.ndarray, **kwargs: Any) -> Tuple[Any, float, bool, Dict[str, Any]]:
        if self._last_canonical is None or self._last_mask is None:
            raise RuntimeError("CanonicalInfoWrapper.reset() must be called before step().")
        prev_canonical = self._last_canonical
        prev_mask = self._last_mask
        prev_rgb = self._last_rgb

        next_obs, reward, done, info = self.env.step(action, **kwargs)
        # DMCGymWrapper does not auto-reset on done=True, so physics holds the true
        # post-step terminal state before any subsequent reset().
        next_canonical, next_mask = self.extractor.extract_from_physics(self.env.physics)

        info = dict(info)
        info["canonical_prev"] = prev_canonical.copy()
        info["canonical_mask_prev"] = prev_mask.copy()
        info["canonical_next"] = next_canonical.copy()
        info["canonical_mask_next"] = next_mask.copy()
        info["episode_uid"] = np.int64(self._episode_uid)
        info["episode_step"] = np.int64(self._step_idx)
        info["episode_terminated"] = np.bool_(done)
        info["torso_upright"] = np.float32(self.env.physics.torso_upright())
        info["action_sq_norm"] = np.float32(np.mean(np.square(action)))

        if self.capture_dodont_rgb:
            next_rgb = self._render_dodont_rgb()
            info["dodont_rgb_prev"] = prev_rgb.copy()
            info["dodont_rgb_next"] = next_rgb.copy()
            self._last_rgb = next_rgb

        self._last_canonical = next_canonical
        self._last_mask = next_mask
        self._step_idx += 1
        return next_obs, reward, done, info


class FlatStateObservationWrapper(AkroWrapperTrait, gym.Wrapper):
    """Expose flat float32 state observations with akro.Box spec for METRA encoder=0."""

    def __init__(self, env: Any) -> None:
        super().__init__(env)
        obs_space = self.env.observation_space
        flat_dim = int(np.prod(obs_space.shape))
        self.observation_space = akro.Box(
            low=obs_space.low.reshape(flat_dim).astype(np.float32),
            high=obs_space.high.reshape(flat_dim).astype(np.float32),
            dtype=np.float32,
        )
        act_space = self.env.action_space
        self.action_space = akro.Box(
            low=act_space.low.astype(np.float32),
            high=act_space.high.astype(np.float32),
            dtype=np.float32,
        )
        self.ob_info = dict(type="state", state_shape=(flat_dim,))

    def reset(self, **kwargs: Any) -> np.ndarray:
        obs = self.env.reset(**kwargs)
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    def step(self, action: np.ndarray, **kwargs: Any) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        obs, reward, done, info = self.env.step(action, **kwargs)
        return np.asarray(obs, dtype=np.float32).reshape(-1), reward, done, info
