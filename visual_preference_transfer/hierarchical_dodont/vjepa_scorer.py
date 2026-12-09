"""Causal V-JEPA 2 clip scoring and source-only training for the Python 3.8 learner."""

import argparse
from hashlib import sha256
import io
import json
import math
from numbers import Integral
import os
from pathlib import Path
from queue import Empty, Queue
import re
import struct
import subprocess
import sys
import uuid
from threading import Lock, Thread
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gym
import numpy as np
import torch
from torch import nn


_HERE = Path(__file__).resolve().parent
_PROJECT = _HERE.parents[1]
_WORKSPACE = _PROJECT.parent
_SOURCE_PROJECT = _WORKSPACE / "Project Idea-code"
DEFAULT_SOURCE_DIR = _SOURCE_PROJECT / "dodont-quadruped" / ".work" / "source"
DEFAULT_VJEPA_PYTHON = _PROJECT / ".venv_vjepa" / "Scripts" / "python.exe"
DEFAULT_VJEPA_HEAD_PATH = _HERE / "artifacts" / "scorers" / "vjepa_v2_head.pt"
VJEPA_MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
VJEPA_MODEL_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
# Hugging Face's published SHA-256 for model.safetensors at the pinned revision.
VJEPA_MODEL_SHA256 = "25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b"
VJEPA_FORMAT_VERSION = 1
VJEPA_C_GRID = (0.005, 0.02, 0.1, 0.5, 2.0)
VJEPA_SQUASH_TEMP = 1.5
VJEPA_POOLINGS = ("center_gauss", "uniform")
VJEPA_ONLINE_RENDER_SIZE = 128
VJEPA_ONLINE_ANCHOR_CADENCE_HZ = 5
VJEPA_STATIC_DIM = 1024
VJEPA_MOTION_DIM = 3076
_GATE_MODE = "neg_only"
_MAX_BATCH = 16
_MAX_HEADER_BYTES = 65536
_HEADER_SIZE = struct.Struct("<I")
_ARRAY_SPECS = (("z_st", VJEPA_STATIC_DIM), ("x_mo", VJEPA_MOTION_DIM))
_OUTPUT_NAMES = {
    "center_gauss": ("vjepa_v2_full", "vjepa_v2_static", "vjepa_v2_motion"),
    "uniform": ("vjepa_v2_uniform_full", "vjepa_v2_uniform_static", "vjepa_v2_uniform_motion"),
}
_TENSOR_SHAPES = {
    "mu_do": (VJEPA_STATIC_DIM,),
    "mu_dont": (VJEPA_STATIC_DIM,),
    "motion_scaler_mean": (VJEPA_MOTION_DIM,),
    "motion_scaler_scale": (VJEPA_MOTION_DIM,),
    "motion_coef": (VJEPA_MOTION_DIM,),
    "motion_intercept": (),
    "static_mean": (),
    "static_std": (),
    "motion_mean": (),
    "motion_std": (),
}

_VJEPA_CLIENTS: Dict[str, "VJEPASidecarClient"] = {}
_VJEPA_CLIENTS_LOCK = Lock()


class VJEPAScorerIntegrityError(RuntimeError):
    """The model, bundle, or feature data failed validation."""


class VJEPASidecarError(VJEPAScorerIntegrityError):
    """The sidecar failed or violated the wire contract."""


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError("{} must be an integer".format(name))
    value = int(value)
    if not minimum <= value <= np.iinfo(np.int64).max:
        raise ValueError("{} is outside the supported integer range".format(name))
    return value


def _digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-fA-F0-9]{64}", value) is None:
        raise VJEPAScorerIntegrityError("{} must be a 64-character SHA-256 digest".format(name))
    return value.lower()


def build_causal_16frame_offsets(fps_int: int) -> np.ndarray:
    """Return lag ticks in oldest-to-newest order, using exact integer ceiling."""
    fps_int = _integer(fps_int, "fps_int", 1)
    offsets = [(lag * fps_int + 9) // 10 for lag in range(15, -1, -1)]
    _integer(offsets[0], "largest offset", 0)
    return np.asarray(offsets, dtype=np.int64)


def build_causal_16frame_indices(
    length: int, anchors: Sequence[int], fps_int: int
) -> np.ndarray:
    """Expand zero-based frame anchors into indices. Reject incomplete warmup windows."""
    length = _integer(length, "length", 0)
    offsets = build_causal_16frame_offsets(fps_int)
    anchor_array = np.asarray(anchors)
    if anchor_array.ndim != 1 or (anchor_array.size and anchor_array.dtype.kind not in "iu"):
        raise ValueError("anchors must be a one-dimensional sequence of integer frame indices")
    if np.any(anchor_array < 0) or np.any(anchor_array >= length):
        raise ValueError("anchor outside the episode frame range")
    anchor_array = anchor_array.astype(np.int64, copy=False)
    indices = anchor_array[:, None] - offsets
    if np.any(indices < 0) or np.any(indices > anchor_array[:, None]):
        raise ValueError("window falls outside [0, anchor]; warmup is incomplete")
    return indices


def resolve_vjepa_anchor_stride(fps_int: int, anchor_stride: Optional[int] = None) -> int:
    """Resolve a requested frame stride or the standard five-anchor-per-second cadence."""
    if anchor_stride is not None:
        return _integer(anchor_stride, "anchor_stride", 1)
    fps_int = _integer(fps_int, "fps_int", 1)
    if fps_int % VJEPA_ONLINE_ANCHOR_CADENCE_HZ != 0:
        raise ValueError(
            "fps_int={} must be divisible by {} for the default V-JEPA cadence".format(
                fps_int, VJEPA_ONLINE_ANCHOR_CADENCE_HZ
            )
        )
    return fps_int // VJEPA_ONLINE_ANCHOR_CADENCE_HZ


def _clip_batch(clips: np.ndarray) -> np.ndarray:
    clips = np.asarray(clips)
    if (clips.dtype != np.uint8 or clips.ndim != 5 or clips.shape[1] != 16
            or clips.shape[4] != 3 or any(not 64 <= size <= 512 for size in clips.shape[2:4])):
        raise ValueError("clips must be uint8 RGB [B,16,H,W,3] with H and W in [64,512]")
    return clips


def _read_exact(stream: Any, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise VJEPASidecarError("truncated sidecar frame or unexpected EOF")
    return data


class VJEPASidecarClient:
    """Own one persistent sidecar. An IPC or inference failure terminates the process."""

    def __init__(
        self,
        vjepa_python: Path = DEFAULT_VJEPA_PYTHON,
        *,
        model_dir: Optional[Path] = None,
        expected_model_sha256: str = VJEPA_MODEL_SHA256,
        timeout: float = 120.0,
        internal_batch_size: int = 4,
        sidecar_script: Optional[Path] = None,
    ) -> None:
        python = Path(os.path.abspath(str(vjepa_python)))
        hf_home = os.environ.get("HF_HOME")
        hf_root = Path(os.path.abspath(hf_home)) if hf_home else (python.parent.parent / "huggingface")
        snapshot = (
            hf_root / "hub"
            / ("models--" + VJEPA_MODEL_ID.replace("/", "--")) / "snapshots" / VJEPA_MODEL_REVISION
        )
        self.expected_model_sha256 = _digest(expected_model_sha256, "expected model SHA-256")
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        batch = _integer(internal_batch_size, "internal_batch_size", 1)
        if batch > _MAX_BATCH:
            raise ValueError("internal_batch_size exceeds the sidecar limit")
        script = _HERE / "vjepa_sidecar.py" if sidecar_script is None else Path(sidecar_script)
        self._command = [
            str(python), "-B", str(script.resolve()), "--model-dir",
            str(Path(model_dir).resolve() if model_dir is not None else snapshot),
            "--revision", VJEPA_MODEL_REVISION,
            "--expected-model-sha256", self.expected_model_sha256,
            "--internal-batch-size", str(batch),
        ]
        self._process: Optional[subprocess.Popen] = None
        self._lock = Lock()
        self._io_thread: Optional[Thread] = None
        self._request_id = 0
        self.model_sha256: Optional[str] = None
        self.max_batch = _MAX_BATCH

    def __enter__(self) -> "VJEPASidecarClient":
        with self._lock:
            if self._process is not None:
                raise VJEPASidecarError("sidecar is already running")
            try:
                self._process = subprocess.Popen(
                    self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                )
                reply, _ = self._request("ping", maximum_reply_bytes=0)
                maximum = reply.get("max_batch")
                if (reply.get("model_revision") != VJEPA_MODEL_REVISION
                        or reply.get("dtype") != "float16"
                        or re.fullmatch(r"cuda:[0-9]+", str(reply.get("device"))) is None
                        or type(maximum) is not int or not 1 <= maximum <= _MAX_BATCH):
                    raise VJEPASidecarError("unexpected model, device, dtype, or batch limit in sidecar handshake")
                self.model_sha256 = self.expected_model_sha256
                self.max_batch = maximum
                return self
            except OSError as exc:
                self._stop()
                raise VJEPASidecarError("cannot spawn sidecar: {}".format(exc)) from exc
            except BaseException:
                self._stop()
                raise


    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._stop()

    def _stop(self) -> None:
        process = self._process
        self._process = None
        self.model_sha256 = None
        if process is None:
            return
        if process.poll() is None:
            process.kill()
        process.wait()
        if self._io_thread is not None:
            self._io_thread.join()
            self._io_thread = None
        process.stdin.close()
        process.stdout.close()

    def _request(
        self,
        op: str,
        maximum_reply_bytes: int,
        clips: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Any], bytes]:
        process = self._process
        if process is None:
            raise VJEPASidecarError("sidecar is not running")
        self._request_id += 1
        request = {"id": self._request_id, "op": op, "payload_nbytes": 0}
        if clips is not None:
            request.update(shape=list(clips.shape), dtype="uint8", payload_nbytes=clips.nbytes)
        encoded = json.dumps(request, separators=(",", ":")).encode("utf-8")
        result: Queue = Queue(maxsize=1)

        def exchange() -> None:
            try:
                process.stdin.write(_HEADER_SIZE.pack(len(encoded)) + encoded)
                if clips is not None:
                    process.stdin.write(memoryview(clips).cast("B"))
                process.stdin.flush()
                size, = _HEADER_SIZE.unpack(_read_exact(process.stdout, _HEADER_SIZE.size))
                if not 0 < size <= _MAX_HEADER_BYTES:
                    raise VJEPASidecarError("invalid sidecar header length")
                reply = json.loads(_read_exact(process.stdout, size).decode("utf-8"))
                if (not isinstance(reply, dict) or type(reply.get("id")) is not int
                        or reply["id"] != request["id"]):
                    raise VJEPASidecarError("mismatched sidecar request ID")
                size = reply.get("payload_nbytes")
                if type(size) is not int or not 0 <= size <= maximum_reply_bytes:
                    raise VJEPASidecarError("invalid sidecar payload length")
                if reply.get("ok") is not True:
                    raise VJEPASidecarError("sidecar rejected {}: {!r}".format(op, reply.get("error")))
                if reply.get("op") != ("pong" if op == "ping" else op):
                    raise VJEPASidecarError("unexpected sidecar reply operation")
                if reply.get("model_sha256") != self.expected_model_sha256:
                    raise VJEPASidecarError("sidecar model SHA-256 mismatch")
                result.put((reply, _read_exact(process.stdout, size)))
            except Exception as exc:
                result.put(exc)

        self._io_thread = Thread(target=exchange, name="vjepa-ipc", daemon=True)
        self._io_thread.start()
        try:
            response = result.get(timeout=self.timeout)
        except Empty as exc:
            raise VJEPASidecarError("sidecar {} timed out after {} seconds".format(op, self.timeout)) from exc
        if isinstance(response, VJEPASidecarError):
            raise response
        if isinstance(response, Exception):
            raise VJEPASidecarError("sidecar {} failed: {}".format(op, response)) from response
        self._io_thread.join()
        self._io_thread = None
        return response

    def extract(self, clips_bthwc: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Extract ordered float32 posture and motion features for both pools."""
        clips = np.ascontiguousarray(_clip_batch(clips_bthwc))
        count = len(clips)
        with self._lock:
            if not 1 <= count <= self.max_batch:
                raise ValueError("extract requires 1 to {} clips".format(self.max_batch))
            try:
                expected_arrays = [
                    {"name": "{}.{}".format(pool, name), "shape": [count, width], "dtype": "<f4"}
                    for pool in VJEPA_POOLINGS for name, width in _ARRAY_SPECS
                ]
                width = len(VJEPA_POOLINGS) * (VJEPA_STATIC_DIM + VJEPA_MOTION_DIM)
                expected_bytes = count * width * np.dtype("<f4").itemsize
                reply, raw = self._request("extract", expected_bytes, clips)
                arrays_header = reply.get("arrays")
                if (arrays_header != expected_arrays or len(raw) != expected_bytes
                        or any(type(dim) is not int for array in arrays_header for dim in array["shape"])):
                    raise VJEPASidecarError("sidecar feature shape or dtype mismatch")
                values = np.frombuffer(raw, dtype="<f4")
                if not np.isfinite(values).all():
                    raise VJEPASidecarError("sidecar returned non-finite features")
                pieces = np.split(values, np.cumsum([count * spec["shape"][1] for spec in expected_arrays[:-1]]))
                arrays = [part.reshape(spec["shape"]) for part, spec in zip(pieces, expected_arrays)]
                return {pool: (arrays[2 * i], arrays[2 * i + 1]) for i, pool in enumerate(VJEPA_POOLINGS)}
            except BaseException:
                self._stop()
                raise


def register_vjepa_client(client: "VJEPASidecarClient") -> str:
    """Register a live sidecar under an opaque process-local token."""
    if client is None:
        raise ValueError("client must be a live VJEPASidecarClient")
    token = uuid.uuid4().hex
    with _VJEPA_CLIENTS_LOCK:
        _VJEPA_CLIENTS[token] = client
    return token


def get_vjepa_client(token: str) -> "VJEPASidecarClient":
    """Look up a registered sidecar without storing its process handles in algorithms."""
    if not isinstance(token, str) or not token:
        raise ValueError("V-JEPA client token must be a nonempty string")
    with _VJEPA_CLIENTS_LOCK:
        try:
            return _VJEPA_CLIENTS[token]
        except KeyError as exc:
            raise VJEPAScorerIntegrityError("unknown or unregistered V-JEPA client token") from exc


def unregister_vjepa_client(token: str) -> None:
    """Remove a sidecar token from the process-local registry."""
    if not isinstance(token, str) or not token:
        raise ValueError("V-JEPA client token must be a nonempty string")
    with _VJEPA_CLIENTS_LOCK:
        _VJEPA_CLIENTS.pop(token, None)


class VJEPAFrameCaptureWrapper(gym.Wrapper):
    """Capture RGB frames and episode coordinates in rollout workers without model inference."""

    def __init__(
        self,
        env: gym.Env,
        *,
        camera_id: str,
        expected_dt: float,
        fps_int: int,
        render_size: int = VJEPA_ONLINE_RENDER_SIZE,
    ) -> None:
        super().__init__(env)
        fps_int = _integer(fps_int, "fps_int", 1)
        expected_dt = float(expected_dt)
        actual_dt = float(getattr(env, "dt", 0.0))
        if not math.isfinite(expected_dt) or expected_dt <= 0:
            raise ValueError("expected_dt must be finite and positive")
        if not math.isfinite(actual_dt) or not math.isclose(
            actual_dt, expected_dt, rel_tol=1e-4, abs_tol=1e-6
        ):
            raise ValueError(
                "VJEPAFrameCaptureWrapper dt mismatch: expected {}, got {}".format(
                    expected_dt, actual_dt
                )
            )
        implied_fps = int(round(1.0 / expected_dt))
        if implied_fps != fps_int:
            raise ValueError(
                "VJEPAFrameCaptureWrapper fps mismatch: expected_dt={} implies {}, got {}".format(
                    expected_dt, implied_fps, fps_int
                )
            )
        render_size = _integer(render_size, "render_size", 64)
        if render_size > 512:
            raise ValueError("render_size must be at most 512")
        self._camera_id = str(camera_id)
        self._fps_int = fps_int
        self._render_size = render_size
        self._ep_uid = self._new_ep_uid()
        self._ep_step = 0

    @staticmethod
    def _new_ep_uid() -> int:
        return int(uuid.uuid4().int & ((1 << 63) - 1))

    def _render_rgb(self) -> np.ndarray:
        frame = self.env.physics.render(
            height=self._render_size,
            width=self._render_size,
            camera_id=self._camera_id,
        )
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        if arr.shape != (self._render_size, self._render_size, 3):
            raise RuntimeError("Unexpected rendered frame shape: {}".format(arr.shape))
        return arr

    def reset(self, **kwargs: Any) -> Any:
        obs = self.env.reset(**kwargs)
        self._ep_uid = self._new_ep_uid()
        self._ep_step = 0
        return obs

    def step(self, action: Any) -> Tuple[Any, float, bool, Dict[str, Any]]:
        obs, reward, done, info = self.env.step(action)
        out_info = dict(info) if info is not None else {}
        out_info["vjepa_rgb"] = self._render_rgb()
        out_info["vjepa_ep_uid"] = np.int64(self._ep_uid)
        out_info["vjepa_ep_step"] = np.int32(self._ep_step)
        out_info["vjepa_ep_term"] = np.bool_(bool(done))
        out_info["vjepa_fps_int"] = np.int32(self._fps_int)
        self._ep_step += 1
        return obs, reward, done, out_info


def _project_imports() -> None:
    """Resolve METRA in the project checkout or the adjacent upstream checkout."""
    for path in (_HERE.parent, _HERE.parent / "METRA", _SOURCE_PROJECT / "METRA"):
        if str(path) not in sys.path and path.is_dir():
            sys.path.append(str(path))
        garage = path / "garaged" / "src"
        if str(garage) not in sys.path and garage.is_dir():
            sys.path.append(str(garage))


class _PoolingHead(nn.Module):
    def __init__(self, params: Dict[str, Any]) -> None:
        super().__init__()
        for name, shape in _TENSOR_SHAPES.items():
            value = torch.as_tensor(params[name], dtype=torch.float32).detach().cpu().clone()
            if value.shape != shape or not torch.isfinite(value).all():
                raise VJEPAScorerIntegrityError("invalid head parameter {}".format(name))
            if name in ("motion_scaler_scale", "static_std", "motion_std") and (value <= 0).any():
                raise VJEPAScorerIntegrityError("nonpositive head scale {}".format(name))
            self.register_buffer(name, value)

    def score(self, z_st: np.ndarray, x_mo: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        _project_imports()
        from hierarchical_dodont.dino_scorer import _raw_head_streams, fuse_posture_and_motion

        params = {name: value.detach().cpu().numpy() for name, value in self.named_buffers()}
        static_raw, motion_raw = _raw_head_streams(z_st, x_mo, params)
        full, _, static, motion, _ = fuse_posture_and_motion(
            static_raw, motion_raw, static_mean=float(params["static_mean"]),
            static_std=float(params["static_std"]), motion_mean=float(params["motion_mean"]),
            motion_std=float(params["motion_std"]), gate_mode=_GATE_MODE, squash_temp=VJEPA_SQUASH_TEMP,
        )
        return full, static, motion


class VJEPAHead(nn.Module):
    """Frozen posture prototypes, motion probe, and calibration for each pooling scheme."""

    def __init__(self, head_params: Dict[str, Any], model_sha256: str = VJEPA_MODEL_SHA256) -> None:
        super().__init__()
        self.model_sha256 = _digest(model_sha256, "head model SHA-256")
        if set(head_params) != set(VJEPA_POOLINGS):
            raise VJEPAScorerIntegrityError("head must contain both pooling schemes")
        self.pools = nn.ModuleDict({pool: _PoolingHead(head_params[pool]) for pool in VJEPA_POOLINGS})
        self.eval().requires_grad_(False)

    def score_features(
        self, pool: str, z_st: np.ndarray, x_mo: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_st, x_mo = np.asarray(z_st), np.asarray(x_mo)
        if (z_st.ndim != 2 or z_st.shape[1] != VJEPA_STATIC_DIM
                or x_mo.shape != (len(z_st), VJEPA_MOTION_DIM)
                or not np.isfinite(z_st).all() or not np.isfinite(x_mo).all()):
            raise VJEPAScorerIntegrityError("invalid V-JEPA feature arrays")
        return self.pools[pool].score(z_st, x_mo)


def load_vjepa_head(
    path: Path = DEFAULT_VJEPA_HEAD_PATH, *, expected_sha256: Optional[str] = None
) -> VJEPAHead:
    """Verify the head's exact bytes before restricted torch deserialization."""
    path = Path(path)
    raw = path.read_bytes()
    if expected_sha256 is None:
        expected_sha256 = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    expected = _digest(expected_sha256, "expected head SHA-256")
    actual = sha256(raw).hexdigest()
    if actual != expected:
        raise VJEPAScorerIntegrityError("head SHA-256 mismatch: expected {}, got {}".format(expected, actual))
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("format_version") != VJEPA_FORMAT_VERSION
            or payload.get("model_revision") != VJEPA_MODEL_REVISION
            or payload.get("model_sha256") != VJEPA_MODEL_SHA256
            or payload.get("gate_mode") != _GATE_MODE or payload.get("squash_temp") != VJEPA_SQUASH_TEMP):
        raise VJEPAScorerIntegrityError("incompatible V-JEPA head format or model")
    head = VJEPAHead(payload["head_params"], model_sha256=payload["model_sha256"])
    head.sha256 = actual
    return head


def score_vjepa_clips(
    client: VJEPASidecarClient, head: VJEPAHead, clips_bthwc: np.ndarray, batch_size: int = 16
) -> Dict[str, np.ndarray]:
    """Score already-gathered causal clips in input order with both pooling heads."""
    clips = _clip_batch(clips_bthwc)
    batch_size = min(_integer(batch_size, "batch_size", 1), client.max_batch)
    if client.model_sha256 != head.model_sha256:
        raise VJEPAScorerIntegrityError("sidecar model SHA-256 does not match the head")
    output = {name: np.empty(len(clips), dtype=np.float32) for names in _OUTPUT_NAMES.values() for name in names}
    for start in range(0, len(clips), batch_size):
        stop = start + batch_size
        features = client.extract(clips[start:stop])
        for pool, names in _OUTPUT_NAMES.items():
            for name, values in zip(names, head.score_features(pool, *features[pool])):
                output[name][start:stop] = values
    return output


def score_vjepa_epoch_paths(
    client: VJEPASidecarClient,
    head: VJEPAHead,
    paths: Sequence[Dict[str, Any]],
    *,
    pooling: str,
    batch_size: int = 16,
    anchor_stride: Optional[int] = None,
) -> Dict[str, Any]:
    """Score causal five-Hz anchors and hold scores within contiguous episode runs."""
    if pooling not in VJEPA_POOLINGS:
        raise ValueError("pooling must be one of {!r}, got {!r}".format(VJEPA_POOLINGS, pooling))
    batch_size = _integer(batch_size, "batch_size", 1)
    if not paths:
        if anchor_stride is None:
            raise ValueError("cannot resolve the default V-JEPA anchor stride without a path fps_int")
        return {
            "vjepa_static_mean": 0.0,
            "vjepa_motion_mean": 0.0,
            "vjepa_anchor_clips": 0,
            "resolved_anchor_stride": _integer(anchor_stride, "anchor_stride", 1),
        }

    metadata_keys = (
        "vjepa_rgb", "vjepa_ep_uid", "vjepa_ep_step", "vjepa_ep_term", "vjepa_fps_int"
    )
    path_meta: List[Dict[str, Any]] = []
    frames_per_second: Optional[int] = None
    resolved_stride: Optional[int] = None
    render_shape: Optional[Tuple[int, int]] = None

    for path in paths:
        env_infos = path.get("env_infos")
        if not isinstance(env_infos, dict):
            raise KeyError("Missing dict path['env_infos'] for V-JEPA scoring")
        for key in metadata_keys:
            if key not in env_infos:
                raise KeyError(
                    "Missing {!r} in path['env_infos']; VJEPAFrameCaptureWrapper is required".format(key)
                )
        rgb = np.asarray(env_infos.pop("vjepa_rgb"))
        ep_uid = np.asarray(env_infos.pop("vjepa_ep_uid"))
        ep_step = np.asarray(env_infos.pop("vjepa_ep_step"))
        ep_term = np.asarray(env_infos.pop("vjepa_ep_term"))
        fps_values = np.asarray(env_infos.pop("vjepa_fps_int"))
        if "actions" not in path:
            raise KeyError("Missing path['actions'] for V-JEPA scoring")
        length = len(path["actions"])
        if (rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[0] != length
                or rgb.shape[3] != 3 or rgb.shape[1] != rgb.shape[2]
                or any(not 64 <= size <= 512 for size in rgb.shape[1:3])):
            raise ValueError("vjepa_rgb must be supported uint8 [T,H,W,3] and match path actions")
        current_render_shape = (int(rgb.shape[1]), int(rgb.shape[2]))
        if render_shape is None:
            render_shape = current_render_shape
        elif current_render_shape != render_shape:
            raise ValueError("all V-JEPA paths in an epoch must use the same render dimensions")
        if any(array.shape != (length,) for array in (ep_uid, ep_step, ep_term, fps_values)):
            raise ValueError("V-JEPA episode metadata shapes must each be [T]")
        if (ep_uid.dtype.kind not in "iu" or ep_step.dtype.kind not in "iu"
                or fps_values.dtype.kind not in "iu" or ep_term.dtype.kind != "b"):
            raise ValueError("V-JEPA episode metadata has invalid dtypes")
        if length == 0:
            raise ValueError("V-JEPA paths must contain at least one action")
        if np.any(fps_values <= 0) or not np.all(fps_values == fps_values[0]):
            raise ValueError("vjepa_fps_int must be one positive rate per path")
        fps_int = _integer(fps_values[0], "vjepa_fps_int", 1)
        if frames_per_second is None:
            frames_per_second = fps_int
            resolved_stride = resolve_vjepa_anchor_stride(fps_int, anchor_stride)
        elif fps_int != frames_per_second:
            raise ValueError("all V-JEPA paths in an epoch must use the same fps_int")
        path_meta.append({
            "rgb": rgb,
            "ep_uid": ep_uid,
            "ep_step": ep_step,
            "ep_term": ep_term,
            "outputs": {
                "behavior_score": np.zeros(length, dtype=np.float32),
                "behavior_prob": np.full(length, 0.5, dtype=np.float32),
                "behavior_warmup": np.ones(length, dtype=np.float32),
                "vjepa_static_u": np.zeros(length, dtype=np.float32),
                "vjepa_motion_u": np.zeros(length, dtype=np.float32),
                "vjepa_is_anchor": np.zeros(length, dtype=np.float32),
            },
        })

    if frames_per_second is None or resolved_stride is None:
        raise ValueError("could not resolve V-JEPA frame rate")
    offsets = build_causal_16frame_offsets(frames_per_second)
    max_offset = int(offsets[0])
    anchor_locations: List[Tuple[int, int, int]] = []

    for path_index, path_data in enumerate(path_meta):
        rgb = path_data["rgb"]
        ep_uid = path_data["ep_uid"]
        ep_step = path_data["ep_step"]
        ep_term = path_data["ep_term"]
        length = len(rgb)
        run_start = 0
        for boundary in range(1, length + 1):
            if boundary < length:
                contiguous = (
                    ep_uid[boundary] == ep_uid[boundary - 1]
                    and int(ep_step[boundary]) == int(ep_step[boundary - 1]) + 1
                    and not bool(ep_term[boundary - 1])
                )
                if contiguous:
                    continue
            run_end = boundary
            run_length = run_end - run_start
            for local_anchor in range(max_offset, run_length, resolved_stride):
                frame_indices = local_anchor - offsets
                if np.any(frame_indices < 0) or np.any(frame_indices > local_anchor):
                    raise VJEPAScorerIntegrityError("causal V-JEPA anchor generated an invalid clip")
                global_anchor = run_start + local_anchor
                hold_stop = min(global_anchor + resolved_stride, run_end)
                anchor_locations.append((path_index, global_anchor, hold_stop))
            run_start = boundary

    static_values = np.empty(0, dtype=np.float32)
    motion_values = np.empty(0, dtype=np.float32)
    if anchor_locations:
        if render_shape is None:
            raise VJEPAScorerIntegrityError("V-JEPA render dimensions were not recorded")
        clips = np.empty(
            (len(anchor_locations), 16, render_shape[0], render_shape[1], 3), dtype=np.uint8
        )
        for clip_index, (path_index, anchor, _hold_stop) in enumerate(anchor_locations):
            rgb = path_meta[path_index]["rgb"]
            clips[clip_index] = rgb[anchor - offsets]
        scored = score_vjepa_clips(
            client, head, clips, batch_size=batch_size
        )
        for name, values in scored.items():
            values = np.asarray(values)
            if (values.shape != (len(anchor_locations),) or not np.isfinite(values).all()
                    or np.any(values < -1.0) or np.any(values > 1.0)):
                raise VJEPAScorerIntegrityError(
                    "V-JEPA {} scores must be finite and in [-1,1]".format(name)
                )
        full_key, static_key, motion_key = _OUTPUT_NAMES[pooling]
        full_values = np.asarray(scored[full_key], dtype=np.float32)
        static_values = np.asarray(scored[static_key], dtype=np.float32)
        motion_values = np.asarray(scored[motion_key], dtype=np.float32)

        for score_index, (path_index, anchor, hold_stop) in enumerate(anchor_locations):
            outputs = path_meta[path_index]["outputs"]
            outputs["behavior_score"][anchor:hold_stop] = full_values[score_index]
            outputs["behavior_prob"][anchor:hold_stop] = 0.5 * (full_values[score_index] + 1.0)
            outputs["behavior_warmup"][anchor:hold_stop] = 0.0
            outputs["vjepa_static_u"][anchor:hold_stop] = static_values[score_index]
            outputs["vjepa_motion_u"][anchor:hold_stop] = motion_values[score_index]
            outputs["vjepa_is_anchor"][anchor] = 1.0

    for path, path_data in zip(paths, path_meta):
        env_infos = path["env_infos"]
        env_infos.update(path_data["outputs"])

    return {
        "vjepa_static_mean": float(np.mean(static_values)) if len(static_values) else 0.0,
        "vjepa_motion_mean": float(np.mean(motion_values)) if len(motion_values) else 0.0,
        "vjepa_anchor_clips": int(len(anchor_locations)),
        "resolved_anchor_stride": int(resolved_stride),
    }


def validate_vjepa_execution_env(
    ex: Any,
    *,
    expected_vjepa_batch_size: Optional[int] = None,
    expected_vjepa_pooling: Optional[str] = None,
    expected_vjepa_anchor_stride: Optional[int] = None,
    label: str = "run",
) -> None:
    """Validate the online V-JEPA execution contract in a run manifest."""
    if not isinstance(ex, dict):
        raise VJEPAScorerIntegrityError("{} missing execution_env dict.".format(label))
    if str(ex.get("device", "")) != "cuda":
        raise VJEPAScorerIntegrityError(
            "{} must run on device='cuda', got {!r}.".format(label, ex.get("device"))
        )
    n_parallel = ex.get("n_parallel")
    if isinstance(n_parallel, bool) or not isinstance(n_parallel, int) or n_parallel != 4:
        raise VJEPAScorerIntegrityError(
            "{} must use n_parallel=4, got {!r}.".format(label, n_parallel)
        )
    if ex.get("local_sampler") is not False:
        raise VJEPAScorerIntegrityError(
            "{} must use local_sampler=False, got {!r}.".format(label, ex.get("local_sampler"))
        )
    if str(ex.get("start_method", "")) != "spawn":
        raise VJEPAScorerIntegrityError(
            "{} must use start_method='spawn', got {!r}.".format(label, ex.get("start_method"))
        )
    if str(ex.get("mujoco_gl", "")).lower() != "egl":
        raise VJEPAScorerIntegrityError(
            "{} must use mujoco_gl='egl', got {!r}.".format(label, ex.get("mujoco_gl"))
        )
    if ex.get("replay_has_rgb") is not False:
        raise VJEPAScorerIntegrityError("{} must verify replay_has_rgb=False.".format(label))
    if ex.get("sac_updates_ran") is not True:
        raise VJEPAScorerIntegrityError("{} must verify sac_updates_ran=True.".format(label))
    if expected_vjepa_batch_size is not None:
        expected_batch_size = _integer(
            expected_vjepa_batch_size, "expected_vjepa_batch_size", 1
        )
        actual_batch_size = ex.get("vjepa_batch_size")
        if (isinstance(actual_batch_size, bool) or not isinstance(actual_batch_size, int)
                or actual_batch_size != expected_batch_size):
            raise VJEPAScorerIntegrityError(
                "{} vjepa_batch_size={!r} != expected {}.".format(
                    label, actual_batch_size, expected_batch_size
                )
            )
    if expected_vjepa_pooling is not None:
        if expected_vjepa_pooling not in VJEPA_POOLINGS:
            raise ValueError("expected_vjepa_pooling must be one of {!r}".format(VJEPA_POOLINGS))
        if ex.get("vjepa_pooling") != expected_vjepa_pooling:
            raise VJEPAScorerIntegrityError(
                "{} vjepa_pooling={!r} != expected {!r}.".format(
                    label, ex.get("vjepa_pooling"), expected_vjepa_pooling
                )
            )
    if expected_vjepa_anchor_stride is not None:
        expected_stride = _integer(
            expected_vjepa_anchor_stride, "expected_vjepa_anchor_stride", 1
        )
        actual_stride = ex.get("vjepa_anchor_stride")
        if (isinstance(actual_stride, bool) or not isinstance(actual_stride, int)
                or actual_stride != expected_stride):
            raise VJEPAScorerIntegrityError(
                "{} vjepa_anchor_stride={!r} != expected {}.".format(
                    label, actual_stride, expected_stride
                )
            )


def _render_source(source_dir: Path):
    _project_imports()
    from hierarchical_dodont.embodiments import get_embodiment, make_quadruped_physics
    from hierarchical_dodont.framediff_scorer import (
        CLIP_START_INDEX, CLIP_STOP_INDEX, CLIP_STRIDE, EXPECTED_PHYSICS_DIM,
        EXPECTED_RAW_STEPS, PAIRED_FOLDS, PINNED_SOURCE_SHA256,
    )

    if {name for pair in PAIRED_FOLDS for name in pair} != set(PINNED_SOURCE_SHA256):
        raise VJEPAScorerIntegrityError("paired folds must cover the pinned source files")
    physics = make_quadruped_physics(get_embodiment("quad_nominal"), color=True)
    try:
        for fold, (do_file, dont_file) in enumerate(PAIRED_FOLDS):
            for name, label in ((do_file, 1), (dont_file, 0)):
                raw = (source_dir / name).read_bytes()
                if sha256(raw).hexdigest() != PINNED_SOURCE_SHA256[name]:
                    raise VJEPAScorerIntegrityError("source SHA-256 mismatch for {}".format(name))
                with np.load(io.BytesIO(raw), allow_pickle=False) as source:
                    states = np.asarray(source["physics"], dtype=np.float64)
                if states.shape != (EXPECTED_RAW_STEPS, EXPECTED_PHYSICS_DIM) or not np.isfinite(states).all():
                    raise VJEPAScorerIntegrityError("invalid simulator states in {}".format(name))
                states = states[CLIP_START_INDEX:CLIP_STOP_INDEX:CLIP_STRIDE]
                frames = np.empty((150, 128, 128, 3), dtype=np.uint8)
                if len(states) != len(frames):
                    raise VJEPAScorerIntegrityError("expected 150 frames in {}".format(name))
                for index, state in enumerate(states):
                    physics.set_state(state)
                    physics.forward()
                    frames[index] = physics.render(height=128, width=128, camera_id="y")
                yield name, label, fold, frames
    finally:
        physics.free()


def _extract_source(
    client: VJEPASidecarClient, source_dir: Path,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray, Dict[str, Any]]:
    from hierarchical_dodont.dino_scorer import _generate_color_jitter_views

    anchors = np.arange(38, 150, 2)
    windows = build_causal_16frame_indices(150, anchors, 25)
    static = {pool: [] for pool in VJEPA_POOLINGS}
    motion = {pool: [] for pool in VJEPA_POOLINGS}
    labels: List[int] = []
    folds: List[int] = []
    seconds = 0.0
    requests = 0
    clips = 0
    for name, label, fold, frames in _render_source(source_dir):
        source_static = {pool: [] for pool in VJEPA_POOLINGS}
        for view_index, view in enumerate(_generate_color_jitter_views(frames)):
            view_static = {pool: [] for pool in VJEPA_POOLINGS}
            for start in range(0, len(windows), client.max_batch):
                batch = view[windows[start:start + client.max_batch]]
                start_time = perf_counter()
                features = client.extract(batch)
                seconds += perf_counter() - start_time
                requests += 1
                clips += len(batch)
                for pool, (z_st, x_mo) in features.items():
                    view_static[pool].append(z_st)
                    if view_index == 0:
                        motion[pool].append(x_mo)
            for pool in VJEPA_POOLINGS:
                source_static[pool].append(np.concatenate(view_static[pool]))
        for pool in VJEPA_POOLINGS:
            static[pool].append(np.stack(source_static[pool]))
        labels.extend([label] * len(windows))
        folds.extend([fold] * len(windows))
        print("V-JEPA source {} complete ({} encoded clips)".format(name, clips), file=sys.stderr, flush=True)

    features = {
        pool: (np.concatenate(static[pool], axis=1), np.concatenate(motion[pool], axis=0))
        for pool in VJEPA_POOLINGS
    }
    if len(labels) != 448 or clips != 6 * len(labels):
        raise VJEPAScorerIntegrityError("unexpected source window or view count")
    throughput = {"encoded_clips": clips, "requests": requests, "seconds": seconds, "clips_per_second": clips / seconds}
    return features, np.asarray(labels), np.asarray(folds), throughput


def _fit_params(
    z_views: np.ndarray, x_mo: np.ndarray, labels: np.ndarray, train: np.ndarray, c: float,
    stats: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    from hierarchical_dodont.dino_scorer import _fit_posture_gated_head_on_embeddings

    return _fit_posture_gated_head_on_embeddings(
        z_views[0, train], x_mo[train], labels[train], c_val=c,
        gate_mode=_GATE_MODE, squash_temp=VJEPA_SQUASH_TEMP,
        z_static_fit=z_views[:, train].reshape(-1, VJEPA_STATIC_DIM),
        y_static_fit=np.tile(labels[train], z_views.shape[0]),
        static_stats_override=None if stats is None else stats["static"],
        motion_stats_override=None if stats is None else stats["motion"],
    )


def _metrics(labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, scores >= 0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def _validation_scores(
    z_views: np.ndarray, x_mo: np.ndarray, labels: np.ndarray, train: np.ndarray,
    validation: np.ndarray, c: float,
) -> Dict[str, Dict[str, float]]:
    from hierarchical_dodont.dino_scorer import _score_embeddings_with_head_params

    params = _fit_params(z_views, x_mo, labels, train, c)
    full, _, static, motion, _ = _score_embeddings_with_head_params(z_views[0, validation], x_mo[validation], params)
    return {name: _metrics(labels[validation], scores) for name, scores in zip(
        ("full", "static", "motion"), (full, static, motion)
    )}


def _select_c(
    z_views: np.ndarray, x_mo: np.ndarray, labels: np.ndarray, fold_ids: np.ndarray,
    eligible_folds: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    eligible = np.isin(fold_ids, eligible_folds)
    best_c = VJEPA_C_GRID[0]
    best_pair = (-1.0, -1.0)
    for c in VJEPA_C_GRID:
        metrics = []
        for fold in eligible_folds:
            train = eligible & (fold_ids != fold)
            validation = eligible & (fold_ids == fold)
            metrics.append(_validation_scores(z_views, x_mo, labels, train, validation, c)["full"])
        pair = tuple(float(np.mean([row[key] for row in metrics])) for key in ("balanced_accuracy", "roc_auc"))
        # The grid is ascending, so exact ties retain the strongest regularization.
        if pair > best_pair:
            best_c, best_pair = c, pair
    return best_c, dict(zip(("balanced_accuracy", "roc_auc"), best_pair))


def _deployment_oof_stats(
    z_views: np.ndarray, x_mo: np.ndarray, labels: np.ndarray, fold_ids: np.ndarray, c: float,
) -> Dict[str, Tuple[float, float]]:
    from hierarchical_dodont.dino_scorer import _raw_head_streams

    raw_static, raw_motion = [], []
    for fold in np.unique(fold_ids):
        held = fold_ids == fold
        params = _fit_params(z_views, x_mo, labels, ~held, c)
        proto = params["mu_do"].astype(np.float64) - params["mu_dont"].astype(np.float64)
        raw_static.append(z_views[:, held].reshape(-1, VJEPA_STATIC_DIM).astype(np.float64) @ proto)
        _, motion = _raw_head_streams(z_views[0, held], x_mo[held], params)
        raw_motion.append(motion)
    stats = {}
    for name, values in (("static", raw_static), ("motion", raw_motion)):
        scores = np.concatenate(values)
        stats[name] = (float(scores.mean()), max(float(scores.std()), 1e-6))
    return stats


def _fit_pool(
    z_views: np.ndarray, x_mo: np.ndarray, labels: np.ndarray, fold_ids: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    folds = np.unique(fold_ids)
    outer = []
    for fold in folds:
        # Inner model selection and all outer fitting/calibration exclude the held pair.
        outer_test = fold_ids == fold
        c, inner = _select_c(z_views, x_mo, labels, fold_ids, folds[folds != fold])
        scores = _validation_scores(z_views, x_mo, labels, ~outer_test, outer_test, c)
        outer.append({"fold": int(fold), "selected_C": c, "inner_mean": inner, "scores": scores})

    outer_mean = {
        stream: {key: float(np.mean([row["scores"][stream][key] for row in outer]))
                 for key in ("balanced_accuracy", "roc_auc")}
        for stream in ("full", "static", "motion")
    }
    c, deployment_cv = _select_c(z_views, x_mo, labels, fold_ids, folds)
    stats = _deployment_oof_stats(z_views, x_mo, labels, fold_ids, c)
    final = _fit_params(z_views, x_mo, labels, np.ones(len(labels), dtype=bool), c, stats)
    return final, {
        "outer_cv": {"folds": outer, "mean": outer_mean},
        "deployment": {"selected_C": c, "selection_cv_mean": deployment_cv,
                       "oof": {name: {"mean": mean, "std": std} for name, (mean, std) in stats.items()}},
    }


def _publish(output_path: Path, payload: bytes, metadata: Dict[str, Any], digest: str) -> None:
    # Install the digest last. On interruption a retry can complete identical members.
    members = {
        output_path.with_suffix(".meta.json"): (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        output_path: payload,
        output_path.with_suffix(".sha256"): (digest + "\n").encode("ascii"),
    }
    for path, expected in members.items():
        if path.exists() and path.read_bytes() != expected:
            raise VJEPAScorerIntegrityError("cannot replace existing V-JEPA bundle member {}".format(path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for path, data in members.items():
        staging = path.with_name("{}.{}.{}.tmp".format(path.name, os.getpid(), uuid.uuid4().hex))
        fd = os.open(str(staging), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            with os.fdopen(fd, "wb") as stream:
                fd = None
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(str(staging), str(path))
            except FileExistsError:
                if path.read_bytes() != data:
                    raise VJEPAScorerIntegrityError("concurrent conflicting bundle member {}".format(path))
        finally:
            if fd is not None:
                os.close(fd)
            try:
                staging.unlink()
            except FileNotFoundError:
                pass


def train_and_publish_vjepa_bundle(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    vjepa_python: Path = DEFAULT_VJEPA_PYTHON,
    output_path: Path = DEFAULT_VJEPA_HEAD_PATH,
) -> Dict[str, Any]:
    """Fit the two source-only heads, evaluate paired nested CV, and publish the deployment fit."""
    _project_imports()
    from hierarchical_dodont.framediff_scorer import PAIRED_FOLDS, PINNED_SOURCE_SHA256
    from threadpoolctl import threadpool_limits

    output_path = Path(output_path)
    if output_path.suffix != ".pt":
        raise ValueError("output_path must name a .pt bundle")
    with VJEPASidecarClient(vjepa_python) as client:
        features, labels, folds, throughput = _extract_source(client, Path(source_dir))
    params, pools = {}, {}
    with threadpool_limits(limits=1, user_api="blas"):
        for pool, (z_views, x_mo) in features.items():
            params[pool], pools[pool] = _fit_pool(z_views, x_mo, labels, folds)
    head = VJEPAHead(params)
    metadata = {
        "format_version": VJEPA_FORMAT_VERSION,
        "model_id": VJEPA_MODEL_ID,
        "model_revision": VJEPA_MODEL_REVISION,
        "model_sha256": VJEPA_MODEL_SHA256,
        "posture_readout": "final-token posture readout (tubelets 6 and 7, bidirectional attention within the causal clip)",
        "gate_mode": _GATE_MODE,
        "squash_temp": VJEPA_SQUASH_TEMP,
        "source": {"embodiment": "quad_nominal", "fps": 25, "camera_id": "y", "render_size": 128,
                   "frames_per_episode": 150, "window_count": int(len(labels)), "offset_ticks": build_causal_16frame_offsets(25).tolist(),
                   "anchor_stride": 2, "color_jitter_views": 6, "paired_folds": PAIRED_FOLDS,
                   "sha256": PINNED_SOURCE_SHA256},
        "poolings": pools,
    }
    buffer = io.BytesIO()
    torch.save({
        **metadata,
        "head_params": {pool: dict(head.pools[pool].named_buffers()) for pool in VJEPA_POOLINGS},
    }, buffer)
    payload = buffer.getvalue()
    digest = sha256(payload).hexdigest()
    metadata["head_sha256"] = digest
    _publish(output_path, payload, metadata, digest)
    load_vjepa_head(output_path, expected_sha256=digest)
    return {**metadata, "output_path": str(output_path.resolve()), "cuda_sidecar_throughput": throughput}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--vjepa-python", type=Path, default=DEFAULT_VJEPA_PYTHON)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_VJEPA_HEAD_PATH)
    args = parser.parse_args()
    print(json.dumps(train_and_publish_vjepa_bundle(args.source_dir, args.vjepa_python, args.output_path), indent=2))


if __name__ == "__main__":
    main()
