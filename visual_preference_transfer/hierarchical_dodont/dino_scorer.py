"""Frozen DINOv2 ViT-S/14 posture-gated visual reward and GPU-batched epoch scorer.

Architecture & Scientific Contract:
  1. Pure Python-3.8 PyTorch `DINOv2ViTSmall` matching Meta's `dinov2_vits14_pretrain.pth`
     (`strict=True`, pre-deserialization SHA-256 pinned, `F.scaled_dot_product_attention`).
  2. Trained strictly on the 8 pinned `quad_nominal` Do/Don't episodes (zero target data):
     - Static Posture Stream (`static_cosine_proto`): zero-parameter cosine prototype
       difference `cos(z_t, mu_do) - cos(z_t, mu_dont)` on L2-normalized 224x224 CLS tokens.
     - Temporal Motion Stream (`patch_delta`): standardized L2 LogisticRegression on 1156-d
       224x224 patch-token temporal delta features (`C` chosen strictly inside 4-fold
       `quad_nominal` paired episode CV).
     - Predeclared Posture-Gated Bounded Fusion (prevents motion-only tumbling hacks):
         u_st = tanh((s_st - mu_st) / (1.5 * std_st))
         u_mo = tanh((s_mo - mu_mo) / (1.5 * std_mo))
         u_mo_gated = u_mo if u_mo <= 0 else 0.5 * (1.0 + u_st) * u_mo
         behavior_score = 0.5 * u_st + 0.5 * u_mo_gated in (-1, 1)
         behavior_prob = 0.5 * (behavior_score + 1.0) in (0, 1)
  3. Rollout workers run zero ViT math: `DinoFrameCaptureWrapper` renders 128x128x3 uint8
     frames and attaches contiguous episode metadata; `score_dino_epoch_paths()` pops
     `dino_rgb` BEFORE replay insertion, runs bounded GPU microbatches in `inference_mode`,
     preserves pair alignment across microbatch chunk boundaries, and emits scalar
     `(behavior_score, behavior_prob, behavior_warmup, dino_static_u, dino_motion_u)`.
"""

import argparse
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gym
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _THIS_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hierarchical_dodont.embodiments import get_embodiment, make_quadruped_physics  # noqa: E402
from hierarchical_dodont.framediff_scorer import (  # noqa: E402
    CLIP_START_INDEX,
    CLIP_STOP_INDEX,
    CLIP_STRIDE,
    DEFAULT_SOURCE_DIR,
    PAIRED_FOLDS,
    PINNED_SOURCE_SHA256,
)


def _is_strict_hex_sha256(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip().lower()
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def _verify_pinned_source_dir(source_dir: Path) -> None:
    root = Path(source_dir)
    for fname, exp_sha in PINNED_SOURCE_SHA256.items():
        fp = root / fname
        if not fp.is_file():
            raise DinoScorerIntegrityError("Missing pinned quad_nominal source file: {}".format(fp))
        actual = sha256(fp.read_bytes()).hexdigest()
        if actual != exp_sha:
            raise DinoScorerIntegrityError(
                "Source SHA-256 mismatch for {}: expected {}, got {}".format(fname, exp_sha, actual)
            )


def _atomic_write_new_file(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".dino_tmp_", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(str(tmp_path), str(dest))
        except FileExistsError:
            if dest.read_bytes() != data:
                raise DinoScorerIntegrityError(
                    "Immutable destination {} already exists with different contents.".format(dest)
                )
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


IMMUTABLE_BUILD_MEMBERS: Tuple[str, ...] = (
    "dino_head.pt",
    "dino_head.sha256",
    "dino_head.meta.json",
)


def _directories_identical(staging_dir: Path, target_dir: Path) -> bool:
    """Verify exact byte equality of all immutable build members, ignoring existing ready_bundle_*.json files."""
    for name in IMMUTABLE_BUILD_MEMBERS:
        st_f = staging_dir / name
        tg_f = target_dir / name
        if not st_f.is_file() or not tg_f.is_file():
            return False
        if st_f.read_bytes() != tg_f.read_bytes():
            return False
    for p in target_dir.iterdir():
        if p.is_file() and p.name not in IMMUTABLE_BUILD_MEMBERS:
            if not (p.name.startswith("ready_bundle_") and p.name.endswith(".json")):
                return False
    return True


def _atomic_publish_directory(staging_dir: Path, target_dir: Path) -> Path:
    if target_dir.exists():
        if target_dir.is_dir() and _directories_identical(staging_dir, target_dir):
            return target_dir
        raise DinoScorerIntegrityError(
            "Bundle directory {} already exists with conflicting contents.".format(target_dir)
        )
    try:
        os.rename(str(staging_dir), str(target_dir))
    except OSError:
        if target_dir.exists() and target_dir.is_dir() and _directories_identical(staging_dir, target_dir):
            return target_dir
        raise
    return target_dir


def validate_dino_execution_env(
    ex: Any,
    *,
    expected_dino_batch_size: Optional[int] = None,
    label: str = "run",
) -> None:
    """Shared versioned execution-contract check for Stage 2 preflight, Stage 3, and strict summary."""
    if not isinstance(ex, dict):
        raise DinoScorerIntegrityError("{} missing execution_env dict.".format(label))
    if str(ex.get("device", "")) != "cuda":
        raise DinoScorerIntegrityError(
            "{} must run on device='cuda', got {!r}.".format(label, ex.get("device"))
        )
    n_par = ex.get("n_parallel")
    if isinstance(n_par, bool) or not isinstance(n_par, int) or n_par != 4:
        raise DinoScorerIntegrityError(
            "{} must use n_parallel=4, got {!r}.".format(label, n_par)
        )
    if ex.get("local_sampler") is not False:
        raise DinoScorerIntegrityError(
            "{} must use local_sampler=False, got {!r}.".format(label, ex.get("local_sampler"))
        )
    if str(ex.get("start_method", "")) != "spawn":
        raise DinoScorerIntegrityError(
            "{} must use start_method='spawn', got {!r}.".format(label, ex.get("start_method"))
        )
    if str(ex.get("mujoco_gl", "")).lower() != "egl":
        raise DinoScorerIntegrityError(
            "{} must use mujoco_gl='egl', got {!r}.".format(label, ex.get("mujoco_gl"))
        )
    if ex.get("replay_has_rgb") is not False:
        raise DinoScorerIntegrityError("{} must verify replay_has_rgb=False.".format(label))
    if ex.get("sac_updates_ran") is not True:
        raise DinoScorerIntegrityError("{} must verify sac_updates_ran=True.".format(label))
    if expected_dino_batch_size is not None:
        bs = ex.get("dino_batch_size")
        if isinstance(bs, bool) or not isinstance(bs, int) or bs != int(expected_dino_batch_size):
            raise DinoScorerIntegrityError(
                "{} dino_batch_size={!r} != expected {}.".format(
                    label, bs, int(expected_dino_batch_size)
                )
            )

DINO_FORMAT_VERSION = 1
DINO_READY_DESCRIPTOR_VERSION = 1
DINO_PREFLIGHT_PROTOCOL_VERSION = 1
DINO_PREPROC_VERSION = "dinov2_vits14_posture_gated_v1"
DINO_PREPROC_VERSION_V2 = "dinov2_vits14_posture_gated_v2"
VALID_DINO_PREPROC_VERSIONS: Tuple[str, ...] = (
    DINO_PREPROC_VERSION,
    DINO_PREPROC_VERSION_V2,
)
VALID_DINO_GATE_MODES: Tuple[str, ...] = ("half_linear", "neg_only")
DINO_IMAGE_SIZE = 224
DINO_RENDER_SIZE = 128
DINO_SQUASH_TEMP = 1.5
DINO_CV_C_GRID: Tuple[float, ...] = (0.005, 0.02, 0.1, 0.5, 2.0)

DINO_VITS14_EXPECTED_SHA256 = (
    "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
)
DEFAULT_DINO_BACKBONE_PATH = (
    _THIS_DIR / "artifacts" / "pretrained_dino" / "dinov2_vits14_pretrain.pth"
)
DEFAULT_DINO_BUNDLE_ROOT = _THIS_DIR / "artifacts" / "oscar_dino_locked"
DINO_REQUIRED_PREFLIGHT_TARGETS: Tuple[str, ...] = (
    "quad_target_long_light",
    "cheetah",
    "walker",
)

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class DinoScorerIntegrityError(RuntimeError):
    """Raised when a frozen DINOv2 backbone, head, or ready descriptor fails integrity checks."""


# ---------------------------------------------------------------------------
# Pure Python-3.8 PyTorch DINOv2 ViT-S/14 (matches official state_dict)
# ---------------------------------------------------------------------------


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 384) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _Attention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(dim // num_heads)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class _Mlp(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim=dim, num_heads=num_heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim=dim, hidden_dim=dim * 4)
        self.ls2 = _LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DINOv2ViTSmall(nn.Module):
    """Exact Python-3.8 ViT-S/14 matching `dinov2_vits14_pretrain.pth` (`strict=True`)."""

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.interpolate_offset = 0.1
        self.interpolate_antialias = False
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = _PatchEmbed(
            patch_size=patch_size, in_chans=3, embed_dim=embed_dim
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.blocks = nn.ModuleList(
            [_Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed.to(previous_dtype)
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        h0 = h // self.patch_size
        w0 = w // self.patch_size
        M = int(math.sqrt(N))
        if N != M * M:
            raise RuntimeError("Unexpected non-square pos_embed patch count: {}".format(N))
        sh = float(h0 + self.interpolate_offset) / M
        sw = float(w0 + self.interpolate_offset) / M
        patch_pos_embed = F.interpolate(
            patch_pos_embed.reshape(1, M, M, dim).permute(0, 3, 1, 2),
            scale_factor=(sh, sw),
            mode="bicubic",
            antialias=self.interpolate_antialias,
        )
        if tuple(patch_pos_embed.shape[-2:]) != (h0, w0):
            raise RuntimeError(
                "pos_embed interpolation mismatch: expected {}, got {}".format(
                    (h0, w0), tuple(patch_pos_embed.shape[-2:])
                )
            )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(
            previous_dtype
        )

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _C, H, W = x.shape
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.interpolate_pos_encoding(x, H, W)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 0], x[:, 1:]


# ---------------------------------------------------------------------------
# Posture-gated factorized head & scorer
# ---------------------------------------------------------------------------


def compute_patch_delta_features_np(
    patch_prev: np.ndarray,
    patch_curr: np.ndarray,
) -> np.ndarray:
    """Compute 1156-d patch-token delta features from L2-normalized [M, P, D] patch tokens."""
    dp = np.asarray(patch_curr, dtype=np.float32) - np.asarray(patch_prev, dtype=np.float32)
    abs_dp = np.abs(dp)
    patch_mag = np.linalg.norm(dp, axis=-1)
    dp_mean = dp.mean(axis=1)
    dp_abs_mean = abs_dp.mean(axis=1)
    dp_abs_std = abs_dp.std(axis=1)
    mag_stats = np.stack(
        [
            patch_mag.mean(axis=1),
            patch_mag.std(axis=1),
            np.percentile(patch_mag, 90, axis=1),
            np.percentile(patch_mag, 50, axis=1),
        ],
        axis=1,
    ).astype(np.float32)
    return np.concatenate([dp_mean, dp_abs_mean, dp_abs_std, mag_stats], axis=1).astype(
        np.float32
    )


def compute_patch_delta_features_torch(
    patch_prev: torch.Tensor,
    patch_curr: torch.Tensor,
) -> torch.Tensor:
    """Torch equivalent of `compute_patch_delta_features_np` for fast GPU pair scoring."""
    dp = patch_curr.float() - patch_prev.float()
    abs_dp = dp.abs()
    patch_mag = torch.linalg.norm(dp, dim=-1)
    dp_mean = dp.mean(dim=1)
    dp_abs_mean = abs_dp.mean(dim=1)
    dp_abs_std = abs_dp.std(dim=1, unbiased=False)
    mag_mean = patch_mag.mean(dim=1)
    mag_std = patch_mag.std(dim=1, unbiased=False)
    mag_p90 = torch.quantile(patch_mag, 0.90, dim=1)
    mag_p50 = torch.quantile(patch_mag, 0.50, dim=1)
    mag_stats = torch.stack([mag_mean, mag_std, mag_p90, mag_p50], dim=1)
    return torch.cat([dp_mean, dp_abs_mean, dp_abs_std, mag_stats], dim=1)


def fuse_posture_and_motion(
    s_static: np.ndarray,
    s_motion: np.ndarray,
    *,
    static_mean: float,
    static_std: float,
    motion_mean: float,
    motion_std: float,
    squash_temp: float = DINO_SQUASH_TEMP,
    gate_mode: str = "half_linear",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bounded posture-gated fusion in (-1, 1); prevents high-motion inverted reward hacking."""
    if gate_mode not in VALID_DINO_GATE_MODES:
        raise ValueError(
            "Unsupported DINO gate_mode {!r}; expected one of {}.".format(
                gate_mode, VALID_DINO_GATE_MODES
            )
        )
    st_arr = np.asarray(s_static, dtype=np.float64)
    mo_arr = np.asarray(s_motion, dtype=np.float64)
    z_st = (st_arr - float(static_mean)) / max(float(static_std), 1e-6)
    z_mo = (mo_arr - float(motion_mean)) / max(float(motion_std), 1e-6)
    u_st = np.tanh(z_st / float(squash_temp))
    u_mo = np.tanh(z_mo / float(squash_temp))
    if gate_mode == "neg_only":
        pos_gate = np.clip(1.0 + u_st, 0.0, 1.0)
    else:
        pos_gate = 0.5 * (1.0 + u_st)
    u_mo_gated = np.where(u_mo <= 0.0, u_mo, pos_gate * u_mo)
    score = np.clip(0.5 * u_st + 0.5 * u_mo_gated, -1.0, 1.0)
    prob = np.clip(0.5 * (score + 1.0), 0.0, 1.0)
    return (
        score.astype(np.float32),
        prob.astype(np.float32),
        u_st.astype(np.float32),
        u_mo.astype(np.float32),
        u_mo_gated.astype(np.float32),
    )


def _generate_color_jitter_views(frames_nhwc: np.ndarray) -> List[np.ndarray]:
    """Generate 6 deterministic appearance/color-jitter views strictly from source frames."""
    arr = np.asarray(frames_nhwc, dtype=np.uint8)
    f = arr.astype(np.float32)
    gray_1 = np.clip(
        np.rint(0.299 * f[..., 0:1] + 0.587 * f[..., 1:2] + 0.114 * f[..., 2:3]),
        0.0,
        255.0,
    ).astype(np.uint8)
    gray = np.repeat(gray_1, 3, axis=-1)
    perm_gbr = np.ascontiguousarray(arr[..., [1, 2, 0]])
    perm_brg = np.ascontiguousarray(arr[..., [2, 0, 1]])
    warm = np.clip(
        np.rint(f * np.array([1.25, 0.85, 0.80], dtype=np.float32)), 0.0, 255.0
    ).astype(np.uint8)
    cool = np.clip(
        np.rint(f * np.array([0.75, 0.90, 1.15], dtype=np.float32)), 0.0, 255.0
    ).astype(np.uint8)
    return [np.ascontiguousarray(arr), gray, perm_gbr, perm_brg, warm, cool]


class DinoTransferScorer(nn.Module):
    """Frozen DINOv2 backbone + frozen posture-gated head for batched GPU epoch scoring."""

    def __init__(
        self,
        backbone: nn.Module,
        head_params: Dict[str, Any],
        *,
        img_size: int = DINO_IMAGE_SIZE,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.img_size = int(img_size)
        self.squash_temp = float(head_params.get("squash_temp", DINO_SQUASH_TEMP))
        self.gate_mode = str(head_params.get("gate_mode", "half_linear"))
        if self.gate_mode not in VALID_DINO_GATE_MODES:
            raise DinoScorerIntegrityError(
                "Unsupported DINO gate_mode in head_params: {!r}".format(self.gate_mode)
            )
        self.static_mean = float(head_params["static_mean"])
        self.static_std = max(float(head_params["static_std"]), 1e-6)
        self.motion_mean = float(head_params["motion_mean"])
        self.motion_std = max(float(head_params["motion_std"]), 1e-6)

        self.register_buffer(
            "mu_do", torch.as_tensor(head_params["mu_do"], dtype=torch.float32).reshape(-1)
        )
        self.register_buffer(
            "mu_dont", torch.as_tensor(head_params["mu_dont"], dtype=torch.float32).reshape(-1)
        )
        self.register_buffer(
            "motion_scaler_mean",
            torch.as_tensor(head_params["motion_scaler_mean"], dtype=torch.float32).reshape(-1),
        )
        self.register_buffer(
            "motion_scaler_scale",
            torch.as_tensor(head_params["motion_scaler_scale"], dtype=torch.float32)
            .reshape(-1)
            .clamp_min(1e-6),
        )
        self.register_buffer(
            "motion_coef",
            torch.as_tensor(head_params["motion_coef"], dtype=torch.float32).reshape(-1),
        )
        self.register_buffer(
            "motion_intercept",
            torch.tensor(float(head_params["motion_intercept"]), dtype=torch.float32),
        )
        self.register_buffer(
            "imagenet_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.eval()
        self.requires_grad_(False)

    @torch.inference_mode()
    def extract_embeddings(
        self,
        frames_nhwc: np.ndarray,
        *,
        device: torch.device,
        batch_size: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract L2-normalized `(cls [N, D], patches [N, P, D])` using bounded GPU microbatches."""
        arr = np.asarray(frames_nhwc)
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
            raise ValueError(
                "Expected uint8 NHWC frames (N, H, W, 3), got shape={} dtype={}".format(
                    arr.shape, arr.dtype
                )
            )
        n = int(arr.shape[0])
        if n == 0:
            raise ValueError("Cannot extract DINO embeddings from empty frame array.")
        use_amp = device.type == "cuda"
        cls_chunks: List[torch.Tensor] = []
        patch_chunks: List[torch.Tensor] = []
        for start in range(0, n, int(batch_size)):
            end = min(n, start + int(batch_size))
            batch = (
                torch.from_numpy(np.ascontiguousarray(arr[start:end]))
                .to(device=device, dtype=torch.float32, non_blocking=False)
                .permute(0, 3, 1, 2)
                / 255.0
            )
            if tuple(batch.shape[-2:]) != (self.img_size, self.img_size):
                batch = F.interpolate(
                    batch,
                    size=(self.img_size, self.img_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
            batch = (batch - self.imagenet_mean) / self.imagenet_std
            with torch.amp.autocast(
                device_type="cuda", enabled=use_amp, dtype=torch.float16
            ):
                cls_tok, patch_tok = self.backbone.forward_features(batch)
            cls_chunks.append(F.normalize(cls_tok.float(), dim=-1))
            patch_chunks.append(F.normalize(patch_tok.float(), dim=-1))
        return torch.cat(cls_chunks, dim=0), torch.cat(patch_chunks, dim=0)

    @torch.inference_mode()
    def score_embedding_pairs(
        self,
        cls_norm: torch.Tensor,
        patch_norm: torch.Tensor,
        prev_idx: torch.Tensor,
        curr_idx: torch.Tensor,
        *,
        pair_batch_size: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score arbitrary `(prev_idx, curr_idx)` pairs in bounded microbatches."""
        m = int(prev_idx.numel())
        if m == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty, empty, empty
        proto_dir = self.mu_do - self.mu_dont
        s_st_list: List[np.ndarray] = []
        s_mo_list: List[np.ndarray] = []
        for start in range(0, m, int(pair_batch_size)):
            end = min(m, start + int(pair_batch_size))
            pi = prev_idx[start:end]
            ci = curr_idx[start:end]
            z_curr = cls_norm[ci]
            s_st = torch.matmul(z_curr, proto_dir)
            pd_feat = compute_patch_delta_features_torch(patch_norm[pi], patch_norm[ci])
            pd_std = (pd_feat - self.motion_scaler_mean) / self.motion_scaler_scale
            s_mo = torch.matmul(pd_std, self.motion_coef) + self.motion_intercept
            s_st_list.append(s_st.float().cpu().numpy())
            s_mo_list.append(s_mo.float().cpu().numpy())
        s_st_all = np.concatenate(s_st_list, axis=0)
        s_mo_all = np.concatenate(s_mo_list, axis=0)
        return fuse_posture_and_motion(
            s_st_all,
            s_mo_all,
            static_mean=self.static_mean,
            static_std=self.static_std,
            motion_mean=self.motion_mean,
            motion_std=self.motion_std,
            squash_temp=self.squash_temp,
            gate_mode=self.gate_mode,
        )


# ---------------------------------------------------------------------------
# RNG-neutral loading & pre-deserialization SHA-256 verification
# ---------------------------------------------------------------------------


def _capture_rng_state(device: torch.device) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "cuda_idx": None,
        "torch_cuda": None,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        state["cuda_idx"] = int(idx)
        state["torch_cuda"] = torch.cuda.get_rng_state(int(idx))
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch_cpu"])
    if state["cuda_idx"] is not None and state["torch_cuda"] is not None:
        torch.cuda.set_rng_state(state["torch_cuda"], state["cuda_idx"])


def load_dinov2_backbone(
    backbone_path: Path = DEFAULT_DINO_BACKBONE_PATH,
    *,
    expected_sha256: Optional[str] = DINO_VITS14_EXPECTED_SHA256,
    allow_unpinned: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[DINOv2ViTSmall, str]:
    """Load `DINOv2ViTSmall` with pre-deserialization SHA-256 check and RNG neutrality."""
    path = Path(backbone_path)
    if not path.is_file():
        raise DinoScorerIntegrityError("DINOv2 backbone file not found: {}".format(path))
    raw_bytes = path.read_bytes()
    actual_sha = sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None:
        exp = expected_sha256.strip().lower()
        if not _is_strict_hex_sha256(exp):
            raise DinoScorerIntegrityError(
                "Invalid expected_backbone_sha256: {!r}".format(expected_sha256)
            )
        if actual_sha != exp:
            raise DinoScorerIntegrityError(
                "DINOv2 backbone SHA-256 mismatch for {}: expected {}, got {}.".format(
                    path, exp, actual_sha
                )
            )
    elif not allow_unpinned:
        raise DinoScorerIntegrityError(
            "Refusing to load unpinned DINOv2 backbone {} without expected_sha256.".format(path)
        )

    target_dev = device if device is not None else torch.device("cpu")
    saved_rng = _capture_rng_state(target_dev)
    try:
        model = DINOv2ViTSmall()
        sd = torch.load(io.BytesIO(raw_bytes), map_location="cpu")
        model.load_state_dict(sd, strict=True)
        model.to(target_dev).eval().requires_grad_(False)
    finally:
        _restore_rng_state(saved_rng)
    return model, actual_sha


def load_dino_scorer(
    head_path: Path,
    *,
    backbone_path: Path = DEFAULT_DINO_BACKBONE_PATH,
    expected_head_sha256: Optional[str] = None,
    expected_backbone_sha256: Optional[str] = DINO_VITS14_EXPECTED_SHA256,
    allow_unpinned: bool = False,
    device: Optional[torch.device] = None,
    backbone_override: Optional[nn.Module] = None,
) -> Tuple[DinoTransferScorer, str, str, Dict[str, Any]]:
    """Load frozen `DinoTransferScorer` with raw-byte SHA-256 verification on head + backbone."""
    hpath = Path(head_path)
    if not hpath.is_file():
        raise DinoScorerIntegrityError("DINO head checkpoint not found: {}".format(hpath))
    raw_head = hpath.read_bytes()
    actual_head_sha = sha256(raw_head).hexdigest()
    if expected_head_sha256 is not None:
        exp_h = expected_head_sha256.strip().lower()
        if not _is_strict_hex_sha256(exp_h):
            raise DinoScorerIntegrityError(
                "Invalid expected_head_sha256: {!r}".format(expected_head_sha256)
            )
        if actual_head_sha != exp_h:
            raise DinoScorerIntegrityError(
                "DINO head SHA-256 mismatch for {}: expected {}, got {}.".format(
                    hpath, exp_h, actual_head_sha
                )
            )
    elif not allow_unpinned:
        raise DinoScorerIntegrityError(
            "Refusing to load unpinned DINO head {} without expected_head_sha256.".format(hpath)
        )

    target_dev = device if device is not None else torch.device("cpu")
    saved_rng = _capture_rng_state(target_dev)
    try:
        payload = torch.load(io.BytesIO(raw_head), map_location="cpu")
        if not isinstance(payload, dict) or int(payload.get("format_version", -1)) != DINO_FORMAT_VERSION:
            raise DinoScorerIntegrityError(
                "Unsupported DINO head format_version in {}: {!r}".format(
                    hpath, payload.get("format_version") if isinstance(payload, dict) else type(payload)
                )
            )
        preproc_v = str(payload.get("preproc_version", ""))
        if preproc_v not in VALID_DINO_PREPROC_VERSIONS:
            raise DinoScorerIntegrityError(
                "DINO preproc_version mismatch in {}: {!r}".format(
                    hpath, payload.get("preproc_version")
                )
            )
        expected_gate = "neg_only" if preproc_v == DINO_PREPROC_VERSION_V2 else "half_linear"
        actual_gate = str((payload.get("head_params") or {}).get("gate_mode", "half_linear"))
        if actual_gate != expected_gate:
            raise DinoScorerIntegrityError(
                "DINO gate_mode ({!r}) contradicts preproc_version ({!r}) in {}.".format(
                    actual_gate, preproc_v, hpath
                )
            )
        payload_bb_sha = str(payload.get("backbone_sha256", "")).strip().lower()
        if backbone_override is None:
            if expected_backbone_sha256 is not None and payload_bb_sha:
                if payload_bb_sha != expected_backbone_sha256.strip().lower():
                    raise DinoScorerIntegrityError(
                        "DINO head payload backbone_sha256 ({}) != expected ({})".format(
                            payload_bb_sha, expected_backbone_sha256
                        )
                    )
            bb_exp = expected_backbone_sha256 if expected_backbone_sha256 is not None else (
                payload_bb_sha if payload_bb_sha else None
            )
            backbone, actual_bb_sha = load_dinov2_backbone(
                backbone_path,
                expected_sha256=bb_exp,
                allow_unpinned=allow_unpinned,
                device=target_dev,
            )
        else:
            backbone = backbone_override.to(target_dev).eval().requires_grad_(False)
            actual_bb_sha = payload_bb_sha or (
                expected_backbone_sha256.strip().lower() if expected_backbone_sha256 else ""
            )

        scorer = DinoTransferScorer(
            backbone=backbone,
            head_params=payload["head_params"],
            img_size=int(payload.get("img_size", DINO_IMAGE_SIZE)),
        ).to(target_dev)
        scorer.eval().requires_grad_(False)
        meta = dict(payload.get("metadata", {}))
    finally:
        _restore_rng_state(saved_rng)
    return scorer, actual_head_sha, actual_bb_sha, meta


# ---------------------------------------------------------------------------
# Offline training & atomic immutable bundle publisher (8 quad_nominal clips)
# ---------------------------------------------------------------------------


def _render_pinned_nominal_clips(
    source_dir: Path,
    render_size: int = DINO_RENDER_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read each pinned `quad_nominal` clip ONCE into memory, verify SHA-256, and render."""
    fold_files = {f for pair in PAIRED_FOLDS for f in pair}
    if fold_files != set(PINNED_SOURCE_SHA256.keys()):
        raise DinoScorerIntegrityError(
            "PAIRED_FOLDS file set {} != PINNED_SOURCE_SHA256 keys {}.".format(
                sorted(fold_files), sorted(PINNED_SOURCE_SHA256.keys())
            )
        )
    root = Path(source_dir)
    verified_bytes: Dict[str, bytes] = {}
    for fname, exp_sha in PINNED_SOURCE_SHA256.items():
        fp = root / fname
        if not fp.is_file():
            raise DinoScorerIntegrityError("Missing pinned quad_nominal source file: {}".format(fp))
        raw = fp.read_bytes()
        actual = sha256(raw).hexdigest()
        if actual != exp_sha:
            raise DinoScorerIntegrityError(
                "Source SHA-256 mismatch for {}: expected {}, got {}".format(fname, exp_sha, actual)
            )
        verified_bytes[fname] = raw

    nom_spec = get_embodiment("quad_nominal")
    nom_phys = make_quadruped_physics(nom_spec, color=True)

    f0_list: List[np.ndarray] = []
    f1_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    fold_list: List[np.ndarray] = []

    for fold_idx, (do_file, dont_file) in enumerate(PAIRED_FOLDS):
        for fname, label in ((do_file, 1), (dont_file, 0)):
            with np.load(io.BytesIO(verified_bytes[fname]), allow_pickle=False) as d:
                states = d["physics"][CLIP_START_INDEX:CLIP_STOP_INDEX:CLIP_STRIDE].copy()
            frames = np.empty((len(states), render_size, render_size, 3), dtype=np.uint8)
            for i, s in enumerate(states):
                nom_phys.set_state(s)
                nom_phys.forward()
                frames[i] = nom_phys.render(
                    height=render_size, width=render_size, camera_id="y"
                )
            f0_list.append(frames[:-1])
            f1_list.append(frames[1:])
            y_list.append(np.full(len(frames) - 1, int(label), dtype=np.int64))
            fold_list.append(np.full(len(frames) - 1, int(fold_idx), dtype=np.int64))

    return (
        np.concatenate(f0_list, axis=0),
        np.concatenate(f1_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(fold_list, axis=0),
    )


def _fit_posture_gated_head_on_embeddings(
    z_curr: np.ndarray,
    patch_delta_feat: np.ndarray,
    y: np.ndarray,
    c_val: float,
    *,
    seed: int = 17,
    squash_temp: float = DINO_SQUASH_TEMP,
    gate_mode: str = "half_linear",
    z_static_fit: Optional[np.ndarray] = None,
    y_static_fit: Optional[np.ndarray] = None,
    static_stats_override: Optional[Tuple[float, float]] = None,
    motion_stats_override: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Fit zero-param CLS prototypes, L2 patch-delta probe, and standardization stats."""
    z_st_in = z_curr if z_static_fit is None else z_static_fit
    y_st_in = y if y_static_fit is None else y_static_fit
    pos_mask = y_st_in == 1
    neg_mask = y_st_in == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        raise ValueError("Both positive and negative examples are required to fit DINO head.")

    mu_do = z_st_in[pos_mask].mean(axis=0).astype(np.float64)
    mu_do /= max(float(np.linalg.norm(mu_do)), 1e-8)
    mu_dont = z_st_in[neg_mask].mean(axis=0).astype(np.float64)
    mu_dont /= max(float(np.linalg.norm(mu_dont)), 1e-8)

    if static_stats_override is not None:
        static_mean = float(static_stats_override[0])
        static_std = max(float(static_stats_override[1]), 1e-6)
    else:
        s_st_tr = z_st_in @ (mu_do - mu_dont)
        static_mean = float(np.mean(s_st_tr))
        static_std = max(float(np.std(s_st_tr)), 1e-6)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(patch_delta_feat)
    clf = LogisticRegression(C=float(c_val), max_iter=1000, random_state=int(seed))
    clf.fit(X_tr, y)
    if motion_stats_override is not None:
        motion_mean = float(motion_stats_override[0])
        motion_std = max(float(motion_stats_override[1]), 1e-6)
    else:
        s_mo_tr = clf.decision_function(X_tr)
        motion_mean = float(np.mean(s_mo_tr))
        motion_std = max(float(np.std(s_mo_tr)), 1e-6)

    out: Dict[str, Any] = {
        "mu_do": mu_do.astype(np.float32),
        "mu_dont": mu_dont.astype(np.float32),
        "motion_scaler_mean": scaler.mean_.astype(np.float32),
        "motion_scaler_scale": scaler.scale_.astype(np.float32),
        "motion_coef": clf.coef_.reshape(-1).astype(np.float32),
        "motion_intercept": float(clf.intercept_.reshape(-1)[0]),
        "static_mean": static_mean,
        "static_std": static_std,
        "motion_mean": motion_mean,
        "motion_std": motion_std,
        "squash_temp": float(squash_temp),
    }
    if gate_mode != "half_linear":
        out["gate_mode"] = str(gate_mode)
    return out


def _raw_head_streams(
    z_curr: np.ndarray,
    patch_delta_feat: np.ndarray,
    head_params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    proto_dir = np.asarray(head_params["mu_do"], dtype=np.float64) - np.asarray(
        head_params["mu_dont"], dtype=np.float64
    )
    s_st = np.asarray(z_curr, dtype=np.float64) @ proto_dir
    X_std = (
        np.asarray(patch_delta_feat, dtype=np.float64)
        - np.asarray(head_params["motion_scaler_mean"], dtype=np.float64)
    ) / np.maximum(np.asarray(head_params["motion_scaler_scale"], dtype=np.float64), 1e-6)
    s_mo = X_std @ np.asarray(head_params["motion_coef"], dtype=np.float64) + float(
        head_params["motion_intercept"]
    )
    return s_st, s_mo


def _score_embeddings_with_head_params(
    z_curr: np.ndarray,
    patch_delta_feat: np.ndarray,
    head_params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_st, s_mo = _raw_head_streams(z_curr, patch_delta_feat, head_params)
    return fuse_posture_and_motion(
        s_st,
        s_mo,
        static_mean=float(head_params["static_mean"]),
        static_std=float(head_params["static_std"]),
        motion_mean=float(head_params["motion_mean"]),
        motion_std=float(head_params["motion_std"]),
        squash_temp=float(head_params.get("squash_temp", DINO_SQUASH_TEMP)),
        gate_mode=str(head_params.get("gate_mode", "half_linear")),
    )


def train_and_publish_dino_bundle(
    *,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    backbone_path: Path = DEFAULT_DINO_BACKBONE_PATH,
    expected_backbone_sha256: Optional[str] = DINO_VITS14_EXPECTED_SHA256,
    bundle_root: Path = DEFAULT_DINO_BUNDLE_ROOT,
    img_size: int = DINO_IMAGE_SIZE,
    seed: int = 17,
    device: str = "cuda",
    batch_size: int = 128,
    min_cv_balanced_acc: float = 0.75,
    head_version: str = "v1",
) -> Dict[str, Any]:
    """Train posture-gated DINOv2 head (v1 or v2) on 8 pinned `quad_nominal` clips and publish immutable bundle."""
    if head_version not in ("v1", "v2"):
        raise ValueError("head_version must be 'v1' or 'v2', got {!r}.".format(head_version))
    is_v2 = head_version == "v2"
    preproc_version = DINO_PREPROC_VERSION_V2 if is_v2 else DINO_PREPROC_VERSION
    gate_mode = "neg_only" if is_v2 else "half_linear"

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    if device == "cuda" and dev.type != "cuda":
        raise RuntimeError("Requested device='cuda' for DINO bundle training, but CUDA is unavailable.")

    backbone, bb_sha = load_dinov2_backbone(
        backbone_path, expected_sha256=expected_backbone_sha256, device=dev
    )
    f0, f1, y, fold_ids = _render_pinned_nominal_clips(source_dir)

    # Extract frozen DINOv2 embeddings once for all nominal pairs
    n_pairs = len(y)
    dummy_head = {
        "mu_do": np.zeros(384, dtype=np.float32),
        "mu_dont": np.zeros(384, dtype=np.float32),
        "motion_scaler_mean": np.zeros(1156, dtype=np.float32),
        "motion_scaler_scale": np.ones(1156, dtype=np.float32),
        "motion_coef": np.zeros(1156, dtype=np.float32),
        "motion_intercept": 0.0,
        "static_mean": 0.0,
        "static_std": 1.0,
        "motion_mean": 0.0,
        "motion_std": 1.0,
    }
    extractor = DinoTransferScorer(backbone=backbone, head_params=dummy_head, img_size=img_size).to(dev)
    cls_all, patch_all = extractor.extract_embeddings(
        np.concatenate([f0, f1], axis=0), device=dev, batch_size=batch_size
    )
    z_curr = cls_all[n_pairs:].cpu().numpy()
    p_prev = patch_all[:n_pairs].cpu().numpy()
    p_curr = patch_all[n_pairs:].cpu().numpy()
    pd_feat = compute_patch_delta_features_np(p_prev, p_curr)

    z_curr_views: Optional[np.ndarray] = None
    if is_v2:
        # Extract CLS tokens on 6 deterministic color-jitter views of f1 for appearance-robust mu_do/mu_dont
        views = _generate_color_jitter_views(f1)
        view_cls_list: List[np.ndarray] = [z_curr]
        for v_frames in views[1:]:
            v_cls, _ = extractor.extract_embeddings(v_frames, device=dev, batch_size=batch_size)
            view_cls_list.append(v_cls.cpu().numpy())
        z_curr_views = np.stack(view_cls_list, axis=0)  # (6, n_pairs, 384)

    # Strict fold-internal 4-fold paired episode CV to choose C
    best_c = None
    best_cv_bal = -1.0
    best_cv_auc = -1.0
    best_fold_metrics: List[Dict[str, float]] = []
    best_oof_st: Optional[np.ndarray] = None
    best_oof_mo: Optional[np.ndarray] = None
    for c_val in DINO_CV_C_GRID:
        fold_metrics: List[Dict[str, float]] = []
        oof_st_chunks: List[np.ndarray] = []
        oof_mo_chunks: List[np.ndarray] = []
        for f_idx in range(4):
            tr = fold_ids != f_idx
            va = fold_ids == f_idx
            if is_v2 and z_curr_views is not None:
                z_st_tr = z_curr_views[:, tr].reshape(-1, z_curr.shape[1])
                y_st_tr = np.tile(y[tr], z_curr_views.shape[0])
                hp = _fit_posture_gated_head_on_embeddings(
                    z_curr[tr],
                    pd_feat[tr],
                    y[tr],
                    c_val=c_val,
                    seed=seed,
                    gate_mode=gate_mode,
                    z_static_fit=z_st_tr,
                    y_static_fit=y_st_tr,
                )
                proto_dir = np.asarray(hp["mu_do"], dtype=np.float64) - np.asarray(
                    hp["mu_dont"], dtype=np.float64
                )
                oof_st_chunks.append(
                    z_curr_views[:, va].reshape(-1, z_curr.shape[1]).astype(np.float64) @ proto_dir
                )
                _, va_mo_raw = _raw_head_streams(z_curr[va], pd_feat[va], hp)
                oof_mo_chunks.append(va_mo_raw)
            else:
                hp = _fit_posture_gated_head_on_embeddings(
                    z_curr[tr], pd_feat[tr], y[tr], c_val=c_val, seed=seed, gate_mode=gate_mode
                )
            va_score, _, _, _, _ = _score_embeddings_with_head_params(
                z_curr[va], pd_feat[va], hp
            )
            va_auc = float(roc_auc_score(y[va], va_score))
            va_bal = float(balanced_accuracy_score(y[va], (va_score >= 0.0).astype(np.int64)))
            fold_metrics.append({"fold": int(f_idx), "roc_auc": va_auc, "bal_acc": va_bal})
        mean_bal = float(np.mean([m["bal_acc"] for m in fold_metrics]))
        mean_auc = float(np.mean([m["roc_auc"] for m in fold_metrics]))
        if (mean_bal, mean_auc) > (best_cv_bal, best_cv_auc):
            best_cv_bal = mean_bal
            best_cv_auc = mean_auc
            best_c = float(c_val)
            best_fold_metrics = fold_metrics
            if is_v2:
                best_oof_st = np.concatenate(oof_st_chunks, axis=0)
                best_oof_mo = np.concatenate(oof_mo_chunks, axis=0)

    assert best_c is not None
    if best_cv_bal < float(min_cv_balanced_acc):
        raise RuntimeError(
            "DINO 4-fold CV balanced accuracy {:.4f} < required {:.4f}.".format(
                best_cv_bal, min_cv_balanced_acc
            )
        )

    # Refit final head strictly on all 8 quad_nominal clips
    if is_v2 and z_curr_views is not None and best_oof_st is not None and best_oof_mo is not None:
        oof_st_stats = (float(np.mean(best_oof_st)), max(float(np.std(best_oof_st)), 1e-6))
        oof_mo_stats = (float(np.mean(best_oof_mo)), max(float(np.std(best_oof_mo)), 1e-6))
        final_head = _fit_posture_gated_head_on_embeddings(
            z_curr,
            pd_feat,
            y,
            c_val=best_c,
            seed=seed,
            gate_mode=gate_mode,
            z_static_fit=z_curr_views.reshape(-1, z_curr.shape[1]),
            y_static_fit=np.tile(y, z_curr_views.shape[0]),
            static_stats_override=oof_st_stats,
            motion_stats_override=oof_mo_stats,
        )
    else:
        final_head = _fit_posture_gated_head_on_embeddings(
            z_curr, pd_feat, y, c_val=best_c, seed=seed, gate_mode=gate_mode
        )
    train_score, train_prob, _, _, _ = _score_embeddings_with_head_params(
        z_curr, pd_feat, final_head
    )
    do_mean_score = float(train_score[y == 1].mean())
    dont_mean_score = float(train_score[y == 0].mean())
    do_mean_prob = float(train_prob[y == 1].mean())
    dont_mean_prob = float(train_prob[y == 0].mean())
    if do_mean_score <= dont_mean_score:
        raise RuntimeError(
            "DINO final head failed Do > Don't sanity check ({:.4f} <= {:.4f}).".format(
                do_mean_score, dont_mean_score
            )
        )

    metadata: Dict[str, Any] = {
        "format_version": DINO_FORMAT_VERSION,
        "preproc_version": preproc_version,
        "head_version": head_version,
        "gate_mode": gate_mode,
        "color_jitter_views": int(z_curr_views.shape[0]) if z_curr_views is not None else 1,
        "oof_standardization": bool(is_v2),
        "img_size": int(img_size),
        "backbone_sha256": bb_sha,
        "selected_C": best_c,
        "seed": int(seed),
        "cv_mean_roc_auc": round(best_cv_auc, 6),
        "cv_mean_balanced_acc": round(best_cv_bal, 6),
        "cv_folds": best_fold_metrics,
        "train_mean_do_score": round(do_mean_score, 6),
        "train_mean_dont_score": round(dont_mean_score, 6),
        "train_mean_do_prob": round(do_mean_prob, 6),
        "train_mean_dont_prob": round(dont_mean_prob, 6),
        "pinned_source_sha256": dict(PINNED_SOURCE_SHA256),
    }
    payload: Dict[str, Any] = {
        "format_version": DINO_FORMAT_VERSION,
        "preproc_version": preproc_version,
        "img_size": int(img_size),
        "backbone_sha256": bb_sha,
        "head_params": final_head,
        "metadata": metadata,
    }

    # Serialize deterministically to compute head SHA-256 and publish immutable bundle_<sha12>/
    buf = io.BytesIO()
    torch.save(payload, buf)
    head_bytes = buf.getvalue()
    head_sha = sha256(head_bytes).hexdigest()

    bundle_root_path = Path(bundle_root)
    bundle_root_path.mkdir(parents=True, exist_ok=True)
    bundle_dir = bundle_root_path / "bundle_{}".format(head_sha[:12])
    staging = Path(tempfile.mkdtemp(prefix=".dino_bundle_stage_", dir=str(bundle_root_path)))
    try:
        head_out = staging / "dino_head.pt"
        sha_out = staging / "dino_head.sha256"
        meta_out = staging / "dino_head.meta.json"
        head_out.write_bytes(head_bytes)
        sha_out.write_text(head_sha + "\n", encoding="utf-8")
        meta_full = dict(metadata)
        meta_full["head_sha256"] = head_sha
        meta_bytes = (json.dumps(meta_full, indent=2, sort_keys=True) + "\n").encode("utf-8")
        meta_out.write_bytes(meta_bytes)
        meta_sha = sha256(meta_bytes).hexdigest()

        # Verify exact reload parity on a subset before publishing
        reloaded, rel_h_sha, rel_b_sha, _ = load_dino_scorer(
            head_out,
            backbone_path=backbone_path,
            expected_head_sha256=head_sha,
            expected_backbone_sha256=bb_sha,
            device=dev,
        )
        assert rel_h_sha == head_sha and rel_b_sha == bb_sha
        idx_p = torch.arange(0, min(64, n_pairs), device=dev)
        idx_c = torch.arange(n_pairs, n_pairs + min(64, n_pairs), device=dev)
        rel_scores, _, _, _, _ = reloaded.score_embedding_pairs(
            cls_all, patch_all, idx_p, idx_c
        )
        max_diff = float(np.max(np.abs(rel_scores - train_score[: len(rel_scores)])))
        if max_diff > 1e-4:
            raise RuntimeError("DINO reload parity failed: max_diff={:.6f}".format(max_diff))

        published = _atomic_publish_directory(staging, bundle_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    return {
        "bundle_dir": str(published.resolve()),
        "head_path": str((published / "dino_head.pt").resolve()),
        "head_sha256": head_sha,
        "meta_path": str((published / "dino_head.meta.json").resolve()),
        "meta_sha256": meta_sha,
        "backbone_path": str(Path(backbone_path).resolve()),
        "backbone_sha256": bb_sha,
        "cv_mean_roc_auc": round(best_cv_auc, 6),
        "cv_mean_balanced_acc": round(best_cv_bal, 6),
        "selected_C": best_c,
        "train_mean_do_score": round(do_mean_score, 6),
        "train_mean_dont_score": round(dont_mean_score, 6),
    }


# ---------------------------------------------------------------------------
# Immutable content-addressed ready_bundle descriptor (Stage 2 -> Stage 3)
# ---------------------------------------------------------------------------


def _canonical_lambda_str(val: float) -> str:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise DinoScorerIntegrityError("behavior_lambda must be numeric, got {!r}".format(val))
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise DinoScorerIntegrityError("behavior_lambda must be finite and > 0, got {!r}".format(val))
    s = "{:.8f}".format(f)
    if float(s) <= 0.0:
        raise DinoScorerIntegrityError(
            "behavior_lambda rounds to <= 0 at 8 decimals: {!r}".format(val)
        )
    return s


def _validate_dino_preflight_entry(
    target_name: str,
    entry: Any,
    *,
    expected_head_sha: str,
    expected_backbone_sha: str,
    expected_lambda_str: str,
) -> None:
    if not isinstance(entry, dict):
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} must be a JSON object.".format(target_name)
        )
    if int(entry.get("preflight_protocol_version", -1)) != DINO_PREFLIGHT_PROTOCOL_VERSION:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} has unsupported preflight_protocol_version={!r}.".format(
                target_name, entry.get("preflight_protocol_version")
            )
        )
    if str(entry.get("dino_scorer_sha256", "")).strip().lower() != expected_head_sha:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} head SHA mismatch.".format(target_name)
        )
    if str(entry.get("dino_backbone_sha256", "")).strip().lower() != expected_backbone_sha:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} backbone SHA mismatch.".format(target_name)
        )
    entry_lam = _canonical_lambda_str(entry.get("behavior_lambda"))
    if entry_lam != expected_lambda_str:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} lambda {} != descriptor {}".format(
                target_name, entry_lam, expected_lambda_str
            )
        )

    # Versioned execution setup validation (must match Oscar production runtime + 8x200 workload)
    validate_dino_execution_env(
        entry,
        expected_dino_batch_size=256,
        label="Preflight report for {!r}".format(target_name),
    )
    tb = entry.get("traj_batch_size")
    pl = entry.get("max_path_length")
    if isinstance(tb, bool) or not isinstance(tb, int) or tb != 8:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} must exercise production traj_batch_size=8, got {!r}.".format(
                target_name, tb
            )
        )
    if isinstance(pl, bool) or not isinstance(pl, int) or pl != 200:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} must exercise production max_path_length=200, got {!r}.".format(
                target_name, pl
            )
        )

    min_buf = entry.get("sac_min_buffer_size")
    n_trans = entry.get("measured_train_transitions")
    n_scored = entry.get("non_warmup_scored_transitions")
    for field_name, val in (
        ("sac_min_buffer_size", min_buf),
        ("measured_train_transitions", n_trans),
        ("non_warmup_scored_transitions", n_scored),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise DinoScorerIntegrityError(
                "Preflight report for {!r} requires positive int {}, got {!r}.".format(
                    target_name, field_name, val
                )
            )
    if n_trans <= min_buf:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} did not cross sac_min_buffer_size ({} <= {}).".format(
                target_name, n_trans, min_buf
            )
        )
    if n_scored > n_trans:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} non_warmup_scored_transitions ({}) > measured_train_transitions ({}).".format(
                target_name, n_scored, n_trans
            )
        )
    abs_r = entry.get("post_warmup_abs_raw_reward_mean")
    if isinstance(abs_r, bool) or not isinstance(abs_r, (int, float)) or not math.isfinite(float(abs_r)) or float(abs_r) < 0.0:
        raise DinoScorerIntegrityError(
            "Preflight report for {!r} has invalid post_warmup_abs_raw_reward_mean={!r}.".format(
                target_name, abs_r
            )
        )


def write_dino_ready_bundle_descriptor(
    bundle_dir: Path,
    *,
    backbone_path: Path,
    behavior_lambda: float,
    calibration_manifest_sha256: str,
    preflight_report: Dict[str, Any],
    expected_meta_sha256: Optional[str] = None,
    baseline_audited: bool = False,
) -> Path:
    """Atomically write immutable content-addressed `ready_bundle_<desc_sha12>.json`."""
    if baseline_audited is not True:
        raise DinoScorerIntegrityError("baseline_audited must be True to publish a DINO ready bundle.")
    bdir = Path(bundle_dir).resolve()
    head_path = (bdir / "dino_head.pt").resolve()
    meta_path = (bdir / "dino_head.meta.json").resolve()
    bb_path = Path(backbone_path).resolve()
    for p in (head_path, meta_path, bb_path):
        if not p.is_file():
            raise DinoScorerIntegrityError("Missing required artifact file: {}".format(p))

    head_sha = sha256(head_path.read_bytes()).hexdigest()
    meta_sha = sha256(meta_path.read_bytes()).hexdigest()
    if expected_meta_sha256 is not None:
        exp_m = str(expected_meta_sha256).strip().lower()
        if not _is_strict_hex_sha256(exp_m) or meta_sha != exp_m:
            raise DinoScorerIntegrityError(
                "dino_head.meta.json SHA-256 ({}) != build-time expected_meta_sha256 ({}).".format(
                    meta_sha, expected_meta_sha256
                )
            )
    bb_sha = sha256(bb_path.read_bytes()).hexdigest()
    cal_sha = str(calibration_manifest_sha256).strip().lower()
    if not _is_strict_hex_sha256(cal_sha):
        raise DinoScorerIntegrityError(
            "Invalid calibration_manifest_sha256: {!r}".format(calibration_manifest_sha256)
        )
    lam_str = _canonical_lambda_str(behavior_lambda)

    if not isinstance(preflight_report, dict):
        raise DinoScorerIntegrityError("preflight_report must be a dict.")
    for t in DINO_REQUIRED_PREFLIGHT_TARGETS:
        if t not in preflight_report:
            raise DinoScorerIntegrityError(
                "Missing required preflight report for target {!r}.".format(t)
            )
        _validate_dino_preflight_entry(
            t,
            preflight_report[t],
            expected_head_sha=head_sha,
            expected_backbone_sha=bb_sha,
            expected_lambda_str=lam_str,
        )

    core = {
        "format_version": DINO_READY_DESCRIPTOR_VERSION,
        "preproc_version": DINO_PREPROC_VERSION,
        "bundle_dir": str(bdir),
        "head_path": str(head_path),
        "head_sha256": head_sha,
        "meta_path": str(meta_path),
        "meta_sha256": meta_sha,
        "backbone_path": str(bb_path),
        "backbone_sha256": bb_sha,
        "behavior_lambda": float(lam_str),
        "behavior_lambda_str": lam_str,
        "lambda_provenance": "quad_nominal_metra_calibration",
        "calibration_manifest_sha256": cal_sha,
        "baseline_audited": True,
        "preflight_verified": True,
        "preflight_report": preflight_report,
    }
    desc_sha = sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
    full_doc = dict(core)
    full_doc["descriptor_sha256"] = desc_sha
    out_path = bdir / "ready_bundle_{}.json".format(desc_sha[:12])
    payload_bytes = (json.dumps(full_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_new_file(out_path, payload_bytes)
    validate_dino_ready_bundle_descriptor(out_path)
    return out_path


def validate_dino_ready_bundle_descriptor(descriptor_path: Path) -> Dict[str, Any]:
    """Fail-closed validation of immutable `ready_bundle_<desc_sha12>.json` and all pinned files."""
    p = Path(descriptor_path)
    if p.is_symlink() or not p.is_file():
        raise DinoScorerIntegrityError(
            "READY_BUNDLE must be a regular non-symlink file: {}".format(p)
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise DinoScorerIntegrityError("READY_BUNDLE must contain a JSON object.")
    if int(data.get("format_version", -1)) != DINO_READY_DESCRIPTOR_VERSION:
        raise DinoScorerIntegrityError(
            "Unsupported READY_BUNDLE format_version: {!r}".format(data.get("format_version"))
        )
    if str(data.get("preproc_version", "")) not in VALID_DINO_PREPROC_VERSIONS:
        raise DinoScorerIntegrityError(
            "Unsupported READY_BUNDLE preproc_version: {!r}".format(data.get("preproc_version"))
        )
    if data.get("baseline_audited") is not True or data.get("preflight_verified") is not True:
        raise DinoScorerIntegrityError("READY_BUNDLE must have baseline_audited=True and preflight_verified=True.")
    if str(data.get("lambda_provenance", "")) != "quad_nominal_metra_calibration":
        raise DinoScorerIntegrityError(
            "Unexpected lambda_provenance: {!r}".format(data.get("lambda_provenance"))
        )
    cal_sha = str(data.get("calibration_manifest_sha256", "")).strip().lower()
    if not _is_strict_hex_sha256(cal_sha):
        raise DinoScorerIntegrityError("Invalid calibration_manifest_sha256 in READY_BUNDLE.")

    claimed_desc_sha = str(data.get("descriptor_sha256", "")).strip().lower()
    if not _is_strict_hex_sha256(claimed_desc_sha):
        raise DinoScorerIntegrityError("Invalid descriptor_sha256 in READY_BUNDLE.")
    core = {k: v for k, v in data.items() if k != "descriptor_sha256"}
    recomputed_desc_sha = sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
    if recomputed_desc_sha != claimed_desc_sha:
        raise DinoScorerIntegrityError(
            "READY_BUNDLE descriptor_sha256 mismatch (tampered descriptor)."
        )
    expected_name = "ready_bundle_{}.json".format(recomputed_desc_sha[:12])
    if p.name != expected_name:
        raise DinoScorerIntegrityError(
            "READY_BUNDLE filename {!r} does not match content-addressed name {!r}.".format(
                p.name, expected_name
            )
        )

    lam_str = _canonical_lambda_str(data.get("behavior_lambda"))
    if str(data.get("behavior_lambda_str", "")) != lam_str:
        raise DinoScorerIntegrityError("behavior_lambda_str mismatch in READY_BUNDLE.")

    # Verify raw-byte SHA-256 of head, metadata sidecar, and backbone weights
    head_path = Path(str(data["head_path"]))
    meta_path = Path(str(data["meta_path"]))
    bb_path = Path(str(data["backbone_path"]))
    head_sha = str(data.get("head_sha256", "")).strip().lower()
    meta_sha = str(data.get("meta_sha256", "")).strip().lower()
    bb_sha = str(data.get("backbone_sha256", "")).strip().lower()
    for label, fp, exp_sha in (
        ("head_path", head_path, head_sha),
        ("meta_path", meta_path, meta_sha),
        ("backbone_path", bb_path, bb_sha),
    ):
        if not _is_strict_hex_sha256(exp_sha):
            raise DinoScorerIntegrityError("Invalid SHA-256 for {}".format(label))
        if not fp.is_file():
            raise DinoScorerIntegrityError("Missing {} file: {}".format(label, fp))
        actual = sha256(fp.read_bytes()).hexdigest()
        if actual != exp_sha:
            raise DinoScorerIntegrityError(
                "{} SHA-256 mismatch: expected {}, got {}".format(label, exp_sha, actual)
            )

    pf = data.get("preflight_report")
    if not isinstance(pf, dict):
        raise DinoScorerIntegrityError("READY_BUNDLE missing preflight_report.")
    for t in DINO_REQUIRED_PREFLIGHT_TARGETS:
        if t not in pf:
            raise DinoScorerIntegrityError(
                "READY_BUNDLE missing preflight report for target {!r}.".format(t)
            )
        _validate_dino_preflight_entry(
            t,
            pf[t],
            expected_head_sha=head_sha,
            expected_backbone_sha=bb_sha,
            expected_lambda_str=lam_str,
        )
    return data


# ---------------------------------------------------------------------------
# Lightweight CPU Rollout Wrapper & GPU-Batched Epoch Scorer
# ---------------------------------------------------------------------------


class DinoFrameCaptureWrapper(gym.Wrapper):
    """Worker-local wrapper capturing 128x128 RGB frames & episode coordinates for main-process GPU DINO scoring."""

    def __init__(
        self,
        env: gym.Env,
        *,
        camera_id: str,
        expected_dt: float,
        frame_lag: int,
        render_size: int = DINO_RENDER_SIZE,
    ) -> None:
        super().__init__(env)
        if not isinstance(frame_lag, int) or isinstance(frame_lag, bool) or frame_lag < 1:
            raise ValueError("frame_lag must be an int >= 1, got {!r}".format(frame_lag))
        actual_dt = float(getattr(env, "dt", 0.0))
        if not math.isfinite(actual_dt) or not math.isclose(
            actual_dt, float(expected_dt), rel_tol=1e-4, abs_tol=1e-6
        ):
            raise ValueError(
                "DinoFrameCaptureWrapper dt mismatch: expected {}, got {}".format(
                    expected_dt, actual_dt
                )
            )
        self._camera_id = str(camera_id)
        self._frame_lag = int(frame_lag)
        self._render_size = int(render_size)
        self._ep_uid = (os.getpid() << 32) ^ (id(self) & 0xFFFFFFFF)
        self._ep_step = 0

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
        self._ep_uid += 1
        self._ep_step = 0
        return obs

    def step(self, action: Any) -> Tuple[Any, float, bool, Dict[str, Any]]:
        obs, reward, done, info = self.env.step(action)
        out_info = dict(info) if info is not None else {}
        out_info["dino_rgb"] = self._render_rgb()
        out_info["dino_ep_uid"] = np.int64(self._ep_uid)
        out_info["dino_ep_step"] = np.int32(self._ep_step)
        out_info["dino_ep_term"] = np.bool_(bool(done))
        out_info["dino_frame_lag"] = np.int32(self._frame_lag)
        self._ep_step += 1
        return obs, reward, done, out_info


def score_dino_epoch_paths(
    scorer: DinoTransferScorer,
    paths: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Pop `dino_rgb` from all paths, run bounded GPU DINO microbatches, inject scalar rewards."""
    if not paths:
        return {"dino_static_mean": 0.0, "dino_motion_mean": 0.0}

    rgb_chunks: List[np.ndarray] = []
    path_meta: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int]] = []
    offset = 0

    for path in paths:
        env_infos = path.get("env_infos")
        if env_infos is None or "dino_rgb" not in env_infos:
            raise KeyError(
                "Missing 'dino_rgb' in path['env_infos']; DinoFrameCaptureWrapper is required for dino_additive."
            )
        rgb = np.asarray(env_infos.pop("dino_rgb"), dtype=np.uint8)
        ep_uid = np.asarray(env_infos.pop("dino_ep_uid"), dtype=np.int64).reshape(-1)
        ep_step = np.asarray(env_infos.pop("dino_ep_step"), dtype=np.int64).reshape(-1)
        ep_term = np.asarray(env_infos.pop("dino_ep_term"), dtype=np.bool_).reshape(-1)
        lag_arr = np.asarray(env_infos.pop("dino_frame_lag"), dtype=np.int64).reshape(-1)
        T = len(path["actions"])
        if rgb.shape[0] != T or len(ep_uid) != T or len(ep_step) != T or len(ep_term) != T or len(lag_arr) != T:
            raise ValueError(
                "Mismatched dino metadata lengths vs path actions T={}.".format(T)
            )
        if not np.all(lag_arr == lag_arr[0]) or int(lag_arr[0]) < 1:
            raise ValueError("Invalid dino_frame_lag array in path: {!r}".format(lag_arr[:4]))
        lag = int(lag_arr[0])
        rgb_chunks.append(rgb)
        path_meta.append((offset, T, ep_uid, ep_step, ep_term, lag))
        offset += T

    all_rgb = np.concatenate(rgb_chunks, axis=0)
    cls_all, patch_all = scorer.extract_embeddings(
        all_rgb, device=device, batch_size=int(batch_size)
    )

    # Collect valid (prev_global_idx, curr_global_idx) pairs across all paths,
    # preserving indices across microbatch boundaries and enforcing strict contiguity.
    valid_prev_list: List[int] = []
    valid_curr_list: List[int] = []
    valid_targets: List[Tuple[int, int]] = []  # (path_idx, local_t)

    for p_idx, (base_off, T, ep_uid, ep_step, ep_term, lag) in enumerate(path_meta):
        for t in range(lag, T):
            # Verify uninterrupted contiguous steps across t-lag .. t with no intermediate termination
            uid_t = ep_uid[t]
            step_t = ep_step[t]
            ok = True
            for back in range(1, lag + 1):
                prev_t = t - back
                if ep_uid[prev_t] != uid_t or (step_t - ep_step[prev_t]) != back:
                    ok = False
                    break
                if bool(ep_term[prev_t]):
                    ok = False
                    break
            if ok:
                valid_prev_list.append(base_off + t - lag)
                valid_curr_list.append(base_off + t)
                valid_targets.append((p_idx, t))

    # Initialize neutral warmup arrays per path
    per_path_scores = [np.zeros(T, dtype=np.float32) for _, T, _, _, _, _ in path_meta]
    per_path_probs = [np.full(T, 0.5, dtype=np.float32) for _, T, _, _, _, _ in path_meta]
    per_path_warmups = [np.ones(T, dtype=np.float32) for _, T, _, _, _, _ in path_meta]
    per_path_u_st = [np.zeros(T, dtype=np.float32) for _, T, _, _, _, _ in path_meta]
    per_path_u_mo = [np.zeros(T, dtype=np.float32) for _, T, _, _, _, _ in path_meta]

    st_mean = 0.0
    mo_mean = 0.0
    if valid_prev_list:
        prev_t = torch.tensor(valid_prev_list, dtype=torch.long, device=device)
        curr_t = torch.tensor(valid_curr_list, dtype=torch.long, device=device)
        scores, probs, u_st, u_mo, _u_mo_g = scorer.score_embedding_pairs(
            cls_all, patch_all, prev_t, curr_t
        )
        if not (np.all(np.isfinite(scores)) and np.all(np.isfinite(probs))):
            raise RuntimeError("Non-finite scores produced by DinoTransferScorer.")
        for k, (p_idx, local_t) in enumerate(valid_targets):
            per_path_scores[p_idx][local_t] = scores[k]
            per_path_probs[p_idx][local_t] = probs[k]
            per_path_warmups[p_idx][local_t] = 0.0
            per_path_u_st[p_idx][local_t] = u_st[k]
            per_path_u_mo[p_idx][local_t] = u_mo[k]
        st_mean = float(np.mean(u_st))
        mo_mean = float(np.mean(u_mo))

    for p_idx, path in enumerate(paths):
        env_infos = path["env_infos"]
        env_infos["behavior_score"] = per_path_scores[p_idx]
        env_infos["behavior_prob"] = per_path_probs[p_idx]
        env_infos["behavior_warmup"] = per_path_warmups[p_idx]
        env_infos["dino_static_u"] = per_path_u_st[p_idx]
        env_infos["dino_motion_u"] = per_path_u_mo[p_idx]

    return {"dino_static_mean": st_mean, "dino_motion_mean": mo_mean}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--backbone_path", type=Path, default=DEFAULT_DINO_BACKBONE_PATH)
    parser.add_argument(
        "--expected_backbone_sha256", type=str, default=DINO_VITS14_EXPECTED_SHA256
    )
    parser.add_argument("--bundle_root", type=Path, default=DEFAULT_DINO_BUNDLE_ROOT)
    parser.add_argument("--img_size", type=int, default=DINO_IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--head_version", type=str, default="v1", choices=["v1", "v2"])
    args = parser.parse_args(argv)

    summary = train_and_publish_dino_bundle(
        source_dir=args.source_dir,
        backbone_path=args.backbone_path,
        expected_backbone_sha256=args.expected_backbone_sha256,
        bundle_root=args.bundle_root,
        img_size=args.img_size,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        head_version=args.head_version,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
