"""Purely visual frame-difference DoDont scorer, offline CV trainer, and 40 ms online wrapper.

Extracts 3-channel grayscale temporal-difference features from ordered RGB frame pairs
separated by 40 ms (25 Hz), eliminating static appearance/color/lighting shortcuts while
requiring zero joint indices, zero quadruped FK, and zero hand-crafted torso features:
  ch0: 5.0 * (g1 - g0)
  ch1: 5.0 * |g1 - g0|
  ch2: (g1 - g0) / max(|g1 - g0|, 1e-3)   (per-pair contrast-normalized motion pattern)

Trained strictly on the 8 pinned `quad_nominal` expert/random episodes rendered through
METRA's MuJoCo environment (camera "y", 25 fps, 4-10 s window), validated via 4 paired
episode-level folds, and published as an immutable SHA-256-verified bundle.
"""

import argparse
from collections import deque
from hashlib import blake2b, sha256
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _THIS_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hierarchical_dodont.behavior_reward import extract_torso_snapshot  # noqa: E402
from hierarchical_dodont.embodiments import (  # noqa: E402
    get_embodiment,
    make_quadruped_physics,
)


FRAMEDIFF_FORMAT_VERSION = 1
PREPROC_VERSION = "framediff_gray3_v1"
IMAGE_SIZE = 84
SHIFT_PIXELS = 4
TARGET_DELTA_SECONDS = 0.04  # 25 Hz (40 ms inter-frame delta)
CLIP_START_INDEX = 200  # 4.0 s at 50 Hz
CLIP_STOP_INDEX = 500  # 10.0 s at 50 Hz (exclusive -> 150 frames at stride 2)
CLIP_STRIDE = 2  # 50 Hz -> 25 Hz
EXPECTED_RAW_STEPS = 1001
EXPECTED_PHYSICS_DIM = 57
DEFAULT_TRAIN_STEPS = 240
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1e-4
DEFAULT_SEED = 17
MIN_CV_BALANCED_ACC = 0.75

# Exact 8 pinned quad_nominal source files and SHA-256 digests (from dodont-quadruped/manifest.json)
PINNED_SOURCE_SHA256: Dict[str, str] = {
    "expert_000001.npz": "828a47ec6b3e3de737606e31bd2c52f082239e3f576e1a41ba0de2e44b6ee5e1",
    "expert_000006.npz": "171e1b9d5eb5ff6c4cbb2bc5d84d319737a1029574a0bdb404420a987553acbb",
    "expert_000013.npz": "51711a70215484883a09b698e23a52d9d35ad791c2d193f2a5bd3556ff409456",
    "expert_000015.npz": "0ff4c6b8be62c3c65740e8b4fd8876f2b41488c490d743011e376c3a47a3c24c",
    "episode_000001_1000.npz": "5976657648119327cbc554c6f0a92a2318bd3655e9f3cf3867fd0435ad75b0f8",
    "episode_000201_1000.npz": "dce39a00cb09e950cc6c9cd5a8839a7232fee52b31f351f9333153fe00e5a81d",
    "episode_000301_1000.npz": "ed4ca8a5df896d2f9effaebdd4fee0ec92ee8d4fce666e84379d499bf7a9fa3f",
    "episode_000501_1000.npz": "e439dc0fd7f798234fbf4feaad958860abf7d1f8558f120aff5a81d46e3a6873",
}

# 4 prespecified paired episode-level CV folds: (expert_do_file, random_dont_file)
PAIRED_FOLDS: Tuple[Tuple[str, str], ...] = (
    ("expert_000001.npz", "episode_000001_1000.npz"),
    ("expert_000006.npz", "episode_000201_1000.npz"),
    ("expert_000013.npz", "episode_000301_1000.npz"),
    ("expert_000015.npz", "episode_000501_1000.npz"),
)

DEFAULT_SOURCE_DIR = _PROJECT_DIR / "dodont-quadruped" / ".work" / "source"
DEFAULT_BUNDLE_ROOT = _THIS_DIR / "artifacts" / "oscar_framediff_locked"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class FrameDiffIntegrityError(RuntimeError):
    """Raised when a frozen FrameDiff scorer fails SHA-256, schema, or source pinning checks."""


def validate_sha256_hex(digest: str, label: str = "sha256") -> str:
    cleaned = str(digest).strip().lower()
    if not _SHA256_RE.match(cleaned):
        raise FrameDiffIntegrityError(
            "Invalid {} format (expected 64 lowercase hex chars): {!r}".format(label, digest)
        )
    return cleaned


def _resize_nchw(frames: torch.Tensor, size: int = IMAGE_SIZE) -> torch.Tensor:
    if frames.shape[-2:] == (size, size):
        return frames.float()
    return F.interpolate(
        frames.float(),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def _rgb_to_gray(x_float01: torch.Tensor) -> torch.Tensor:
    return (
        0.299 * x_float01[:, 0:1]
        + 0.587 * x_float01[:, 1:2]
        + 0.114 * x_float01[:, 2:3]
    )


def framediff_features_from_nchw(
    prev_nchw_uint8: torch.Tensor,
    next_nchw_uint8: torch.Tensor,
    size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Convert uint8 NCHW RGB pairs (N, 3, H, W) -> 3-channel float32 framediff (N, 3, 84, 84)."""
    if (
        prev_nchw_uint8.shape != next_nchw_uint8.shape
        or prev_nchw_uint8.ndim != 4
        or prev_nchw_uint8.shape[1] != 3
        or prev_nchw_uint8.dtype != torch.uint8
        or next_nchw_uint8.dtype != torch.uint8
    ):
        raise ValueError(
            "Expected equally shaped uint8 NCHW RGB tensors (N, 3, H, W), got {} ({}) and {} ({}).".format(
                tuple(prev_nchw_uint8.shape),
                prev_nchw_uint8.dtype,
                tuple(next_nchw_uint8.shape),
                next_nchw_uint8.dtype,
            )
        )
    f0 = _resize_nchw(prev_nchw_uint8, size=size) / 255.0
    f1 = _resize_nchw(next_nchw_uint8, size=size) / 255.0
    g0 = _rgb_to_gray(f0)
    g1 = _rgb_to_gray(f1)
    diff = g1 - g0
    scale = diff.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-3)
    return torch.cat((diff * 5.0, diff.abs() * 5.0, diff / scale), dim=1).contiguous()


def framediff_features_from_nhwc(
    prev_nhwc: np.ndarray,
    next_nhwc: np.ndarray,
    size: int = IMAGE_SIZE,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Convert uint8 NHWC (or HWC) numpy RGB arrays -> (N, 3, 84, 84) float32 framediff tensor."""
    p = np.asarray(prev_nhwc)
    n = np.asarray(next_nhwc)
    if p.dtype != np.uint8 or n.dtype != np.uint8:
        raise ValueError(
            "Expected uint8 RGB arrays, got dtypes {} and {}.".format(p.dtype, n.dtype)
        )
    if p.ndim == 3:
        p = p[None]
        n = n[None]
    if p.shape != n.shape or p.ndim != 4 or p.shape[-1] != 3:
        raise ValueError(
            "Expected matching NHWC uint8 RGB arrays, got {} and {}.".format(p.shape, n.shape)
        )
    p_t = torch.from_numpy(np.ascontiguousarray(p.transpose(0, 3, 1, 2)))
    n_t = torch.from_numpy(np.ascontiguousarray(n.transpose(0, 3, 1, 2)))
    if device is not None:
        p_t = p_t.to(device)
        n_t = n_t.to(device)
    return framediff_features_from_nchw(p_t, n_t, size=size)


class FrameDiffScorer(nn.Module):
    """4-layer stride-2 Conv2d + 3-layer MLP scoring 3-channel 84x84 framediff motion tensors."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward_features(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                "Expected (N, 3, {}, {}) framediff features, got {}.".format(
                    IMAGE_SIZE, IMAGE_SIZE, tuple(features.shape)
                )
            )
        return 2.0 * self.head(self.backbone(features)).squeeze(-1)

    def forward(self, current_nchw: torch.Tensor, following_nchw: torch.Tensor) -> torch.Tensor:
        """Accept uint8 NCHW RGB batches (N, 3, H, W) and return Do probabilities in [0, 1]."""
        feats = framediff_features_from_nchw(current_nchw, following_nchw, size=IMAGE_SIZE)
        return self.forward_features(feats).sigmoid()


def _fork_rng_devices(device: torch.device) -> List[int]:
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return [int(idx)]
    return []


def load_framediff_scorer(
    checkpoint_path: Path,
    expected_sha256: Optional[str] = None,
    allow_unpinned: bool = False,
    device: str = "cpu",
) -> Tuple[FrameDiffScorer, str, Dict[str, Any]]:
    """RNG-neutral, pre-deserialization SHA-256-verified loader for frozen FrameDiffScorer."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError("FrameDiff scorer checkpoint not found: {}".format(ckpt_path))
    raw_bytes = ckpt_path.read_bytes()
    actual_sha256 = sha256(raw_bytes).hexdigest()

    if expected_sha256 is not None:
        exp = validate_sha256_hex(expected_sha256, label="expected_framediff_sha256")
        if actual_sha256 != exp:
            raise FrameDiffIntegrityError(
                "FrameDiff scorer SHA-256 mismatch for {}: expected {}, got {}.".format(
                    ckpt_path, exp, actual_sha256
                )
            )
    elif not allow_unpinned:
        raise FrameDiffIntegrityError(
            "expected_sha256 must be pinned when loading {} "
            "(pass allow_unpinned=True only for local development).".format(ckpt_path)
        )

    dev = torch.device(device)
    # Isolate RNG state so instantiating conv/linear layers never perturbs seeded online init.
    with torch.random.fork_rng(devices=_fork_rng_devices(dev)):
        payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu")
        if payload.get("format_version") != FRAMEDIFF_FORMAT_VERSION:
            raise FrameDiffIntegrityError(
                "Unsupported FrameDiff scorer format_version: {!r}".format(
                    payload.get("format_version")
                )
            )
        if payload.get("preproc_version") != PREPROC_VERSION:
            raise FrameDiffIntegrityError(
                "Unsupported FrameDiff preproc_version: {!r} (expected {!r}).".format(
                    payload.get("preproc_version"), PREPROC_VERSION
                )
            )
        model = FrameDiffScorer().to(dev)
        model.load_state_dict(payload["model_state_dict"])
        model.eval().requires_grad_(False)

    metadata = {
        "format_version": int(payload["format_version"]),
        "preproc_version": str(payload["preproc_version"]),
        "input": dict(payload.get("input", {})),
        "training": dict(payload.get("training", {})),
        "cv_report": dict(payload.get("cv_report", {})),
        "training_report": dict(payload.get("training_report", {})),
    }
    return model, actual_sha256, metadata


@torch.inference_mode()
def score_rgb_pairs_framediff(
    scorer: FrameDiffScorer,
    rgb_prev_nhwc: np.ndarray,
    rgb_next_nhwc: np.ndarray,
    device: str = "cpu",
    batch_size: int = 128,
) -> np.ndarray:
    """Score NHWC uint8 frame pairs with frozen FrameDiffScorer -> float32 probs in [0, 1]."""
    p = np.asarray(rgb_prev_nhwc)
    n = np.asarray(rgb_next_nhwc)
    if p.ndim == 3:
        p = p[None]
        n = n[None]
    dev = torch.device(device)
    out: List[np.ndarray] = []
    for start in range(0, p.shape[0], batch_size):
        feats = framediff_features_from_nhwc(
            p[start : start + batch_size],
            n[start : start + batch_size],
            size=IMAGE_SIZE,
            device=dev,
        )
        probs = scorer.forward_features(feats).sigmoid().detach().cpu().numpy()
        out.append(probs)
    return np.concatenate(out, axis=0).astype(np.float32)


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    pos = y_t == 1
    neg = y_t == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_s[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _random_shift(batch: torch.Tensor, shift: int = SHIFT_PIXELS) -> torch.Tensor:
    b, _c, h, w = batch.shape
    padded = F.pad(batch, (shift,) * 4, mode="replicate")
    idx_h = torch.arange(h, device=batch.device)
    idx_w = torch.arange(w, device=batch.device)
    shifts = torch.randint(2 * shift + 1, (b, 2, 1, 1), device=batch.device)
    rows = idx_h[None, :, None] + shifts[:, 0]
    cols = idx_w[None, None, :] + shifts[:, 1]
    b_idx = torch.arange(b, device=batch.device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[b_idx, rows, cols].permute(0, 3, 1, 2).contiguous()


def _augment_framediff_batch(batch: torch.Tensor) -> torch.Tensor:
    x = _random_shift(batch, SHIFT_PIXELS)
    flip = torch.rand(len(x), device=x.device) < 0.5
    if bool(flip.any()):
        x[flip] = torch.flip(x[flip], dims=[3])
    scales = torch.empty(len(x), device=x.device).uniform_(0.85, 1.15)
    theta = torch.zeros(len(x), 2, 3, device=x.device)
    theta[:, 0, 0] = scales
    theta[:, 1, 1] = scales
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


def render_pinned_nominal_clips(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    render_size: int = IMAGE_SIZE,
    camera_id: str = "y",
) -> Tuple[List[Tuple[str, int, torch.Tensor]], Dict[str, str]]:
    """Verify exact SHA-256 of all 8 source .npz files and render framediff pairs on quad_nominal."""
    src_dir = Path(source_dir)
    nom_spec = get_embodiment("quad_nominal")
    physics = make_quadruped_physics(nom_spec, color=True)

    clips: List[Tuple[str, int, torch.Tensor]] = []
    verified_hashes: Dict[str, str] = {}

    ordered_specs: List[Tuple[str, int]] = []
    for do_file, dont_file in PAIRED_FOLDS:
        ordered_specs.append((do_file, 1))
        ordered_specs.append((dont_file, 0))

    for filename, target in ordered_specs:
        fpath = src_dir / filename
        if not fpath.is_file():
            raise FileNotFoundError("Pinned source episode missing: {}".format(fpath))
        raw = fpath.read_bytes()
        digest = sha256(raw).hexdigest()
        expected = PINNED_SOURCE_SHA256[filename]
        if digest != expected:
            raise FrameDiffIntegrityError(
                "Source episode SHA-256 mismatch for {}: expected {}, got {}.".format(
                    filename, expected, digest
                )
            )
        verified_hashes[filename] = digest

        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            full_states = np.asarray(data["physics"], dtype=np.float64)
        if full_states.shape != (EXPECTED_RAW_STEPS, EXPECTED_PHYSICS_DIM):
            raise ValueError(
                "Unexpected physics array shape in {}: {} (expected ({}, {})).".format(
                    filename, full_states.shape, EXPECTED_RAW_STEPS, EXPECTED_PHYSICS_DIM
                )
            )
        if not bool(np.isfinite(full_states).all()):
            raise ValueError("Non-finite physics states in {}.".format(filename))

        sub_states = full_states[CLIP_START_INDEX:CLIP_STOP_INDEX:CLIP_STRIDE]
        frames = np.empty((len(sub_states), render_size, render_size, 3), dtype=np.uint8)
        for i, state in enumerate(sub_states):
            physics.set_state(state)
            physics.forward()
            frames[i] = physics.render(height=render_size, width=render_size, camera_id=camera_id)

        feats = framediff_features_from_nhwc(frames[:-1], frames[1:], size=IMAGE_SIZE)
        clips.append((filename, int(target), feats))

    return clips, verified_hashes


def _fit_framediff_cnn(
    clips: Sequence[Tuple[str, int, torch.Tensor]],
    *,
    steps: int = DEFAULT_TRAIN_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> FrameDiffScorer:
    dev = torch.device(device)
    torch.manual_seed(int(seed))
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    pos_x = torch.cat([feats for _, lbl, feats in clips if lbl == 1], dim=0).to(dev)
    neg_x = torch.cat([feats for _, lbl, feats in clips if lbl == 0], dim=0).to(dev)
    if len(pos_x) == 0 or len(neg_x) == 0:
        raise ValueError("Both positive (Do) and negative (Don't) clips are required.")

    model = FrameDiffScorer().to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    half = int(batch_size) // 2
    targets = torch.cat(
        (torch.zeros(half, device=dev), torch.ones(half, device=dev)), dim=0
    )

    model.train()
    for _step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        idx_neg = torch.randint(len(neg_x), (half,), device=dev)
        idx_pos = torch.randint(len(pos_x), (half,), device=dev)
        batch = torch.cat((neg_x[idx_neg], pos_x[idx_pos]), dim=0)
        batch = _augment_framediff_batch(batch)
        logits = model.forward_features(batch)
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        optimizer.step()

    return model.eval().requires_grad_(False)


@torch.inference_mode()
def _evaluate_framediff_clips(
    model: FrameDiffScorer,
    clips: Sequence[Tuple[str, int, torch.Tensor]],
    device: str = "cpu",
) -> Dict[str, Any]:
    dev = torch.device(device)
    all_y: List[np.ndarray] = []
    all_p: List[np.ndarray] = []
    per_clip: List[Dict[str, Any]] = []

    for filename, target, feats in clips:
        probs_chunks: List[np.ndarray] = []
        for chunk in feats.split(128):
            probs_chunks.append(
                model.forward_features(chunk.to(dev)).sigmoid().detach().cpu().numpy()
            )
        probs = np.concatenate(probs_chunks, axis=0)
        preds = (probs >= 0.5).astype(np.int64)
        acc = float(np.mean(preds == int(target)))
        per_clip.append(
            {
                "file": filename,
                "target": int(target),
                "pairs": int(len(probs)),
                "mean_prob": float(probs.mean()),
                "pair_acc": acc,
            }
        )
        all_y.append(np.full(len(probs), int(target), dtype=np.int64))
        all_p.append(probs)

    y_cat = np.concatenate(all_y, axis=0)
    p_cat = np.concatenate(all_p, axis=0)
    preds_cat = (p_cat >= 0.5).astype(np.int64)
    tpr = float(np.mean(preds_cat[y_cat == 1] == 1))
    tnr = float(np.mean(preds_cat[y_cat == 0] == 0))
    return {
        "roc_auc": _roc_auc_score(y_cat, p_cat),
        "balanced_acc": 0.5 * (tpr + tnr),
        "mean_do_prob": float(p_cat[y_cat == 1].mean()),
        "mean_dont_prob": float(p_cat[y_cat == 0].mean()),
        "clips": per_clip,
    }


def train_and_publish_framediff_bundle(
    *,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    bundle_root: Path = DEFAULT_BUNDLE_ROOT,
    steps: int = DEFAULT_TRAIN_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
    min_cv_balanced_acc: float = MIN_CV_BALANCED_ACC,
) -> Dict[str, Any]:
    """Run 4-fold episode CV + 8-clip final fit, validate, and atomically publish immutable bundle."""
    t0 = perf_counter()
    clips, verified_hashes = render_pinned_nominal_clips(source_dir=source_dir)
    clip_by_name = {name: (name, lbl, feats) for name, lbl, feats in clips}

    fold_reports: List[Dict[str, Any]] = []
    for fold_idx, (hold_do, hold_dont) in enumerate(PAIRED_FOLDS):
        hold_set = {hold_do, hold_dont}
        tr_clips = [c for c in clips if c[0] not in hold_set]
        va_clips = [clip_by_name[hold_do], clip_by_name[hold_dont]]
        fold_model = _fit_framediff_cnn(
            tr_clips,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed + fold_idx,
            device=device,
        )
        fold_eval = _evaluate_framediff_clips(fold_model, va_clips, device=device)
        fold_eval["fold_idx"] = int(fold_idx)
        fold_eval["held_out"] = [hold_do, hold_dont]
        fold_reports.append(fold_eval)

    cv_summary = {
        "num_folds": len(fold_reports),
        "mean_roc_auc": float(np.mean([r["roc_auc"] for r in fold_reports])),
        "mean_balanced_acc": float(np.mean([r["balanced_acc"] for r in fold_reports])),
        "mean_do_prob": float(np.mean([r["mean_do_prob"] for r in fold_reports])),
        "mean_dont_prob": float(np.mean([r["mean_dont_prob"] for r in fold_reports])),
        "folds": fold_reports,
    }
    if cv_summary["mean_balanced_acc"] < float(min_cv_balanced_acc):
        raise RuntimeError(
            "FrameDiff 4-fold CV balanced accuracy {:.4f} < required {:.4f}.".format(
                cv_summary["mean_balanced_acc"], min_cv_balanced_acc
            )
        )
    if not (cv_summary["mean_do_prob"] > cv_summary["mean_dont_prob"]):
        raise RuntimeError(
            "FrameDiff polarity check failed: mean_do_prob ({:.4f}) <= mean_dont_prob ({:.4f}).".format(
                cv_summary["mean_do_prob"], cv_summary["mean_dont_prob"]
            )
        )

    final_model = _fit_framediff_cnn(
        clips,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        device=device,
    )
    train_report = _evaluate_framediff_clips(final_model, clips, device=device)
    if not (train_report["mean_do_prob"] > train_report["mean_dont_prob"]):
        raise RuntimeError("Final FrameDiff fit failed Do > Don't polarity check.")

    payload = {
        "format_version": FRAMEDIFF_FORMAT_VERSION,
        "preproc_version": PREPROC_VERSION,
        "model_state_dict": {
            k: v.detach().cpu() for k, v in final_model.state_dict().items()
        },
        "input": {
            "rgb": True,
            "dtype": "uint8",
            "resize": IMAGE_SIZE,
            "target_delta_seconds": TARGET_DELTA_SECONDS,
            "camera_quadruped": "y",
            "camera_cheetah": "side",
            "positive_label": "do",
        },
        "training": {
            "seed": int(seed),
            "steps": int(steps),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "shift_pixels": SHIFT_PIXELS,
            "augmentations": ["shift_4px", "hflip_0.5", "zoom_0.85_1.15"],
            "source_embodiment": "quad_nominal",
            "source_sha256": verified_hashes,
            "paired_folds": [list(pair) for pair in PAIRED_FOLDS],
            "torch_version": str(torch.__version__),
            "elapsed_sec": round(perf_counter() - t0, 2),
        },
        "cv_report": cv_summary,
        "training_report": train_report,
    }

    root = Path(bundle_root)
    root.mkdir(parents=True, exist_ok=True)
    staging_dir = root / ".staging_{}_{}".format(os.getpid(), int(perf_counter() * 1e6))
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        ckpt_staged = staging_dir / "framediff_scorer.pt"
        torch.save(payload, str(ckpt_staged))
        ckpt_sha = sha256(ckpt_staged.read_bytes()).hexdigest()

        # Verify exact reload parity from raw bytes before publishing
        reloaded, reloaded_sha, _meta = load_framediff_scorer(
            ckpt_staged, expected_sha256=ckpt_sha, device="cpu"
        )
        assert reloaded_sha == ckpt_sha
        sample_feats = clips[0][2][:8]
        with torch.inference_mode():
            expected_probs = final_model.to("cpu").forward_features(sample_feats).sigmoid()
            actual_probs = reloaded.forward_features(sample_feats).sigmoid()
        torch.testing.assert_close(actual_probs, expected_probs, atol=0.0, rtol=0.0)
        if not bool(((actual_probs >= 0.0) & (actual_probs <= 1.0)).all()):
            raise RuntimeError("Reloaded FrameDiff scorer emitted out-of-range probabilities.")

        meta_obj = {
            "format_version": FRAMEDIFF_FORMAT_VERSION,
            "preproc_version": PREPROC_VERSION,
            "checkpoint_file": "framediff_scorer.pt",
            "checkpoint_sha256": ckpt_sha,
            "input": payload["input"],
            "training": payload["training"],
            "cv_report": cv_summary,
            "training_report": train_report,
        }
        (staging_dir / "framediff_scorer.meta.json").write_text(
            json.dumps(meta_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging_dir / "framediff_scorer.sha256").write_text(
            ckpt_sha + "\n", encoding="utf-8"
        )

        bundle_dir = root / ("bundle_" + ckpt_sha[:12])
        if bundle_dir.exists():
            # Identical content hash already published; verify its checkpoint matches byte-for-byte
            existing_ckpt = bundle_dir / "framediff_scorer.pt"
            if not existing_ckpt.is_file() or sha256(existing_ckpt.read_bytes()).hexdigest() != ckpt_sha:
                raise FrameDiffIntegrityError(
                    "Existing immutable bundle dir {} does not match digest {}.".format(
                        bundle_dir, ckpt_sha
                    )
                )
            shutil.rmtree(staging_dir)
        else:
            os.replace(str(staging_dir), str(bundle_dir))
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return {
        "bundle_dir": str(bundle_dir),
        "checkpoint_path": str(bundle_dir / "framediff_scorer.pt"),
        "checkpoint_sha256": ckpt_sha,
        "meta_path": str(bundle_dir / "framediff_scorer.meta.json"),
        "cv_mean_roc_auc": cv_summary["mean_roc_auc"],
        "cv_mean_balanced_acc": cv_summary["mean_balanced_acc"],
        "train_mean_do_prob": train_report["mean_do_prob"],
        "train_mean_dont_prob": train_report["mean_dont_prob"],
    }


REQUIRED_PREFLIGHT_TARGETS: Tuple[str, ...] = ("quad_target_long_light", "cheetah")


def _validate_preflight_report(
    preflight_report: Any,
    expected_ckpt_sha: str,
    required_targets: Sequence[str] = REQUIRED_PREFLIGHT_TARGETS,
) -> Dict[str, Any]:
    if not isinstance(preflight_report, dict):
        raise FrameDiffIntegrityError("preflight_report must be a dict.")
    for tgt in required_targets:
        if tgt not in preflight_report or not isinstance(preflight_report[tgt], dict):
            raise FrameDiffIntegrityError(
                "preflight_report missing required target {!r}.".format(tgt)
            )
        rep = preflight_report[tgt]
        for field in (
            "measured_train_transitions",
            "non_warmup_scored_transitions",
            "post_warmup_abs_raw_reward_mean",
            "framediff_scorer_sha256",
        ):
            if field not in rep:
                raise FrameDiffIntegrityError(
                    "preflight_report[{!r}] missing required field {!r}.".format(tgt, field)
                )
        n_tr = rep["measured_train_transitions"]
        n_nw = rep["non_warmup_scored_transitions"]
        if isinstance(n_tr, bool) or not isinstance(n_tr, int) or n_tr <= 0:
            raise FrameDiffIntegrityError(
                "preflight_report[{!r}] measured_train_transitions must be a positive int, got {!r}.".format(
                    tgt, n_tr
                )
            )
        if isinstance(n_nw, bool) or not isinstance(n_nw, int) or n_nw <= 0 or n_nw > n_tr:
            raise FrameDiffIntegrityError(
                "preflight_report[{!r}] non_warmup_scored_transitions ({!r}) must be an int in (0, {}].".format(
                    tgt, n_nw, n_tr
                )
            )
        abs_r = rep["post_warmup_abs_raw_reward_mean"]
        if isinstance(abs_r, bool) or abs_r is None or not math.isfinite(float(abs_r)) or float(abs_r) < 0.0:
            raise FrameDiffIntegrityError(
                "preflight_report[{!r}] has invalid post_warmup_abs_raw_reward_mean={!r}.".format(
                    tgt, abs_r
                )
            )
        rep_sha = validate_sha256_hex(rep["framediff_scorer_sha256"], label="preflight_scorer_sha256")
        if rep_sha != expected_ckpt_sha:
            raise FrameDiffIntegrityError(
                "preflight_report[{!r}] scorer SHA {} != expected {}.".format(
                    tgt, rep_sha, expected_ckpt_sha
                )
            )
    return preflight_report


def _compute_descriptor_sha256(payload_without_digest: Dict[str, Any]) -> str:
    canonical = json.dumps(payload_without_digest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(canonical).hexdigest()


def write_ready_bundle_descriptor(
    *,
    bundle_dir: Path,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    behavior_lambda: float,
    preflight_report: Dict[str, Any],
    baseline_audited: bool = False,
    descriptor_path: Optional[Path] = None,
) -> Path:
    """Atomically publish an immutable, content-addressed ready descriptor without replacement.

    Writes the complete canonical JSON to a private temp file in the same directory, fsyncs it,
    and publishes via `os.link` (atomic no-replace). Identical byte-for-byte repeats are allowed;
    any conflicting publication at the same path raises FrameDiffIntegrityError.
    """
    sha = validate_sha256_hex(checkpoint_sha256, label="checkpoint_sha256")
    lam_raw = float(behavior_lambda)
    if not math.isfinite(lam_raw) or lam_raw <= 0.0:
        raise ValueError("behavior_lambda must be finite and > 0, got {!r}.".format(behavior_lambda))
    lam_q = round(lam_raw, 8)
    if not math.isfinite(lam_q) or lam_q <= 0.0:
        raise ValueError(
            "Quantized behavior_lambda ({!r} -> {!r}) must remain > 0.".format(behavior_lambda, lam_q)
        )
    if baseline_audited is not True:
        raise FrameDiffIntegrityError(
            "Refusing to publish production ready_bundle without explicit baseline_audited=True."
        )
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file() or sha256(ckpt.read_bytes()).hexdigest() != sha:
        raise FrameDiffIntegrityError("Checkpoint missing or SHA mismatch when writing ready descriptor.")

    _validate_preflight_report(preflight_report, expected_ckpt_sha=sha)

    body: Dict[str, Any] = {
        "format_version": FRAMEDIFF_FORMAT_VERSION,
        "preproc_version": PREPROC_VERSION,
        "bundle_dir": str(Path(bundle_dir)),
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha,
        "behavior_lambda": lam_q,
        "baseline_audited": True,
        "preflight_verified": True,
        "preflight_report": preflight_report,
    }
    desc_hash = _compute_descriptor_sha256(body)
    payload = dict(body)
    payload["descriptor_sha256"] = desc_hash
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

    desc_path = (
        Path(descriptor_path)
        if descriptor_path is not None
        else (Path(bundle_dir) / ("ready_bundle_" + desc_hash[:12] + ".json"))
    )
    desc_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = desc_path.parent / ".ready_tmp_{}_{}".format(os.getpid(), int(perf_counter() * 1e6))
    try:
        with open(str(tmp_path), "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(str(tmp_path), str(desc_path))
        except FileExistsError:
            existing_bytes = desc_path.read_bytes()
            if existing_bytes != encoded:
                raise FrameDiffIntegrityError(
                    "Conflicting ready descriptor already exists at {}.".format(desc_path)
                )
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return desc_path


def validate_ready_bundle_descriptor(
    descriptor_path: Path,
    *,
    require_content_addressed_name: bool = True,
) -> Dict[str, Any]:
    """Fail-closed validation of an immutable ready_bundle descriptor and its checkpoint bytes."""
    p = Path(descriptor_path)
    if p.is_symlink():
        raise FrameDiffIntegrityError(
            "READY_BUNDLE must be an immutable regular file, not a symlink alias: {}".format(p)
        )
    if not p.is_file():
        raise FrameDiffIntegrityError("READY_BUNDLE file not found: {}".format(p))
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FrameDiffIntegrityError("Malformed JSON in READY_BUNDLE {}: {}".format(p, exc)) from exc
    if not isinstance(data, dict):
        raise FrameDiffIntegrityError("READY_BUNDLE must be a JSON object.")
    if data.get("format_version") != FRAMEDIFF_FORMAT_VERSION:
        raise FrameDiffIntegrityError("Unsupported READY_BUNDLE format_version.")
    if data.get("preproc_version") != PREPROC_VERSION:
        raise FrameDiffIntegrityError("Unsupported READY_BUNDLE preproc_version.")
    if data.get("preflight_verified") is not True:
        raise FrameDiffIntegrityError("READY_BUNDLE must have preflight_verified=True.")
    if data.get("baseline_audited") is not True:
        raise FrameDiffIntegrityError("READY_BUNDLE must have baseline_audited=True.")

    rec_desc_sha = validate_sha256_hex(
        str(data.get("descriptor_sha256", "")), label="descriptor_sha256"
    )
    body = {k: v for k, v in data.items() if k != "descriptor_sha256"}
    actual_desc_sha = _compute_descriptor_sha256(body)
    if actual_desc_sha != rec_desc_sha:
        raise FrameDiffIntegrityError(
            "READY_BUNDLE descriptor_sha256 mismatch: expected {}, got {}.".format(
                rec_desc_sha, actual_desc_sha
            )
        )
    if require_content_addressed_name:
        expected_name = "ready_bundle_" + actual_desc_sha[:12] + ".json"
        if p.name != expected_name:
            raise FrameDiffIntegrityError(
                "READY_BUNDLE basename {!r} does not match content-addressed name {!r}.".format(
                    p.name, expected_name
                )
            )

    sha = validate_sha256_hex(str(data.get("checkpoint_sha256", "")), label="checkpoint_sha256")
    lam_raw = data.get("behavior_lambda")
    if isinstance(lam_raw, bool) or lam_raw is None or not math.isfinite(float(lam_raw)) or round(float(lam_raw), 8) <= 0.0:
        raise FrameDiffIntegrityError("Invalid quantized behavior_lambda in READY_BUNDLE: {!r}".format(lam_raw))
    ckpt = Path(str(data.get("checkpoint_path", "")))
    if not ckpt.is_file():
        raise FrameDiffIntegrityError("Checkpoint referenced by READY_BUNDLE not found: {}".format(ckpt))
    if sha256(ckpt.read_bytes()).hexdigest() != sha:
        raise FrameDiffIntegrityError("Checkpoint bytes at {} do not match READY_BUNDLE sha256.".format(ckpt))

    _validate_preflight_report(data.get("preflight_report"), expected_ckpt_sha=sha)
    return data


class FrameDiffOutcomeWrapper(gym.Wrapper):
    """Worker-local 40 ms RGB-difference scorer emitting scalar behavior_score in [-1, 1].

    Keeps a short per-worker RGB deque of length `frame_lag + 1` where
    `frame_lag * dt == 0.04 s` (lag=1 on quadruped dt=0.04s; lag=2 on cheetah dt=0.02s).
    Never places raw RGB arrays into `env_infos` (zero IPC/replay bloat).
    """

    def __init__(
        self,
        env: Any,
        *,
        checkpoint_path: Optional[Path] = None,
        expected_sha256: Optional[str] = None,
        allow_unpinned: bool = False,
        camera_id: str = "y",
        expected_dt: float = 0.04,
        target_delta_seconds: float = TARGET_DELTA_SECONDS,
        rgb_size: int = IMAGE_SIZE,
        scorer_override: Optional[FrameDiffScorer] = None,
        worker_tag: Optional[int] = None,
    ) -> None:
        super().__init__(env)
        self._domain = getattr(env, "_domain", "quadruped")
        raw_dt = getattr(self.env, "dt", None)
        if raw_dt is None:
            raise ValueError("Wrapped environment does not expose control attribute `dt`.")
        dt_val = float(raw_dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError("Wrapped environment has invalid dt={!r}.".format(raw_dt))
        if not np.isclose(dt_val, float(expected_dt), rtol=1e-3, atol=1e-4):
            raise ValueError(
                "Environment dt ({}) does not match expected_dt ({}) for domain {!r}.".format(
                    dt_val, expected_dt, self._domain
                )
            )
        lag = int(round(float(target_delta_seconds) / dt_val))
        if lag < 1 or abs(lag * dt_val - float(target_delta_seconds)) > 1e-4:
            raise ValueError(
                "Cannot realize target_delta_seconds={} with dt={} (lag={}, lag*dt={}).".format(
                    target_delta_seconds, dt_val, lag, lag * dt_val
                )
            )
        self.dt: float = dt_val
        self.expected_dt: float = float(expected_dt)
        self.target_delta_seconds: float = float(target_delta_seconds)
        self.frame_lag: int = lag
        self.camera_id: str = str(camera_id)
        self.rgb_size: int = int(rgb_size)

        if scorer_override is None and checkpoint_path is None:
            raise ValueError("Provide either checkpoint_path or scorer_override.")
        self._checkpoint_path: Optional[Path] = Path(checkpoint_path) if checkpoint_path is not None else None
        self._expected_sha256: Optional[str] = (
            validate_sha256_hex(expected_sha256, label="expected_sha256")
            if expected_sha256 is not None
            else None
        )
        self._allow_unpinned: bool = bool(allow_unpinned)
        self._scorer: Optional[FrameDiffScorer] = scorer_override
        self._scorer_sha256: str = ""
        if self._scorer is not None:
            self._scorer.eval().requires_grad_(False)

        if worker_tag is None:
            seed_bytes = "{}:{}:{}".format(os.getpid(), id(self), self._domain).encode("utf-8")
            digest = blake2b(seed_bytes, digest_size=4).digest()
            worker_tag = int.from_bytes(digest, "little") & 0x7FFFFFFF
        self._worker_tag = int(worker_tag) & 0x7FFFFFFF
        self._episode_counter = 0
        self._episode_uid = 0
        self._step_idx = 0
        self._frame_buf: Deque[np.ndarray] = deque(maxlen=self.frame_lag + 1)

    def _ensure_scorer(self) -> FrameDiffScorer:
        if self._scorer is None:
            assert self._checkpoint_path is not None
            model, sha, _meta = load_framediff_scorer(
                self._checkpoint_path,
                expected_sha256=self._expected_sha256,
                allow_unpinned=self._allow_unpinned,
                device="cpu",
            )
            self._scorer = model
            self._scorer_sha256 = sha
        return self._scorer

    def _render_rgb(self) -> np.ndarray:
        frame = self.env.physics.render(
            height=self.rgb_size,
            width=self.rgb_size,
            camera_id=self.camera_id,
        )
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        if arr.shape != (self.rgb_size, self.rgb_size, 3):
            raise RuntimeError(
                "Unexpected rendered RGB shape {} (expected ({}, {}, 3)).".format(
                    arr.shape, self.rgb_size, self.rgb_size
                )
            )
        return arr

    def reset(self, **kwargs: Any) -> Any:
        obs = self.env.reset(**kwargs)
        self._episode_counter += 1
        self._episode_uid = (self._worker_tag << 32) | (self._episode_counter & 0xFFFFFFFF)
        self._step_idx = 0
        self._frame_buf.clear()
        self._frame_buf.append(self._render_rgb())
        return obs

    def step(self, action: np.ndarray, **kwargs: Any) -> Tuple[Any, float, bool, Dict[str, Any]]:
        if len(self._frame_buf) == 0:
            raise RuntimeError("FrameDiffOutcomeWrapper.reset() must be called before step().")

        next_obs, reward, done, info = self.env.step(action, **kwargs)
        # Render terminal post-step frame BEFORE any subsequent reset()
        next_frame = self._render_rgb()
        self._frame_buf.append(next_frame)

        _com_xy, upright = extract_torso_snapshot(self.env.physics)
        if len(self._frame_buf) <= self.frame_lag:
            # Neutral warmup until full 40 ms pair (buf[0], buf[-1]) exists
            prob = 0.5
            score = 0.0
            is_warmup = 1.0
        else:
            scorer = self._ensure_scorer()
            probs = score_rgb_pairs_framediff(
                scorer,
                self._frame_buf[0],
                self._frame_buf[-1],
                device="cpu",
                batch_size=1,
            )
            prob = float(probs[0])
            if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
                raise RuntimeError("FrameDiffScorer returned invalid probability {!r}.".format(prob))
            score = float(2.0 * prob - 1.0)
            is_warmup = 0.0

        info = dict(info)
        info["episode_uid"] = np.int64(self._episode_uid)
        info["episode_step"] = np.int64(self._step_idx)
        info["episode_terminated"] = np.bool_(done)
        info["torso_upright"] = np.float32(upright)
        info["action_sq_norm"] = np.float32(np.mean(np.square(action)))
        info["behavior_score"] = np.float32(score)
        info["behavior_prob"] = np.float32(prob)
        info["behavior_warmup"] = np.float32(is_warmup)
        self._step_idx += 1
        return next_obs, reward, done, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--bundle_root", type=Path, default=DEFAULT_BUNDLE_ROOT)
    parser.add_argument("--steps", type=int, default=DEFAULT_TRAIN_STEPS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    report = train_and_publish_framediff_bundle(
        source_dir=args.source_dir,
        bundle_root=args.bundle_root,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
