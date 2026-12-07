"""PyTorch 2.0.1-compatible bridge for loading the frozen DoDont RGB-pair scorer."""

from hashlib import sha256
import io
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hierarchical_dodont.knowledge_package import PackageIntegrityError


IMAGE_SIZE = 84


def resize_frames(frames: torch.Tensor) -> torch.Tensor:
    if frames.shape[-2:] == (IMAGE_SIZE, IMAGE_SIZE):
        return frames
    return (
        F.interpolate(
            frames.float(),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        .round()
        .to(torch.uint8)
    )


class DoDontScorer(nn.Module):
    """Exact architecture matching dodont-quadruped/train_scorer.py (PyTorch 2.0.1+)."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(6, 16, 3, stride=2, padding=1),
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

    def pair_logits(self, pairs: torch.Tensor) -> torch.Tensor:
        normalized = pairs.float().mul(1.0 / 255.0).sub(0.5)
        features = self.backbone(normalized)
        return 2.0 * self.head(features).squeeze(-1)

    def forward(self, current: torch.Tensor, following: torch.Tensor) -> torch.Tensor:
        if (
            current.shape != following.shape
            or current.ndim != 4
            or current.shape[1] != 3
            or current.dtype != torch.uint8
            or following.dtype != torch.uint8
        ):
            raise ValueError(
                "Expected equally shaped uint8 RGB batches (N x 3 x H x W)."
            )
        pairs = resize_frames(torch.cat((current, following), dim=1))
        return self.pair_logits(pairs).sigmoid()


def load_dodont_scorer(
    checkpoint_path: Path,
    expected_sha256: Optional[str] = None,
    device: str = "cpu",
) -> Tuple[DoDontScorer, str]:
    """Read raw bytes once, verify optional SHA-256, and load frozen DoDontScorer from buffer."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError("DoDont scorer checkpoint not found: {}".format(ckpt_path))
    raw_bytes = ckpt_path.read_bytes()
    actual_sha256 = sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
        raise PackageIntegrityError(
            "DoDont scorer SHA-256 mismatch: expected {}, got {}.".format(
                expected_sha256, actual_sha256
            )
        )
    ckpt = torch.load(io.BytesIO(raw_bytes), map_location="cpu")
    if ckpt.get("format_version") != 1:
        raise ValueError(
            "Unsupported DoDont scorer format_version: {!r}".format(
                ckpt.get("format_version")
            )
        )
    model = DoDontScorer().to(torch.device(device))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().requires_grad_(False)
    return model, actual_sha256


@torch.inference_mode()
def score_rgb_pairs(
    scorer: DoDontScorer,
    rgb_prev_nhwc: np.ndarray,
    rgb_next_nhwc: np.ndarray,
    device: str = "cpu",
    batch_size: int = 128,
) -> np.ndarray:
    """Score NHWC uint8 frame pairs with frozen DoDontScorer -> float32 probs in [0, 1]."""
    prev_arr = np.asarray(rgb_prev_nhwc, dtype=np.uint8)
    next_arr = np.asarray(rgb_next_nhwc, dtype=np.uint8)
    if prev_arr.ndim == 3:
        prev_arr = prev_arr[None]
        next_arr = next_arr[None]
    if prev_arr.shape != next_arr.shape or prev_arr.ndim != 4 or prev_arr.shape[-1] != 3:
        raise ValueError(
            "Expected NHWC uint8 RGB arrays with matching shape, got {} and {}.".format(
                prev_arr.shape, next_arr.shape
            )
        )
    dev = torch.device(device)
    out = []
    for start in range(0, prev_arr.shape[0], batch_size):
        p = torch.from_numpy(
            np.ascontiguousarray(prev_arr[start : start + batch_size].transpose(0, 3, 1, 2))
        ).to(dev)
        n = torch.from_numpy(
            np.ascontiguousarray(next_arr[start : start + batch_size].transpose(0, 3, 1, 2))
        ).to(dev)
        out.append(scorer(p, n).detach().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)
