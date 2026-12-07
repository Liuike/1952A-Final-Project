"""M3 Shared Skill Manifold E(C(window)) -> h.

Implements a strictly causal dilated 1D TCN encoder mapping canonical feature
windows into a 24-dim shared semantic latent space partitioned into:
  - Periodic FLD-style channels (3 oscillators x [sin_phi, cos_phi, amp, freq] = 12d)
  - Non-periodic semantic/progress channels (12d, with channel 0 as sigmoid progress u_t)
Trained with L_E = L_rec + alpha * L_align + beta * L_temporal + gamma * L_structure,
applying L_align strictly to reliably paired cross-embodiment source windows.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hierarchical_dodont.canonical import CANONICAL_DIM, CanonicalNormalizer
from hierarchical_dodont.dataset import (
    EXPECTED_DT_CTRL,
    PHASE_TO_IDX,
    MotionWindow,
    OfflineDataset,
)


class CausalConv1dBlock(nn.Module):
    """Strictly causal 1D convolution block with left-only padding and residual path."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.norm = nn.LayerNorm(out_channels)
        self.skip = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        padded = F.pad(x, (self.pad, 0))
        out = self.conv(padded)
        out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        out = F.relu(out)
        return out + self.skip(x)


class SharedSkillManifold(nn.Module):
    """Causal TCN shared semantic manifold with periodic + non-periodic latent blocks."""

    def __init__(
        self,
        input_dim: int = CANONICAL_DIM,
        hidden_dim: int = 64,
        n_oscillators: int = 3,
        non_periodic_dim: int = 12,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_oscillators = int(n_oscillators)
        self.non_periodic_dim = int(non_periodic_dim)
        self.latent_dim = 4 * self.n_oscillators + self.non_periodic_dim

        self.encoder_blocks = nn.Sequential(
            CausalConv1dBlock(2 * self.input_dim, self.hidden_dim, kernel_size=3, dilation=1),
            CausalConv1dBlock(self.hidden_dim, self.hidden_dim, kernel_size=3, dilation=2),
            CausalConv1dBlock(self.hidden_dim, self.hidden_dim, kernel_size=3, dilation=4),
        )
        self.periodic_head = nn.Linear(self.hidden_dim, 4 * self.n_oscillators)
        self.non_periodic_head = nn.Linear(self.hidden_dim, self.non_periodic_dim)

        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.input_dim),
        )

    def config_dict(self) -> Dict[str, int]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "n_oscillators": self.n_oscillators,
            "non_periodic_dim": self.non_periodic_dim,
        }

    def encode(
        self,
        feats: torch.Tensor,
        masks: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # feats, masks: (B, T, D)
        x = torch.cat([feats, masks], dim=-1).transpose(1, 2)  # (B, 2D, T)
        enc = self.encoder_blocks(x).transpose(1, 2)  # (B, T, H)

        raw_p = self.periodic_head(enc).view(
            enc.shape[0], enc.shape[1], self.n_oscillators, 4
        )
        sc_norm = F.normalize(raw_p[..., :2], p=2, dim=-1, eps=1e-6)
        sin_phi = sc_norm[..., 0]
        cos_phi = sc_norm[..., 1]
        amp = F.softplus(raw_p[..., 2])
        freq = torch.clamp(F.softplus(raw_p[..., 3]) * 1.5 + 0.1, max=8.0)

        periodic_flat = torch.stack([sin_phi, cos_phi, amp, freq], dim=-1).reshape(
            enc.shape[0], enc.shape[1], 4 * self.n_oscillators
        )

        raw_np = self.non_periodic_head(enc)
        progress = torch.sigmoid(raw_np[..., 0])
        non_periodic = torch.cat([progress.unsqueeze(-1), raw_np[..., 1:]], dim=-1)
        h = torch.cat([periodic_flat, non_periodic], dim=-1)

        return {
            "h": h,
            "periodic_sin": sin_phi,
            "periodic_cos": cos_phi,
            "periodic_amp": amp,
            "periodic_freq": freq,
            "progress": progress,
        }

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return self.decoder(h)


def _symmetric_infonce(
    za: torch.Tensor,
    zb: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    if za.shape[0] < 2:
        return torch.tensor(0.0, device=za.device, dtype=za.dtype)
    na = F.normalize(za, p=2, dim=-1, eps=1e-6)
    nb = F.normalize(zb, p=2, dim=-1, eps=1e-6)
    logits = (na @ nb.transpose(0, 1)) / temperature
    labels = torch.arange(za.shape[0], device=za.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels)
    )


def compute_manifold_loss(
    model: SharedSkillManifold,
    feats: torch.Tensor,
    masks: torch.Tensor,
    phase_ids: torch.Tensor,
    paired_a: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    paired_b: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    alpha: float = 0.5,
    beta: float = 0.1,
    gamma: float = 0.2,
    dt: float = EXPECTED_DT_CTRL,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute L_E = L_rec + alpha * L_align + beta * L_temporal + gamma * L_structure."""
    enc = model.encode(feats, masks)
    h = enc["h"]
    recon = model.decode(h)

    # 1. Masked reconstruction loss
    mask_denom = torch.clamp(masks.sum(), min=1.0)
    l_rec = (((recon - feats) ** 2) * masks).sum() / mask_denom

    # 2. Cross-embodiment alignment ONLY on reliably paired source sequences
    if paired_a is not None and paired_b is not None and paired_a[0].shape[0] > 0:
        ha = model.encode(paired_a[0], paired_a[1])["h"]
        hb = model.encode(paired_b[0], paired_b[1])["h"]
        l_dist = F.mse_loss(ha, hb)
        l_nce = _symmetric_infonce(ha.mean(dim=1), hb.mean(dim=1), temperature=0.15)
        l_align = l_dist + 0.25 * l_nce
    else:
        l_align = torch.tensor(0.0, device=feats.device, dtype=feats.dtype)

    # 3. Temporal continuity (lower weight on startup/transition/stop boundaries)
    diffs = ((h[:, 1:, :] - h[:, :-1, :]) ** 2).mean(dim=(1, 2))
    boundary_phases = (
        (phase_ids == PHASE_TO_IDX["startup"])
        | (phase_ids == PHASE_TO_IDX["transition"])
        | (phase_ids == PHASE_TO_IDX["stop"])
    )
    temp_weights = torch.where(
        boundary_phases,
        torch.full_like(diffs, 0.25),
        torch.ones_like(diffs),
    )
    l_temporal = (diffs * temp_weights).mean()

    # 4. Structure loss: periodic phase advance on steady, ordered progress on directional
    steady_mask = phase_ids == PHASE_TO_IDX["steady"]
    if bool(steady_mask.any()):
        s_t = enc["periodic_sin"][steady_mask, :-1]
        c_t = enc["periodic_cos"][steady_mask, :-1]
        f_t = enc["periodic_freq"][steady_mask, :-1]
        dphi = 2.0 * math.pi * f_t * dt
        pred_s = s_t * torch.cos(dphi) + c_t * torch.sin(dphi)
        pred_c = c_t * torch.cos(dphi) - s_t * torch.sin(dphi)
        s_next = enc["periodic_sin"][steady_mask, 1:]
        c_next = enc["periodic_cos"][steady_mask, 1:]
        l_periodic = F.mse_loss(pred_s, s_next) + F.mse_loss(pred_c, c_next)
    else:
        l_periodic = torch.tensor(0.0, device=feats.device, dtype=feats.dtype)

    if bool(boundary_phases.any()):
        T = feats.shape[1]
        target_prog = torch.linspace(0.0, 1.0, T, device=feats.device, dtype=feats.dtype)
        pred_prog = enc["progress"][boundary_phases]
        l_progress = F.mse_loss(pred_prog, target_prog.unsqueeze(0).expand_as(pred_prog))
    else:
        l_progress = torch.tensor(0.0, device=feats.device, dtype=feats.dtype)

    l_structure = l_periodic + l_progress
    total = l_rec + alpha * l_align + beta * l_temporal + gamma * l_structure

    metrics = {
        "total": float(total.detach().item()),
        "rec": float(l_rec.detach().item()),
        "align": float(l_align.detach().item()),
        "temporal": float(l_temporal.detach().item()),
        "structure": float(l_structure.detach().item()),
        "periodic": float(l_periodic.detach().item()),
        "progress": float(l_progress.detach().item()),
    }
    return total, metrics


def _windows_to_tensors(
    windows: Sequence[MotionWindow],
    normalizer: CanonicalNormalizer,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    feats = np.stack([normalizer.transform(w.feats, w.masks) for w in windows], axis=0)
    masks = np.stack([w.masks for w in windows], axis=0)
    phases = np.asarray([w.phase_idx for w in windows], dtype=np.int64)
    return (
        torch.from_numpy(feats).float().to(device),
        torch.from_numpy(masks).float().to(device),
        torch.from_numpy(phases).long().to(device),
    )


def train_shared_manifold(
    dataset: OfflineDataset,
    normalizer: CanonicalNormalizer,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    alpha: float = 0.5,
    beta: float = 0.1,
    gamma: float = 0.2,
    hidden_dim: int = 64,
    n_oscillators: int = 3,
    non_periodic_dim: int = 12,
    seed: int = 17,
    device: str = "cpu",
) -> Tuple[SharedSkillManifold, Dict[str, Any]]:
    """Train M3 shared skill manifold on source-fit split with source-val early stopping."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    dev = torch.device(device)

    model = SharedSkillManifold(
        input_dim=CANONICAL_DIM,
        hidden_dim=hidden_dim,
        n_oscillators=n_oscillators,
        non_periodic_dim=non_periodic_dim,
    ).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    fit_feats, fit_masks, fit_phases = _windows_to_tensors(
        dataset.fit_windows, normalizer, dev
    )
    val_feats, val_masks, val_phases = _windows_to_tensors(
        dataset.val_windows, normalizer, dev
    )

    fit_pairs = np.asarray(dataset.fit_paired_indices, dtype=np.int64)
    val_pairs = np.asarray(dataset.val_paired_indices, dtype=np.int64)
    dt = dataset.phase_config.dt

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []

    num_fit = fit_feats.shape[0]
    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(num_fit)
        epoch_losses: List[float] = []
        for start in range(0, num_fit, batch_size):
            bidx = perm[start : start + batch_size]
            b_feats = fit_feats[bidx]
            b_masks = fit_masks[bidx]
            b_phases = fit_phases[bidx]

            paired_a = None
            paired_b = None
            if fit_pairs.shape[0] > 0:
                p_take = min(batch_size, fit_pairs.shape[0])
                pidx = rng.choice(fit_pairs.shape[0], size=p_take, replace=False)
                ia = fit_pairs[pidx, 0]
                ib = fit_pairs[pidx, 1]
                paired_a = (fit_feats[ia], fit_masks[ia])
                paired_b = (fit_feats[ib], fit_masks[ib])

            optimizer.zero_grad()
            loss, _ = compute_manifold_loss(
                model,
                b_feats,
                b_masks,
                b_phases,
                paired_a=paired_a,
                paired_b=paired_b,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                dt=dt,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().item()))

        model.eval()
        with torch.no_grad():
            v_pa = (
                (val_feats[val_pairs[:, 0]], val_masks[val_pairs[:, 0]])
                if val_pairs.shape[0] > 0
                else None
            )
            v_pb = (
                (val_feats[val_pairs[:, 1]], val_masks[val_pairs[:, 1]])
                if val_pairs.shape[0] > 0
                else None
            )
            _, val_metrics = compute_manifold_loss(
                model,
                val_feats,
                val_masks,
                val_phases,
                paired_a=v_pa,
                paired_b=v_pb,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                dt=dt,
            )
        train_mean = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        row = {"epoch": float(epoch), "train_total": train_mean}
        for k, v in val_metrics.items():
            row["val_" + k] = v
        history.append(row)

        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().requires_grad_(False)

    report = {
        "epochs": epochs,
        "initial_train_loss": history[0]["train_total"] if history else 0.0,
        "final_train_loss": history[-1]["train_total"] if history else 0.0,
        "initial_val_loss": history[0]["val_total"] if history else 0.0,
        "best_val_loss": best_val_loss,
        "final_val_metrics": history[-1] if history else {},
    }
    return model, report
