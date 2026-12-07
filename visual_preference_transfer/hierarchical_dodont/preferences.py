"""M2 Hierarchical Bradley-Terry Preference Experts & Validation Quantile Calibration.

Operates strictly on frozen shared-manifold latent sequences h = E(C(window)).
Trains per-phase scoring heads f_k(h_t) with window-averaged utility U_k(A),
optional global head, and optional binary Do/Don't head. Calibrates relative
utilities to bounded quantiles p_k in [0, 1] using fixed source-validation
reference distributions, and disables experts that fail validation criteria.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hierarchical_dodont.canonical import CanonicalNormalizer
from hierarchical_dodont.dataset import (
    IDX_TO_PHASE,
    PHASES,
    MotionWindow,
    OfflineDataset,
    PreferencePair,
)
from hierarchical_dodont.manifold import SharedSkillManifold


class HierarchicalPreferenceExperts(nn.Module):
    """Shared causal temporal backbone + per-phase BT heads + global & binary heads."""

    def __init__(
        self,
        latent_dim: int = 24,
        hidden_dim: int = 64,
        num_phases: int = len(PHASES),
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_phases = int(num_phases)

        self.conv = nn.Conv1d(self.latent_dim, self.hidden_dim, kernel_size=3)
        self.mlp = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.phase_heads = nn.Linear(self.hidden_dim, self.num_phases)
        self.global_head = nn.Linear(self.hidden_dim, 1)
        self.binary_head = nn.Linear(self.hidden_dim, 1)

    def config_dict(self) -> Dict[str, int]:
        return {
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "num_phases": self.num_phases,
        }

    def score_steps(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        # h: (B, T, D_h)
        x = h.transpose(1, 2)
        x = F.pad(x, (2, 0))  # causal kernel=3 left padding
        feat = self.conv(x).transpose(1, 2)
        feat = self.mlp(feat)
        return {
            "phase_scores": self.phase_heads(feat),  # (B, T, K)
            "global_score": self.global_head(feat).squeeze(-1),  # (B, T)
            "binary_logit": self.binary_head(feat).squeeze(-1),  # (B, T)
        }

    def window_utilities(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        step = self.score_steps(h)
        return {
            "phase_scores": step["phase_scores"].mean(dim=1),  # (B, K)
            "global_score": step["global_score"].mean(dim=1),  # (B,)
            "binary_logit": step["binary_logit"].mean(dim=1),  # (B,)
        }


class QuantileCalibrator:
    """Maps scalar BT utilities to relative quantiles p_k in [0, 1] via validation CDF."""

    def __init__(
        self,
        phase_refs: Optional[Dict[int, np.ndarray]] = None,
        global_ref: Optional[np.ndarray] = None,
    ) -> None:
        self.phase_refs: Dict[int, np.ndarray] = {}
        if phase_refs is not None:
            for k, arr in phase_refs.items():
                self.phase_refs[int(k)] = np.sort(
                    np.asarray(arr, dtype=np.float32).reshape(-1)
                )
        self.global_ref: Optional[np.ndarray] = (
            np.sort(np.asarray(global_ref, dtype=np.float32).reshape(-1))
            if global_ref is not None and len(global_ref) > 0
            else None
        )

    @staticmethod
    def _interp_cdf(value: float, sorted_ref: np.ndarray) -> float:
        n = sorted_ref.size
        if n == 0:
            return 0.5
        if n == 1:
            return 1.0 if value >= float(sorted_ref[0]) else 0.0
        quantiles = np.linspace(0.0, 1.0, n, dtype=np.float64)
        # np.interp handles duplicate knots monotonically when xp is non-decreasing
        val = float(np.interp(float(value), sorted_ref.astype(np.float64), quantiles))
        return float(np.clip(val, 0.0, 1.0))

    def has_phase(self, phase_idx: int) -> bool:
        ref = self.phase_refs.get(int(phase_idx))
        return ref is not None and ref.size > 0

    def has_global(self) -> bool:
        return self.global_ref is not None and self.global_ref.size > 0

    def calibrate(self, utility: float, phase_idx: int) -> float:
        ref = self.phase_refs.get(int(phase_idx))
        if ref is None or ref.size == 0:
            raise KeyError(
                "No calibration reference stored for phase_idx={}.".format(phase_idx)
            )
        return self._interp_cdf(utility, ref)

    def calibrate_global(self, utility: float) -> float:
        if self.global_ref is None or self.global_ref.size == 0:
            raise KeyError("No global calibration reference stored.")
        return self._interp_cdf(utility, self.global_ref)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "phase_refs": {int(k): v.copy() for k, v in self.phase_refs.items()},
            "global_ref": self.global_ref.copy() if self.global_ref is not None else None,
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "QuantileCalibrator":
        return cls(
            phase_refs=state.get("phase_refs", {}),
            global_ref=state.get("global_ref", None),
        )


def compute_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error on binary / soft-tie preference probabilities."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / float(p.size)) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


@torch.no_grad()
def encode_windows_frozen(
    manifold: SharedSkillManifold,
    windows: Sequence[MotionWindow],
    normalizer: CanonicalNormalizer,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    """Encode windows using frozen manifold without building autograd graphs."""
    manifold.eval()
    chunks: List[torch.Tensor] = []
    for start in range(0, len(windows), batch_size):
        chunk = windows[start : start + batch_size]
        feats = np.stack([normalizer.transform(w.feats, w.masks) for w in chunk], axis=0)
        masks = np.stack([w.masks for w in chunk], axis=0)
        f_t = torch.from_numpy(feats).float().to(device)
        m_t = torch.from_numpy(masks).float().to(device)
        chunks.append(manifold.encode(f_t, m_t)["h"].detach())
    return torch.cat(chunks, dim=0)


def _evaluate_bt_pairs(
    experts: HierarchicalPreferenceExperts,
    h_all: torch.Tensor,
    pairs: Sequence[PreferencePair],
) -> Dict[str, Any]:
    per_phase: Dict[str, Dict[str, Any]] = {}
    if not pairs:
        for pname in PHASES:
            per_phase[pname] = {
                "val_pairs": 0,
                "val_non_tie_pairs": 0,
                "val_acc": 0.0,
                "val_ece": 1.0,
                "val_bce": float("nan"),
            }
        return {"mean_val_bce": float("inf"), "per_phase": per_phase}

    with torch.no_grad():
        utils = experts.window_utilities(h_all)["phase_scores"]  # (N, K)

    total_bces: List[float] = []
    for k, pname in enumerate(PHASES):
        k_pairs = [p for p in pairs if p.phase_idx == k]
        if not k_pairs:
            per_phase[pname] = {
                "val_pairs": 0,
                "val_non_tie_pairs": 0,
                "val_acc": 0.0,
                "val_ece": 1.0,
                "val_bce": float("nan"),
            }
            continue
        ia = torch.tensor([p.idx_a for p in k_pairs], dtype=torch.long, device=h_all.device)
        ib = torch.tensor([p.idx_b for p in k_pairs], dtype=torch.long, device=h_all.device)
        y = torch.tensor([p.label for p in k_pairs], dtype=torch.float32, device=h_all.device)
        logits = utils[ia, k] - utils[ib, k]
        bce = float(F.binary_cross_entropy_with_logits(logits, y).item())
        probs = torch.sigmoid(logits).cpu().numpy()
        y_np = y.cpu().numpy()
        non_tie = y_np != 0.5
        if bool(non_tie.any()):
            preds = (probs[non_tie] >= 0.5).astype(np.float64)
            acc = float(np.mean(preds == y_np[non_tie]))
        else:
            acc = 0.0
        ece = compute_ece(probs, y_np)
        total_bces.append(bce)
        per_phase[pname] = {
            "val_pairs": len(k_pairs),
            "val_non_tie_pairs": int(non_tie.sum()),
            "val_acc": acc,
            "val_ece": ece,
            "val_bce": bce,
        }

    mean_bce = float(np.mean(total_bces)) if total_bces else float("inf")
    return {"mean_val_bce": mean_bce, "per_phase": per_phase}


def train_preference_experts(
    manifold: SharedSkillManifold,
    dataset: OfflineDataset,
    normalizer: CanonicalNormalizer,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 1e-4,
    hidden_dim: int = 64,
    min_val_pairs: int = 16,
    min_val_acc: float = 0.70,
    max_val_ece: float = 0.15,
    seed: int = 17,
    device: str = "cpu",
) -> Tuple[
    HierarchicalPreferenceExperts,
    QuantileCalibrator,
    Dict[str, bool],
    Dict[str, Any],
]:
    """Train M2 hierarchical BT preference experts on frozen h + calibrate on val_calib."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    dev = torch.device(device)

    # Strictly freeze manifold before encoding
    manifold.eval().requires_grad_(False)
    h_fit = encode_windows_frozen(manifold, dataset.fit_windows, normalizer, dev)
    h_val = encode_windows_frozen(manifold, dataset.val_windows, normalizer, dev)

    experts = HierarchicalPreferenceExperts(
        latent_dim=manifold.latent_dim,
        hidden_dim=hidden_dim,
        num_phases=len(PHASES),
    ).to(dev)
    optimizer = torch.optim.Adam(experts.parameters(), lr=lr)

    fit_pairs = dataset.fit_bt_pairs
    val_pairs = dataset.val_bt_pairs
    fit_bin = dataset.fit_binary_indices

    best_val_bce = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None

    for _epoch in range(1, epochs + 1):
        experts.train()
        if fit_pairs:
            perm = rng.permutation(len(fit_pairs))
            for start in range(0, len(fit_pairs), batch_size):
                batch_idx = perm[start : start + batch_size]
                batch = [fit_pairs[i] for i in batch_idx]
                ia = torch.tensor([p.idx_a for p in batch], dtype=torch.long, device=dev)
                ib = torch.tensor([p.idx_b for p in batch], dtype=torch.long, device=dev)
                ph = torch.tensor([p.phase_idx for p in batch], dtype=torch.long, device=dev)
                y = torch.tensor([p.label for p in batch], dtype=torch.float32, device=dev)

                out_a = experts.window_utilities(h_fit[ia])
                out_b = experts.window_utilities(h_fit[ib])
                ar = torch.arange(len(batch), device=dev)
                logits_phase = out_a["phase_scores"][ar, ph] - out_b["phase_scores"][ar, ph]
                logits_global = out_a["global_score"] - out_b["global_score"]

                loss_bt = F.binary_cross_entropy_with_logits(logits_phase, y)
                loss_global = F.binary_cross_entropy_with_logits(logits_global, y)
                loss = loss_bt + 0.25 * loss_global

                if fit_bin:
                    b_take = min(batch_size, len(fit_bin))
                    b_sel = rng.choice(len(fit_bin), size=b_take, replace=False)
                    bin_w = torch.tensor(
                        [fit_bin[i][0] for i in b_sel], dtype=torch.long, device=dev
                    )
                    bin_y = torch.tensor(
                        [fit_bin[i][1] for i in b_sel], dtype=torch.float32, device=dev
                    )
                    bin_logits = experts.window_utilities(h_fit[bin_w])["binary_logit"]
                    loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                        bin_logits, bin_y
                    )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(experts.parameters(), max_norm=5.0)
                optimizer.step()

        experts.eval()
        eval_res = _evaluate_bt_pairs(experts, h_val, val_pairs)
        if eval_res["mean_val_bce"] < best_val_bce:
            best_val_bce = eval_res["mean_val_bce"]
            best_state = {
                k: v.detach().cpu().clone() for k, v in experts.state_dict().items()
            }

    if best_state is not None:
        experts.load_state_dict(best_state)
    experts.eval().requires_grad_(False)

    final_eval = _evaluate_bt_pairs(experts, h_val, val_pairs)
    active_phases: Dict[str, bool] = {}
    for pname in PHASES:
        row = final_eval["per_phase"][pname]
        is_active = bool(
            row["val_pairs"] >= min_val_pairs
            and row["val_acc"] >= min_val_acc
            and row["val_ece"] <= max_val_ece
        )
        active_phases[pname] = is_active

    # Fit validation quantile calibration strictly on val_calib windows
    with torch.no_grad():
        val_utils = experts.window_utilities(h_val)
        val_phase_u = val_utils["phase_scores"].cpu().numpy()
        val_global_u = val_utils["global_score"].cpu().numpy()

    phase_refs: Dict[int, np.ndarray] = {}
    for k, pname in enumerate(PHASES):
        k_indices = [i for i, w in enumerate(dataset.val_windows) if w.phase_idx == k]
        if k_indices:
            phase_refs[k] = val_phase_u[k_indices, k]
    clean_val_indices = [i for i, w in enumerate(dataset.val_windows) if w.phase_idx >= 0]
    global_ref = val_global_u[clean_val_indices] if clean_val_indices else None

    calibrator = QuantileCalibrator(phase_refs=phase_refs, global_ref=global_ref)

    # Evaluate binary Do/Don't head if binary validation samples exist
    binary_acc = None
    if dataset.val_binary_indices:
        with torch.no_grad():
            bw = torch.tensor(
                [idx for idx, _ in dataset.val_binary_indices], dtype=torch.long, device=dev
            )
            by = np.asarray([lbl for _, lbl in dataset.val_binary_indices], dtype=np.float64)
            blogits = experts.window_utilities(h_val[bw])["binary_logit"].cpu().numpy()
            binary_acc = float(np.mean((blogits >= 0.0).astype(np.float64) == by))

    report = {
        "best_val_bce": best_val_bce,
        "active_phases": active_phases,
        "per_phase": final_eval["per_phase"],
        "binary_val_acc": binary_acc,
        "thresholds": {
            "min_val_pairs": min_val_pairs,
            "min_val_acc": min_val_acc,
            "max_val_ece": max_val_ece,
        },
    }
    return experts, calibrator, active_phases, report
