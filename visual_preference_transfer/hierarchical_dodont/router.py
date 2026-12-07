"""M5 Frozen Stage Classifier, Stateful FSM Router & Calibrated Hard/Soft OOD Support.

Maps frozen shared-manifold history windows h_{t-W+1:t} to phase probabilities,
runs a stateful finite state machine with minimum dwell time and confidence
hysteresis (plus explicit Unknown state), and computes calibrated hard/soft
support confidence c_t in [0, 1] so OOD or unsupported trajectories fall back
cleanly to pure METRA (w_t = 1.0).
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hierarchical_dodont.canonical import CanonicalNormalizer
from hierarchical_dodont.dataset import PHASES, UNKNOWN_IDX, OfflineDataset
from hierarchical_dodont.manifold import SharedSkillManifold
from hierarchical_dodont.preferences import encode_windows_frozen


class StageClassifier(nn.Module):
    """Frozen temperature-scaled stage classifier over manifold history windows."""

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
        self.net = nn.Sequential(
            nn.Linear(3 * self.latent_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.num_phases),
        )
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def config_dict(self) -> Dict[str, int]:
        return {
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "num_phases": self.num_phases,
        }

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, D_h)
        last = h[:, -1, :]
        mean = h.mean(dim=1)
        std = h.std(dim=1, unbiased=False)
        pooled = torch.cat([last, mean, std], dim=-1)
        return self.net(pooled)

    def predict_probs(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.forward(h)
        temp = torch.clamp(self.temperature, min=0.05, max=20.0)
        return F.softmax(logits / temp, dim=-1)


class SupportOODModel:
    """Diagonal whitened Mahalanobis support model with calibrated hard & soft thresholds."""

    def __init__(
        self,
        mean: np.ndarray,
        var: np.ndarray,
        d_soft: float,
        d_hard: float,
        tau_ood: float,
        min_mask_completeness: float = 0.85,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        self.var = np.maximum(np.asarray(var, dtype=np.float32).reshape(-1), 1e-4)
        self.d_soft = float(d_soft)
        self.d_hard = float(d_hard)
        self.tau_ood = float(max(tau_ood, 1e-3))
        self.min_mask_completeness = float(min_mask_completeness)

    def distance(self, h_last: np.ndarray) -> np.ndarray:
        arr = np.asarray(h_last, dtype=np.float64)
        diff_sq = ((arr - self.mean.astype(np.float64)) ** 2) / self.var.astype(
            np.float64
        )
        return np.sqrt(np.mean(diff_sq, axis=-1))

    def score(self, h_last: np.ndarray, mask_last: np.ndarray) -> Dict[str, Any]:
        d_val = float(self.distance(np.asarray(h_last, dtype=np.float64).reshape(-1)))
        mask_arr = np.asarray(mask_last, dtype=np.float64).reshape(-1)
        completeness = float(np.clip(np.mean(mask_arr), 0.0, 1.0)) if mask_arr.size else 0.0
        is_hard_ood = bool(
            (not np.isfinite(d_val))
            or (d_val > self.d_hard)
            or (completeness < self.min_mask_completeness)
        )
        if is_hard_ood:
            c_support = 0.0
        else:
            excess = max(0.0, d_val - self.d_soft)
            c_support = float(np.exp(-excess / self.tau_ood) * completeness)
        return {
            "d_mahal": d_val,
            "mask_completeness": completeness,
            "is_hard_ood": is_hard_ood,
            "c_support": float(np.clip(c_support, 0.0, 1.0)),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "d_soft": self.d_soft,
            "d_hard": self.d_hard,
            "tau_ood": self.tau_ood,
            "min_mask_completeness": self.min_mask_completeness,
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "SupportOODModel":
        return cls(
            mean=state["mean"],
            var=state["var"],
            d_soft=state["d_soft"],
            d_hard=state["d_hard"],
            tau_ood=state["tau_ood"],
            min_mask_completeness=state.get("min_mask_completeness", 0.85),
        )


@dataclass(frozen=True)
class FSMConfig:
    min_dwell_steps: int = 5
    enter_thresh: float = 0.55
    exit_thresh: float = 0.35
    unknown_margin_min: float = 0.10

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FSMConfig":
        return cls(**dict(data))


@dataclass(frozen=True)
class FSMState:
    current_phase: int = UNKNOWN_IDX
    dwell_count: int = 0


class StatefulPhaseFSM:
    """Finite state machine with minimum dwell time, hysteresis, and Unknown state."""

    def __init__(self, config: FSMConfig) -> None:
        self.config = config

    def step(
        self,
        probs: np.ndarray,
        is_hard_ood: bool,
        state: FSMState,
    ) -> Tuple[FSMState, Dict[str, Any]]:
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        if p.size == 0 or is_hard_ood or not np.isfinite(p).all():
            new_state = FSMState(current_phase=UNKNOWN_IDX, dwell_count=0)
            return new_state, {
                "phase_idx": UNKNOWN_IDX,
                "is_unknown": True,
                "margin_conf": 0.0,
                "top1_prob": 0.0,
                "margin": 0.0,
            }

        order = np.argsort(p)[::-1]
        top1 = int(order[0])
        top1_prob = float(p[top1])
        top2_prob = float(p[order[1]]) if p.size > 1 else 0.0
        margin = max(0.0, top1_prob - top2_prob)
        can_enter = bool(
            top1_prob >= self.config.enter_thresh
            and margin >= self.config.unknown_margin_min
        )

        cur = state.current_phase
        if cur == UNKNOWN_IDX:
            if can_enter:
                new_state = FSMState(current_phase=top1, dwell_count=1)
            else:
                new_state = FSMState(current_phase=UNKNOWN_IDX, dwell_count=0)
        else:
            cur_prob = float(p[cur])
            if cur_prob < self.config.exit_thresh:
                if can_enter:
                    new_state = FSMState(current_phase=top1, dwell_count=1)
                else:
                    new_state = FSMState(current_phase=UNKNOWN_IDX, dwell_count=0)
            elif (
                top1 != cur
                and state.dwell_count >= self.config.min_dwell_steps
                and can_enter
            ):
                new_state = FSMState(current_phase=top1, dwell_count=1)
            else:
                new_state = FSMState(current_phase=cur, dwell_count=state.dwell_count + 1)

        is_unknown = new_state.current_phase == UNKNOWN_IDX
        if is_unknown:
            margin_conf = 0.0
        else:
            denom = max(self.config.enter_thresh, 1e-6)
            margin_conf = float(np.clip(margin / denom, 0.0, 1.0))
        return new_state, {
            "phase_idx": new_state.current_phase,
            "is_unknown": is_unknown,
            "margin_conf": margin_conf,
            "top1_prob": top1_prob,
            "margin": margin,
        }


def _fit_temperature(
    classifier: StageClassifier,
    h_val: torch.Tensor,
    y_val: torch.Tensor,
) -> float:
    """Grid + LBFGS-free deterministic temperature scaling on val_calib NLL."""
    classifier.eval()
    with torch.no_grad():
        logits = classifier(h_val)
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.25, 5.0, 96):
        nll = float(F.cross_entropy(logits / float(t), y_val).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    classifier.temperature.fill_(best_t)
    return best_t


def train_router_and_ood(
    manifold: SharedSkillManifold,
    dataset: OfflineDataset,
    normalizer: CanonicalNormalizer,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    hidden_dim: int = 64,
    fsm_config: Optional[FSMConfig] = None,
    min_mask_completeness: float = 0.85,
    seed: int = 17,
    device: str = "cpu",
) -> Tuple[StageClassifier, SupportOODModel, FSMConfig, Dict[str, Any]]:
    """Train M5 frozen stage classifier + temperature scaling + calibrated OOD support."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    dev = torch.device(device)
    cfg = fsm_config or FSMConfig()

    manifold.eval().requires_grad_(False)
    h_fit_all = encode_windows_frozen(manifold, dataset.fit_windows, normalizer, dev)
    h_val_all = encode_windows_frozen(manifold, dataset.val_windows, normalizer, dev)

    fit_clean_idx = [i for i, w in enumerate(dataset.fit_windows) if w.phase_idx >= 0]
    val_clean_idx = [i for i, w in enumerate(dataset.val_windows) if w.phase_idx >= 0]
    if not fit_clean_idx or not val_clean_idx:
        raise RuntimeError("No clean phase-labeled windows available to train router.")

    h_fit = h_fit_all[fit_clean_idx]
    y_fit = torch.tensor(
        [dataset.fit_windows[i].phase_idx for i in fit_clean_idx],
        dtype=torch.long,
        device=dev,
    )
    h_val = h_val_all[val_clean_idx]
    y_val = torch.tensor(
        [dataset.val_windows[i].phase_idx for i in val_clean_idx],
        dtype=torch.long,
        device=dev,
    )

    # Inverse-frequency class weights for balanced stage learning
    class_counts = np.bincount(y_fit.cpu().numpy(), minlength=len(PHASES)).astype(
        np.float64
    )
    weights = np.where(
        class_counts > 0,
        len(fit_clean_idx) / (np.maximum(class_counts, 1.0) * max(1, int((class_counts > 0).sum()))),
        0.0,
    )
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=dev)

    classifier = StageClassifier(
        latent_dim=manifold.latent_dim,
        hidden_dim=hidden_dim,
        num_phases=len(PHASES),
    ).to(dev)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    num_fit = h_fit.shape[0]
    for _epoch in range(1, epochs + 1):
        classifier.train()
        perm = rng.permutation(num_fit)
        for start in range(0, num_fit, batch_size):
            bidx = perm[start : start + batch_size]
            logits = classifier(h_fit[bidx])
            loss = F.cross_entropy(logits, y_fit[bidx], weight=weight_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        classifier.eval()
        with torch.no_grad():
            val_loss = float(F.cross_entropy(classifier(h_val), y_val).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                k: v.detach().cpu().clone() for k, v in classifier.state_dict().items()
            }

    if best_state is not None:
        classifier.load_state_dict(best_state)
    fitted_temp = _fit_temperature(classifier, h_val, y_val)
    classifier.eval().requires_grad_(False)

    with torch.no_grad():
        val_probs = classifier.predict_probs(h_val)
        val_preds = val_probs.argmax(dim=-1)
        val_acc = float((val_preds == y_val).float().mean().item())

    # Fit diagonal support OOD model on clean fit last-step embeddings, calibrate on clean val
    fit_h_last = h_fit[:, -1, :].cpu().numpy()
    val_h_last = h_val[:, -1, :].cpu().numpy()
    mean = fit_h_last.mean(axis=0)
    var = np.maximum(fit_h_last.var(axis=0), 1e-4)

    temp_ood = SupportOODModel(
        mean=mean,
        var=var,
        d_soft=1.0,
        d_hard=2.0,
        tau_ood=1.0,
        min_mask_completeness=min_mask_completeness,
    )
    val_dists = temp_ood.distance(val_h_last)
    d_soft = float(np.percentile(val_dists, 90))
    d_p99 = float(np.percentile(val_dists, 99))
    d_hard = float(max(1.25 * d_p99, d_soft + 1.0))
    tau_ood = float(max(d_hard - d_soft, 0.5))

    ood_model = SupportOODModel(
        mean=mean,
        var=var,
        d_soft=d_soft,
        d_hard=d_hard,
        tau_ood=tau_ood,
        min_mask_completeness=min_mask_completeness,
    )
    val_hard_ood_rate = float(np.mean(val_dists > d_hard))

    report = {
        "best_val_ce": best_val_loss,
        "fitted_temperature": fitted_temp,
        "val_phase_acc": val_acc,
        "ood_d_soft": d_soft,
        "ood_d_hard": d_hard,
        "ood_tau": tau_ood,
        "val_hard_ood_rate": val_hard_ood_rate,
        "fsm_config": cfg.to_dict(),
    }
    return classifier, ood_model, cfg, report
