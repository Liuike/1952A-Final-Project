"""Single-File Frozen Knowledge Package with Pre-Deserialization SHA-256 Verification.

Binds ALL inference-affecting state (canonical schema, phase rule config,
normalizer, manifold E, hierarchical BT experts, active-phase mask, quantile
calibration references, stage classifier + temperature, FSM config, OOD support
stats, and provenance) into a single immutable checkpoint file verified via raw
byte SHA-256 BEFORE torch.load().
"""

from hashlib import sha256
import io
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from hierarchical_dodont.canonical import (
    CANONICAL_DIM,
    CANONICAL_SCHEMA_VERSION,
    CanonicalNormalizer,
)
from hierarchical_dodont.dataset import IDX_TO_PHASE, PHASES, PhaseRuleConfig
from hierarchical_dodont.manifold import SharedSkillManifold
from hierarchical_dodont.preferences import (
    HierarchicalPreferenceExperts,
    QuantileCalibrator,
)
from hierarchical_dodont.router import (
    FSMConfig,
    FSMState,
    StageClassifier,
    StatefulPhaseFSM,
    SupportOODModel,
)


PACKAGE_FORMAT_VERSION = 1


class PackageIntegrityError(RuntimeError):
    """Raised when a frozen knowledge package fails SHA-256 pinning or integrity checks."""


def compute_file_sha256(path: Path) -> str:
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError("Knowledge package file not found: {}".format(fpath))
    return sha256(fpath.read_bytes()).hexdigest()


class FrozenKnowledgePackage:
    """Immutable offline knowledge package reused across unseen target embodiments."""

    def __init__(
        self,
        *,
        canonical_schema_version: str,
        phase_rule_config: PhaseRuleConfig,
        normalizer: CanonicalNormalizer,
        manifold: SharedSkillManifold,
        experts: HierarchicalPreferenceExperts,
        calibrator: QuantileCalibrator,
        active_phases: Dict[str, bool],
        stage_classifier: StageClassifier,
        ood_model: SupportOODModel,
        fsm_config: FSMConfig,
        provenance: Dict[str, Any],
        package_sha256: str = "",
        device: str = "cpu",
    ) -> None:
        if canonical_schema_version != CANONICAL_SCHEMA_VERSION:
            raise PackageIntegrityError(
                "Unsupported canonical schema {!r}; expected {!r}.".format(
                    canonical_schema_version, CANONICAL_SCHEMA_VERSION
                )
            )
        self.canonical_schema_version = canonical_schema_version
        self.phase_rule_config = phase_rule_config
        self.normalizer = normalizer
        self.device = torch.device(device)
        self.manifold = manifold.to(self.device).eval().requires_grad_(False)
        self.experts = experts.to(self.device).eval().requires_grad_(False)
        self.calibrator = calibrator
        self.active_phases = {p: bool(active_phases.get(p, False)) for p in PHASES}
        self.stage_classifier = (
            stage_classifier.to(self.device).eval().requires_grad_(False)
        )
        self.ood_model = ood_model
        self.fsm_config = fsm_config
        self.fsm = StatefulPhaseFSM(self.fsm_config)
        self.provenance = dict(provenance)
        self.package_sha256 = str(package_sha256)
        self.verify_frozen()

    def verify_frozen(self) -> None:
        """Assert every neural module in the package is strictly frozen and in eval mode."""
        for name, mod in (
            ("manifold", self.manifold),
            ("experts", self.experts),
            ("stage_classifier", self.stage_classifier),
        ):
            if mod.training:
                raise PackageIntegrityError(
                    "Frozen module {!r} is in train() mode.".format(name)
                )
            for pname, param in mod.named_parameters():
                if param.requires_grad:
                    raise PackageIntegrityError(
                        "Frozen parameter '{}.{}' has requires_grad=True.".format(
                            name, pname
                        )
                    )

    @property
    def active_phase_indices(self) -> Tuple[int, ...]:
        return tuple(
            i for i, pname in enumerate(PHASES) if self.active_phases.get(pname, False)
        )

    @torch.inference_mode()
    def compute_step_guidance(
        self,
        window_feats: np.ndarray,
        window_masks: np.ndarray,
        fsm_state: FSMState,
        eta: float = 1.0,
        beta_global: float = 0.0,
    ) -> Tuple[FSMState, Dict[str, Any]]:
        """Evaluate frozen (E -> OOD/Router FSM -> Calibrated Experts) on one causal window.

        Hard-fallback precedence (enforced BEFORE any expert or global blend):
        If hard OOD, FSM state is Unknown, or routed phase has an inactive expert,
        sets is_fallback=True, confidence=0.0, p_mix=0.0, weight=1.0 cleanly
        recovering pure METRA without global-expert leakage.
        """
        feats_arr = np.asarray(window_feats, dtype=np.float32)
        masks_arr = np.asarray(window_masks, dtype=np.float32)
        if feats_arr.ndim != 2 or feats_arr.shape[1] != CANONICAL_DIM:
            raise ValueError(
                "Expected window_feats shape (W, {}), got {}.".format(
                    CANONICAL_DIM, feats_arr.shape
                )
            )
        if masks_arr.shape != feats_arr.shape:
            raise ValueError(
                "window_masks shape {} != window_feats shape {}.".format(
                    masks_arr.shape, feats_arr.shape
                )
            )

        normed = self.normalizer.transform(feats_arr, masks_arr)
        f_t = torch.from_numpy(normed).unsqueeze(0).to(self.device)
        m_t = torch.from_numpy(masks_arr).unsqueeze(0).to(self.device)

        h = self.manifold.encode(f_t, m_t)["h"]  # (1, W, D_h)
        h_last_np = h[0, -1].detach().cpu().numpy()
        ood_info = self.ood_model.score(h_last_np, masks_arr[-1])

        probs_t = self.stage_classifier.predict_probs(h)[0]
        probs_np = probs_t.detach().cpu().numpy().astype(np.float32)

        new_state, fsm_info = self.fsm.step(
            probs_np, bool(ood_info["is_hard_ood"]), fsm_state
        )
        phase_idx = int(fsm_info["phase_idx"])
        is_unknown = bool(fsm_info["is_unknown"])
        is_hard_ood = bool(ood_info["is_hard_ood"])

        routed_active = (
            (not is_unknown)
            and (phase_idx in IDX_TO_PHASE)
            and self.active_phases.get(IDX_TO_PHASE[phase_idx], False)
            and self.calibrator.has_phase(phase_idx)
        )

        # Strict hard-fallback precedence BEFORE any expert or global blend
        if is_hard_ood or is_unknown or (not routed_active):
            return new_state, {
                "weight": 1.0,
                "confidence": 0.0,
                "p_mix": 0.0,
                "phase_idx": phase_idx,
                "probs": probs_np,
                "is_fallback": True,
                "is_hard_ood": is_hard_ood,
                "is_unknown": is_unknown,
                "routed_inactive": (not is_unknown) and (not routed_active),
                "d_mahal": float(ood_info["d_mahal"]),
                "mask_completeness": float(ood_info["mask_completeness"]),
            }

        c_t = float(
            np.clip(
                float(ood_info["c_support"]) * float(fsm_info["margin_conf"]),
                0.0,
                1.0,
            )
        )
        utils = self.experts.window_utilities(h)
        phase_u = utils["phase_scores"][0].detach().cpu().numpy()
        global_u = float(utils["global_score"][0].detach().cpu().item())

        active_idxs = [
            k for k in self.active_phase_indices if self.calibrator.has_phase(k)
        ]
        active_weights = np.asarray([float(probs_np[k]) for k in active_idxs], dtype=np.float64)
        w_sum = float(active_weights.sum())
        if w_sum <= 1e-8:
            # Fallback to indicator on routed active phase
            active_weights = np.asarray(
                [1.0 if k == phase_idx else 0.0 for k in active_idxs], dtype=np.float64
            )
        else:
            active_weights /= w_sum

        p_local = 0.0
        for weight_k, k in zip(active_weights, active_idxs):
            p_k = self.calibrator.calibrate(float(phase_u[k]), k)
            p_local += float(weight_k) * p_k

        if beta_global > 0.0 and self.calibrator.has_global():
            p_global = self.calibrator.calibrate_global(global_u)
            p_mix = (1.0 - float(beta_global)) * p_local + float(beta_global) * p_global
        else:
            p_mix = p_local

        p_mix = float(np.clip(p_mix, 0.0, 1.0))
        w_t = float(1.0 + float(eta) * c_t * p_mix)

        return new_state, {
            "weight": w_t,
            "confidence": c_t,
            "p_mix": p_mix,
            "phase_idx": phase_idx,
            "probs": probs_np,
            "is_fallback": False,
            "is_hard_ood": False,
            "is_unknown": False,
            "routed_inactive": False,
            "d_mahal": float(ood_info["d_mahal"]),
            "mask_completeness": float(ood_info["mask_completeness"]),
        }


def save_knowledge_package(package: FrozenKnowledgePackage, path: Path) -> str:
    """Atomically write single-file frozen knowledge package and return its SHA-256."""
    package.verify_frozen()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    payload = {
        "format_version": PACKAGE_FORMAT_VERSION,
        "canonical_schema_version": package.canonical_schema_version,
        "phase_rule_config": package.phase_rule_config.to_dict(),
        "normalizer": package.normalizer.state_dict(),
        "manifold_config": package.manifold.config_dict(),
        "manifold_state_dict": {
            k: v.detach().cpu() for k, v in package.manifold.state_dict().items()
        },
        "experts_config": package.experts.config_dict(),
        "experts_state_dict": {
            k: v.detach().cpu() for k, v in package.experts.state_dict().items()
        },
        "calibrator": package.calibrator.state_dict(),
        "active_phases": dict(package.active_phases),
        "stage_classifier_config": package.stage_classifier.config_dict(),
        "stage_classifier_state_dict": {
            k: v.detach().cpu() for k, v in package.stage_classifier.state_dict().items()
        },
        "ood_model": package.ood_model.state_dict(),
        "fsm_config": package.fsm_config.to_dict(),
        "provenance": dict(package.provenance),
    }

    torch.save(payload, str(tmp_path))
    tmp_path.replace(target)
    digest = compute_file_sha256(target)
    package.package_sha256 = digest

    meta = {
        "format_version": PACKAGE_FORMAT_VERSION,
        "package_file": target.name,
        "package_sha256": digest,
        "canonical_schema_version": package.canonical_schema_version,
        "phase_rule_version": package.phase_rule_config.rule_version,
        "active_phases": dict(package.active_phases),
        "provenance": dict(package.provenance),
    }
    meta_path = target.with_suffix(".meta.json")
    meta_tmp = target.with_suffix(".meta.json.tmp")
    meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    meta_tmp.replace(meta_path)
    return digest


def load_knowledge_package(
    path: Path,
    expected_sha256: Optional[str] = None,
    allow_unpinned: bool = False,
    device: str = "cpu",
) -> FrozenKnowledgePackage:
    """Read raw bytes ONCE, verify SHA-256 BEFORE deserialization, and load from that buffer."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError("Knowledge package file not found: {}".format(target))
    raw_bytes = target.read_bytes()
    actual_sha256 = sha256(raw_bytes).hexdigest()

    if expected_sha256 is not None:
        if actual_sha256.lower() != expected_sha256.strip().lower():
            raise PackageIntegrityError(
                "Knowledge package SHA-256 mismatch for {}: expected {}, got {}.".format(
                    target, expected_sha256, actual_sha256
                )
            )
    elif not allow_unpinned:
        raise PackageIntegrityError(
            "expected_sha256 must be pinned when loading {} "
            "(pass allow_unpinned=True only for local development).".format(target)
        )

    payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu")
    if payload.get("format_version") != PACKAGE_FORMAT_VERSION:
        raise PackageIntegrityError(
            "Unsupported package format_version: {!r}.".format(
                payload.get("format_version")
            )
        )

    normalizer = CanonicalNormalizer.from_state_dict(payload["normalizer"])
    phase_rule_config = PhaseRuleConfig.from_dict(payload["phase_rule_config"])

    manifold = SharedSkillManifold(**payload["manifold_config"])
    manifold.load_state_dict(payload["manifold_state_dict"])

    experts = HierarchicalPreferenceExperts(**payload["experts_config"])
    experts.load_state_dict(payload["experts_state_dict"])

    calibrator = QuantileCalibrator.from_state_dict(payload["calibrator"])

    stage_classifier = StageClassifier(**payload["stage_classifier_config"])
    stage_classifier.load_state_dict(payload["stage_classifier_state_dict"])

    ood_model = SupportOODModel.from_state_dict(payload["ood_model"])
    fsm_config = FSMConfig.from_dict(payload["fsm_config"])

    return FrozenKnowledgePackage(
        canonical_schema_version=payload["canonical_schema_version"],
        phase_rule_config=phase_rule_config,
        normalizer=normalizer,
        manifold=manifold,
        experts=experts,
        calibrator=calibrator,
        active_phases=payload["active_phases"],
        stage_classifier=stage_classifier,
        ood_model=ood_model,
        fsm_config=fsm_config,
        provenance=payload.get("provenance", {}),
        package_sha256=actual_sha256,
        device=device,
    )
