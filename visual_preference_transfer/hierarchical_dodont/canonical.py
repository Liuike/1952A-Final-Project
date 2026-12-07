"""M4 Deterministic Canonical Kinematic Feature Extractor & Source Retargeting.

Maps any quadruped embodiment sharing the 4-leg 16-DOF topology into a
versioned, heading- and limb-scale-normalized 83-dimensional canonical feature
vector plus an explicit 83-dimensional validity mask.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hierarchical_dodont.embodiments import EmbodimentSpec


CANONICAL_SCHEMA_VERSION = "quadruped_fk_v1"
CANONICAL_DIM = 83
LEG_NAMES = ("front_left", "front_right", "back_right", "back_left")
KEYPOINT_PREFIXES = ("hip", "knee", "ankle", "toe")
JOINT_PREFIXES = ("yaw", "pitch", "knee", "ankle")


class IncompatibleEmbodimentError(ValueError):
    """Raised when an embodiment lacks the required quadruped morphology."""


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _name2id_safe(model: Any, obj_type: str, name: str) -> int:
    try:
        idx = model.name2id(name, obj_type)
    except Exception as exc:
        raise IncompatibleEmbodimentError(
            "Missing required {} {!r} in MuJoCo model.".format(obj_type, name)
        ) from exc
    if idx < 0:
        raise IncompatibleEmbodimentError(
            "Missing required {} {!r} in MuJoCo model.".format(obj_type, name)
        )
    return int(idx)


def validate_morphology(physics: Any) -> Dict[str, Any]:
    """Verify 4-leg 16-DOF quadruped topology and extract static geometry.

    Raises IncompatibleEmbodimentError instead of silently continuing or
    fine-tuning when required bodies, sites, or joints are missing.
    """
    model = physics.model
    torso_body_id = _name2id_safe(model, "body", "torso")
    root_joint_id = _name2id_safe(model, "joint", "root")
    # MuJoCo mjtJoint.mjJNT_FREE == 0
    if int(model.jnt_type[root_joint_id]) != 0:
        raise IncompatibleEmbodimentError(
            "Root joint must be a freejoint (type 0), got {}".format(
                int(model.jnt_type[root_joint_id])
            )
        )

    keypoint_body_ids: List[int] = []
    toe_site_ids: List[int] = []
    toe_geom_radii: List[float] = []
    joint_ids: List[int] = []
    joint_qpos_adrs: List[int] = []
    joint_ranges: List[Tuple[float, float]] = []
    leg_lengths: List[float] = []

    for leg in LEG_NAMES:
        leg_body_ids = {}
        for prefix in KEYPOINT_PREFIXES:
            bname = "{}_{}".format(prefix, leg)
            bid = _name2id_safe(model, "body", bname)
            keypoint_body_ids.append(bid)
            leg_body_ids[prefix] = bid

        # Characteristic nominal leg chain length from MJCF local body offsets
        l_thigh = float(np.linalg.norm(model.body_pos[leg_body_ids["knee"]]))
        l_shin = float(np.linalg.norm(model.body_pos[leg_body_ids["ankle"]]))
        l_foot = float(np.linalg.norm(model.body_pos[leg_body_ids["toe"]]))
        total_leg = l_thigh + l_shin + l_foot
        if total_leg <= 1e-6:
            raise IncompatibleEmbodimentError(
                "Degenerate zero leg length for leg {!r}.".format(leg)
            )
        leg_lengths.append(total_leg)

        toe_name = "toe_{}".format(leg)
        toe_site_ids.append(_name2id_safe(model, "site", toe_name))
        toe_geom_id = _name2id_safe(model, "geom", toe_name)
        toe_geom_radii.append(float(model.geom_size[toe_geom_id, 0]))

        for jprefix in JOINT_PREFIXES:
            jname = "{}_{}".format(jprefix, leg)
            jid = _name2id_safe(model, "joint", jname)
            # MuJoCo mjtJoint.mjJNT_HINGE == 3
            if int(model.jnt_type[jid]) != 3:
                raise IncompatibleEmbodimentError(
                    "Joint {!r} must be a hinge joint (type 3), got {}".format(
                        jname, int(model.jnt_type[jid])
                    )
                )
            lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
            if hi <= lo:
                raise IncompatibleEmbodimentError(
                    "Joint {!r} has invalid range ({}, {}).".format(jname, lo, hi)
                )
            joint_ids.append(jid)
            joint_qpos_adrs.append(int(model.jnt_qposadr[jid]))
            joint_ranges.append((lo, hi))

    if len(joint_ids) != 16:
        raise IncompatibleEmbodimentError(
            "Expected 16 leg hinge joints, found {}".format(len(joint_ids))
        )

    return {
        "schema_version": CANONICAL_SCHEMA_VERSION,
        "torso_body_id": torso_body_id,
        "root_joint_id": root_joint_id,
        "root_qpos_adr": int(model.jnt_qposadr[root_joint_id]),
        "root_dof_adr": int(model.jnt_dofadr[root_joint_id]),
        "keypoint_body_ids": np.asarray(keypoint_body_ids, dtype=np.int32),
        "toe_site_ids": np.asarray(toe_site_ids, dtype=np.int32),
        "toe_geom_radii": np.asarray(toe_geom_radii, dtype=np.float64),
        "joint_ids": np.asarray(joint_ids, dtype=np.int32),
        "joint_qpos_adrs": np.asarray(joint_qpos_adrs, dtype=np.int32),
        "joint_ranges": np.asarray(joint_ranges, dtype=np.float64),
        "nominal_leg_length": float(np.mean(leg_lengths)),
        "per_leg_lengths": np.asarray(leg_lengths, dtype=np.float64),
    }


class CanonicalFKExtractor:
    """Deterministic FK -> 83-dim canonical motion feature extractor (quadruped_fk_v1).

    Feature layout (83 dims total):
      [0:48]  16 leg keypoints (4 legs x hip/knee/ankle/toe) relative to torso,
              rotated into heading-aligned horizontal frame and divided by L_leg.
      [48:64] 16 hinge joint angles normalized to [-1, 1] by MJCF joint ranges.
      [64:69] Torso attitude: [upright R_zz, g_body (3), root_z / L_leg].
      [69:75] Velocities: [heading-aligned torso v_lin / L_leg (3),
              body-local torso omega (3)].
      [75:83] Foot proxies: [4 smooth toe-height contact proxies,
              4 toe vertical velocities vz / L_leg].
    """

    def __init__(self, physics: Any) -> None:
        self.meta = validate_morphology(physics)
        self.nominal_leg_length: float = self.meta["nominal_leg_length"]
        self._joint_mid = 0.5 * (
            self.meta["joint_ranges"][:, 0] + self.meta["joint_ranges"][:, 1]
        )
        self._joint_half = np.maximum(
            0.5 * (self.meta["joint_ranges"][:, 1] - self.meta["joint_ranges"][:, 0]),
            1e-6,
        )

    @staticmethod
    def _heading_rotation_transpose(R_torso: np.ndarray) -> np.ndarray:
        """Return R_yaw^T rotating world vectors into heading-aligned horizontal frame."""
        fwd_x = float(R_torso[0, 0])
        fwd_y = float(R_torso[1, 0])
        norm_xy = float(np.hypot(fwd_x, fwd_y))
        if norm_xy < 1e-6:
            # Fallback to torso y-axis cross z if x-axis is nearly vertical
            left_x = float(R_torso[0, 1])
            left_y = float(R_torso[1, 1])
            norm_l = float(np.hypot(left_x, left_y))
            if norm_l < 1e-6:
                cos_y, sin_y = 1.0, 0.0
            else:
                cos_y = left_y / norm_l
                sin_y = -left_x / norm_l
        else:
            cos_y = fwd_x / norm_xy
            sin_y = fwd_y / norm_xy
        return np.array(
            [
                [cos_y, sin_y, 0.0],
                [-sin_y, cos_y, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def extract_from_physics(
        self,
        physics: Any,
        feature_dropout_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract canonical feature vector (83,) and validity mask (83,)."""
        data = physics.data
        L = self.nominal_leg_length
        torso_id = self.meta["torso_body_id"]
        root_qpos_adr = self.meta["root_qpos_adr"]
        root_dof_adr = self.meta["root_dof_adr"]

        torso_pos = np.asarray(data.xpos[torso_id], dtype=np.float64)
        R_torso = np.asarray(data.xmat[torso_id], dtype=np.float64).reshape(3, 3)
        R_yaw_T = self._heading_rotation_transpose(R_torso)

        # [0:48] Keypoints relative to torso in heading-aligned frame / L_leg
        kp_world = np.asarray(
            data.xpos[self.meta["keypoint_body_ids"]], dtype=np.float64
        )
        kp_rel = (kp_world - torso_pos[None, :]) @ R_yaw_T.T / L
        kp_flat = kp_rel.reshape(-1)  # (48,)

        # [48:64] Normalized hinge joint angles in [-1, 1]
        q_hinge = np.asarray(
            data.qpos[self.meta["joint_qpos_adrs"]], dtype=np.float64
        )
        q_norm = np.clip((q_hinge - self._joint_mid) / self._joint_half, -1.5, 1.5)

        # [64:69] Torso attitude: upright R_zz, gravity in body frame, z / L
        upright = float(R_torso[2, 2])
        g_body = R_torso.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        root_z_norm = float(data.qpos[root_qpos_adr + 2]) / L
        attitude = np.array(
            [upright, g_body[0], g_body[1], g_body[2], root_z_norm], dtype=np.float64
        )

        # [69:75] Velocities: MuJoCo freejoint qvel[0:3] is world linear vel,
        # qvel[3:6] is torso-local angular velocity.
        v_world = np.asarray(
            data.qvel[root_dof_adr : root_dof_adr + 3], dtype=np.float64
        )
        v_heading = (R_yaw_T @ v_world) / L
        omega_body = np.asarray(
            data.qvel[root_dof_adr + 3 : root_dof_adr + 6], dtype=np.float64
        )
        velocities = np.concatenate([v_heading, omega_body], axis=0)

        # [75:83] Toe contact proxies & toe vertical velocities / L
        toe_pos = np.asarray(
            data.site_xpos[self.meta["toe_site_ids"]], dtype=np.float64
        )
        toe_z = toe_pos[:, 2]
        contact_prox = _sigmoid((self.meta["toe_geom_radii"] + 0.03 - toe_z) / 0.02)

        # Compute toe linear z-velocity from body cvel:
        # MuJoCo cvel[b] = [angular(3), linear(3)] in world-oriented frame at subtree_com.
        toe_body_ids = self.meta["keypoint_body_ids"][3::4]
        toe_vz = np.zeros(4, dtype=np.float64)
        for i, bid in enumerate(toe_body_ids):
            cvel = np.asarray(data.cvel[bid], dtype=np.float64)
            omega_b = cvel[:3]
            lin_b = cvel[3:]
            offset = toe_pos[i] - np.asarray(
                data.subtree_com[self.meta["torso_body_id"]], dtype=np.float64
            )
            vel_site = lin_b + np.cross(omega_b, offset)
            toe_vz[i] = vel_site[2] / L

        foot_proxies = np.concatenate([contact_prox, toe_vz], axis=0)

        feat = np.concatenate(
            [kp_flat, q_norm, attitude, velocities, foot_proxies], axis=0
        ).astype(np.float32)
        if feat.shape != (CANONICAL_DIM,):
            raise RuntimeError(
                "Expected canonical feature dim {}, got {}".format(
                    CANONICAL_DIM, feat.shape
                )
            )

        mask = np.isfinite(feat).astype(np.float32)
        feat = np.where(mask > 0.5, feat, 0.0).astype(np.float32)
        if feature_dropout_mask is not None:
            drop = np.asarray(feature_dropout_mask, dtype=np.float32).reshape(
                CANONICAL_DIM
            )
            mask = mask * drop
            feat = feat * mask
        return feat, mask

    def extract_sequence(
        self,
        physics: Any,
        physics_states: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract canonical feature & mask sequences from MuJoCo state array (T, S)."""
        states = np.asarray(physics_states, dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != physics.get_state().size:
            raise ValueError(
                "Invalid physics_states shape {}; expected (T, {}).".format(
                    states.shape, physics.get_state().size
                )
            )
        if not np.isfinite(states).all():
            raise ValueError("physics_states contains non-finite values.")
        num_steps = states.shape[0]
        feats = np.zeros((num_steps, CANONICAL_DIM), dtype=np.float32)
        masks = np.zeros((num_steps, CANONICAL_DIM), dtype=np.float32)
        for t in range(num_steps):
            physics.set_state(states[t])
            physics.forward()
            feats[t], masks[t] = self.extract_from_physics(physics)
        return feats, masks


def retarget_source_trajectory(
    nominal_states: np.ndarray,
    nominal_physics: Any,
    target_physics: Any,
    target_spec: EmbodimentSpec,
    allow_locked_audit: bool = False,
) -> np.ndarray:
    """Kinematically retarget a nominal quadruped physics trajectory to another embodiment.

    Strictly forbids retargeting onto held-out online target embodiments during
    offline dataset construction (unless allow_locked_audit=True for post-lock
    read-only Gate 2 diagnostics).
    """
    if target_spec.split == "target" and not allow_locked_audit:
        raise ValueError(
            "Held-out target embodiment {!r} is strictly forbidden during offline "
            "retargeting and dataset construction.".format(target_spec.name)
        )

    nom_meta = validate_morphology(nominal_physics)
    tgt_meta = validate_morphology(target_physics)

    states = np.asarray(nominal_states, dtype=np.float64).copy()
    expected_dim = nominal_physics.get_state().size
    if states.ndim != 2 or states.shape[1] != expected_dim:
        raise ValueError(
            "Expected nominal_states shape (T, {}), got {}.".format(
                expected_dim, states.shape
            )
        )

    nq = int(nominal_physics.model.nq)
    nv = int(nominal_physics.model.nv)
    scale = tgt_meta["nominal_leg_length"] / nom_meta["nominal_leg_length"]

    # Scale root position & linear velocity by leg-length ratio to preserve Froude/body-length kinematics
    root_q = tgt_meta["root_qpos_adr"]
    root_v = nq + tgt_meta["root_dof_adr"]
    states[:, root_q : root_q + 3] *= scale
    states[:, root_v : root_v + 3] *= scale

    # Clip hinge joint angles to target embodiment's joint limits
    for idx, qadr in enumerate(tgt_meta["joint_qpos_adrs"]):
        lo, hi = tgt_meta["joint_ranges"][idx]
        states[:, qadr] = np.clip(states[:, qadr], lo, hi)

    # Ensure quaternion stays unit-norm
    quats = states[:, root_q + 3 : root_q + 7]
    qnorms = np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)
    states[:, root_q + 3 : root_q + 7] = quats / qnorms

    # Verify target physics dimension matches
    if target_physics.get_state().size != states.shape[1]:
        raise IncompatibleEmbodimentError(
            "State size mismatch between nominal ({}) and target ({}).".format(
                states.shape[1], target_physics.get_state().size
            )
        )
    if nv != int(target_physics.model.nv) or nq != int(target_physics.model.nq):
        raise IncompatibleEmbodimentError("Model nq/nv mismatch during retargeting.")
    return states


class CanonicalNormalizer:
    """Masked z-score normalizer fitted strictly on offline source-fit canonical features."""

    def __init__(
        self,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        eps: float = 1e-4,
    ) -> None:
        self.eps = float(eps)
        self.mean = (
            np.zeros(CANONICAL_DIM, dtype=np.float32)
            if mean is None
            else np.asarray(mean, dtype=np.float32).reshape(CANONICAL_DIM)
        )
        self.std = (
            np.ones(CANONICAL_DIM, dtype=np.float32)
            if std is None
            else np.asarray(std, dtype=np.float32).reshape(CANONICAL_DIM)
        )
        self.fitted = mean is not None and std is not None

    def fit(self, feats: np.ndarray, masks: np.ndarray) -> "CanonicalNormalizer":
        feats_arr = np.asarray(feats, dtype=np.float64).reshape(-1, CANONICAL_DIM)
        masks_arr = np.asarray(masks, dtype=np.float64).reshape(-1, CANONICAL_DIM)
        counts = np.maximum(masks_arr.sum(axis=0), 1.0)
        mean = (feats_arr * masks_arr).sum(axis=0) / counts
        var = (((feats_arr - mean[None, :]) ** 2) * masks_arr).sum(axis=0) / counts
        std = np.sqrt(np.maximum(var, self.eps ** 2))
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.fitted = True
        return self

    def transform(self, feats: np.ndarray, masks: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("CanonicalNormalizer must be fitted before transform().")
        feats_arr = np.asarray(feats, dtype=np.float32)
        masks_arr = np.asarray(masks, dtype=np.float32)
        normed = (feats_arr - self.mean) / self.std
        return (normed * masks_arr).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": CANONICAL_SCHEMA_VERSION,
            "mean": self.mean.copy(),
            "std": self.std.copy(),
            "eps": self.eps,
            "fitted": self.fitted,
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "CanonicalNormalizer":
        if state.get("schema_version") != CANONICAL_SCHEMA_VERSION:
            raise ValueError(
                "Normalizer schema mismatch: expected {}, got {}".format(
                    CANONICAL_SCHEMA_VERSION, state.get("schema_version")
                )
            )
        obj = cls(mean=state["mean"], std=state["std"], eps=state.get("eps", 1e-4))
        obj.fitted = bool(state.get("fitted", True))
        return obj
