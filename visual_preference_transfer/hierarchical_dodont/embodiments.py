"""Parametric cross-embodiment DMC Quadruped family with strict split allowlists.

All embodiments share the identical 4-leg, 16-DOF hinge joint topology of the
DeepMind Control Suite Quadruped while varying limb lengths, torso scale,
mass/density, actuator strength, joint limits, damping, and foot friction.
"""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from dm_control.rl import control
from dm_control.suite import common
from lxml import etree
import numpy as np

from envs.custom_dmc_tasks import dmc, quadruped
from envs.custom_dmc_tasks.wrappers import DMCGymWrapper


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRA_ROOT = PROJECT_ROOT / "METRA"
QUAD_XML_DIR = METRA_ROOT / "envs" / "custom_dmc_tasks"

VALID_SPLITS = ("source_fit", "source_val", "target")

SOURCE_FIT_EMBODIMENTS = (
    "quad_nominal",
    "quad_compact",
    "quad_tall",
)

SOURCE_VAL_EMBODIMENTS = (
    "quad_nominal",
    "quad_heavy_source",
)

ONLINE_TARGET_EMBODIMENTS = (
    "quad_target_long_light",
    "quad_target_short_heavy",
    "quad_target_weak_actuator",
)


@dataclass(frozen=True)
class EmbodimentSpec:
    """Hardware parameterization for a quadruped embodiment."""

    name: str
    split: str
    limb_scale: float = 1.0
    torso_scale: float = 1.0
    density_scale: float = 1.0
    actuator_gain_scale: float = 1.0
    joint_range_scale: float = 1.0
    damping_scale: float = 1.0
    foot_friction: float = 1.5
    color_rgb: Optional[Tuple[float, float, float]] = None

    def __post_init__(self) -> None:
        if self.split not in VALID_SPLITS:
            raise ValueError(
                "Embodiment split must be one of {}, got {!r}".format(
                    VALID_SPLITS, self.split
                )
            )
        for field_name in (
            "limb_scale",
            "torso_scale",
            "density_scale",
            "actuator_gain_scale",
            "joint_range_scale",
            "damping_scale",
            "foot_friction",
        ):
            val = getattr(self, field_name)
            if val <= 0.0:
                raise ValueError("{} must be positive, got {}".format(field_name, val))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbodimentSpec":
        copy = dict(data)
        if copy.get("color_rgb") is not None:
            copy["color_rgb"] = tuple(copy["color_rgb"])
        return cls(**copy)


EMBODIMENT_REGISTRY: Dict[str, EmbodimentSpec] = {
    # Source-fit embodiments (offline training)
    "quad_nominal": EmbodimentSpec(
        name="quad_nominal",
        split="source_fit",
        limb_scale=1.00,
        torso_scale=1.00,
        density_scale=1.00,
        actuator_gain_scale=1.00,
        joint_range_scale=1.00,
        damping_scale=1.00,
        foot_friction=1.50,
    ),
    "quad_compact": EmbodimentSpec(
        name="quad_compact",
        split="source_fit",
        limb_scale=0.82,
        torso_scale=0.92,
        density_scale=0.85,
        actuator_gain_scale=0.90,
        joint_range_scale=0.95,
        damping_scale=0.90,
        foot_friction=1.50,
        color_rgb=(0.25, 0.55, 0.80),
    ),
    "quad_tall": EmbodimentSpec(
        name="quad_tall",
        split="source_fit",
        limb_scale=1.18,
        torso_scale=1.05,
        density_scale=1.10,
        actuator_gain_scale=1.15,
        joint_range_scale=1.00,
        damping_scale=1.05,
        foot_friction=1.50,
        color_rgb=(0.30, 0.72, 0.45),
    ),
    # Source-validation embodiment (offline validation & calibration ONLY)
    "quad_heavy_source": EmbodimentSpec(
        name="quad_heavy_source",
        split="source_val",
        limb_scale=0.95,
        torso_scale=1.05,
        density_scale=1.35,
        actuator_gain_scale=1.25,
        joint_range_scale=0.92,
        damping_scale=1.15,
        foot_friction=1.60,
        color_rgb=(0.75, 0.55, 0.25),
    ),
    # Online held-out target embodiments (STRICTLY banned from offline training)
    "quad_target_long_light": EmbodimentSpec(
        name="quad_target_long_light",
        split="target",
        limb_scale=1.28,
        torso_scale=1.00,
        density_scale=0.75,
        actuator_gain_scale=0.95,
        joint_range_scale=0.88,
        damping_scale=0.85,
        foot_friction=1.40,
        color_rgb=(0.80, 0.30, 0.40),
    ),
    "quad_target_short_heavy": EmbodimentSpec(
        name="quad_target_short_heavy",
        split="target",
        limb_scale=0.76,
        torso_scale=0.95,
        density_scale=1.45,
        actuator_gain_scale=1.30,
        joint_range_scale=0.85,
        damping_scale=1.20,
        foot_friction=1.65,
        color_rgb=(0.55, 0.35, 0.78),
    ),
    "quad_target_weak_actuator": EmbodimentSpec(
        name="quad_target_weak_actuator",
        split="target",
        limb_scale=1.08,
        torso_scale=1.02,
        density_scale=1.15,
        actuator_gain_scale=0.70,
        joint_range_scale=0.90,
        damping_scale=1.00,
        foot_friction=1.50,
        color_rgb=(0.82, 0.65, 0.20),
    ),
}


def get_embodiment(name: str) -> EmbodimentSpec:
    if name not in EMBODIMENT_REGISTRY:
        raise KeyError(
            "Unknown embodiment {!r}. Available: {}".format(
                name, sorted(EMBODIMENT_REGISTRY.keys())
            )
        )
    return EMBODIMENT_REGISTRY[name]


def _scale_vec_str(value: str, scale: float) -> str:
    nums = [float(x) * scale for x in value.split()]
    return " ".join("{:.6g}".format(v) for v in nums)


def _scale_range_str(value: str, scale: float) -> str:
    lo, hi = [float(x) for x in value.split()]
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * scale
    return "{:.6g} {:.6g}".format(mid - half, mid + half)


def build_quadruped_xml(
    spec: EmbodimentSpec,
    floor_size: Optional[float] = None,
    color: bool = True,
) -> bytes:
    """Generate parameterized MuJoCo MJCF XML for a quadruped embodiment."""
    base_xml = quadruped.make_model(
        floor_size=floor_size,
        terrain=False,
        rangefinders=False,
        walls_and_ball=False,
        color=color,
    )
    parser = etree.XMLParser(remove_blank_text=True)
    mjcf = etree.XML(base_xml, parser)

    # 1. Scale torso body pose z and torso ellipsoid geom
    torso_body = mjcf.find(".//body[@name='torso']")
    if torso_body is not None and "pos" in torso_body.attrib:
        tx, ty, tz = [float(x) for x in torso_body.attrib["pos"].split()]
        torso_body.attrib["pos"] = "{:.6g} {:.6g} {:.6g}".format(
            tx, ty, tz * spec.limb_scale
        )

    torso_geom = mjcf.find(".//geom[@name='torso']")
    if torso_geom is not None:
        if "size" in torso_geom.attrib:
            torso_geom.attrib["size"] = _scale_vec_str(
                torso_geom.attrib["size"], spec.torso_scale
            )
        if "density" in torso_geom.attrib:
            torso_geom.attrib["density"] = "{:.6g}".format(
                float(torso_geom.attrib["density"]) * spec.density_scale
            )

    # 2. Scale default body density, joint damping, limb geom fromto, joint ranges, friction
    body_default = mjcf.find(".//default[@class='body']")
    if body_default is not None:
        bgeom = body_default.find("geom")
        if bgeom is not None and "density" in bgeom.attrib:
            bgeom.attrib["density"] = "{:.6g}".format(
                float(bgeom.attrib["density"]) * spec.density_scale
            )
        bjoint = body_default.find("joint")
        if bjoint is not None and "damping" in bjoint.attrib:
            bjoint.attrib["damping"] = "{:.6g}".format(
                float(bjoint.attrib["damping"]) * spec.damping_scale
            )

    for cls_name in ("hip", "knee", "ankle"):
        cls_node = mjcf.find(".//default[@class='{}']".format(cls_name))
        if cls_node is None:
            continue
        geom_node = cls_node.find("geom")
        if geom_node is not None and "fromto" in geom_node.attrib:
            geom_node.attrib["fromto"] = _scale_vec_str(
                geom_node.attrib["fromto"], spec.limb_scale
            )
        for jnode in cls_node.findall(".//joint"):
            if "range" in jnode.attrib:
                jnode.attrib["range"] = _scale_range_str(
                    jnode.attrib["range"], spec.joint_range_scale
                )

    toe_default = mjcf.find(".//default[@class='toe']")
    if toe_default is not None:
        tgeom = toe_default.find("geom")
        if tgeom is not None:
            tgeom.attrib["friction"] = "{:.6g}".format(spec.foot_friction)

    # 3. Scale hip attachments (torso_scale) and knee/ankle/toe offsets (limb_scale)
    for body in mjcf.findall(".//body"):
        bname = body.attrib.get("name", "")
        if "pos" not in body.attrib:
            continue
        if bname.startswith("hip_"):
            body.attrib["pos"] = _scale_vec_str(body.attrib["pos"], spec.torso_scale)
        elif (
            bname.startswith("knee_")
            or bname.startswith("ankle_")
            or bname.startswith("toe_")
        ):
            body.attrib["pos"] = _scale_vec_str(body.attrib["pos"], spec.limb_scale)

    # 4. Scale general actuator gains & affine bias
    for gen in mjcf.findall(".//default/general"):
        if "gainprm" in gen.attrib:
            gain = float(gen.attrib["gainprm"]) * spec.actuator_gain_scale
            gen.attrib["gainprm"] = "{:.6g}".format(gain)
            if "biasprm" in gen.attrib:
                gen.attrib["biasprm"] = "0 {:.6g}".format(-gain)

    # 5. Optional visual material tint for distinguishing target embodiments
    if spec.color_rgb is not None:
        r, g, b = spec.color_rgb
        if torso_geom is not None:
            torso_geom.attrib["rgba"] = "{:.4g} {:.4g} {:.4g} 1".format(r, g, b)

    return etree.tostring(mjcf, pretty_print=True)


def make_quadruped_physics(
    spec: EmbodimentSpec,
    floor_size: Optional[float] = None,
    color: bool = True,
) -> quadruped.Physics:
    """Instantiate a standalone MuJoCo Physics instance for an embodiment."""
    xml_bytes = build_quadruped_xml(spec, floor_size=floor_size, color=color)
    return quadruped.Physics.from_xml_string(xml_bytes, common.ASSETS)


def make_quadruped_dmc_env(
    spec: EmbodimentSpec,
    seed: int = 0,
    action_repeat: int = 2,
    time_limit: float = 20.0,
    floor_size: Optional[float] = None,
    color: bool = True,
) -> DMCGymWrapper:
    """Build a Gym-wrapped DMC Quadruped environment matching METRA's dmc.make stack."""
    physics = make_quadruped_physics(spec, floor_size=floor_size, color=color)
    task = quadruped.Move(
        desired_speed=quadruped._RUN_SPEED,
        random=np.random.RandomState(seed),
    )
    env = control.Environment(
        physics,
        task,
        time_limit=time_limit,
        control_timestep=quadruped._CONTROL_TIMESTEP,
        flat_observation=True,
    )
    env = dmc.ActionDTypeWrapper(env, np.float32)
    env = dmc.ActionRepeatWrapper(env, action_repeat)
    env = dmc.ObservationDTypeWrapper(env, np.float32)
    env = dmc.ActionScaleWrapper(env, minimum=-1.0, maximum=+1.0)
    env = dmc.ExtendedTimeStepWrapper(env)
    return DMCGymWrapper(env, from_pixels=False, domain="quadruped")
