"""Create and validate the exact FlatSafeFlow X-quadrotor URDF."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from flatsafeflow.physics.quadrotor_6dof import QuadParams


ASSET_PATH = Path(__file__).resolve().parents[3] / "assets" / "agile_quad_x.urdf"


def _urdf_text(params: QuadParams) -> str:
    d = params.d
    inertia = params.inertia
    rotor_positions = [(d, d), (-d, -d), (-d, d), (d, -d)]
    colors = [(0.95, 0.03, 0.02, 1.0), (0.02, 0.15, 0.95, 1.0),
              (0.02, 0.15, 0.95, 1.0), (0.95, 0.03, 0.02, 1.0)]
    links = [f'''  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{params.mass}"/>
      <inertia ixx="{inertia[0, 0]:.12g}" ixy="0" ixz="0" iyy="{inertia[1, 1]:.12g}" iyz="0" izz="{inertia[2, 2]:.12g}"/>
    </inertial>
    <visual name="fuselage_visual"><geometry><sphere radius="0.115"/></geometry>
      <material name="carbon"><color rgba="0.055 0.06 0.065 1"/></material></visual>
    <collision name="drone_sphere"><geometry><sphere radius="0.20"/></geometry></collision>
  </link>''']
    for i, ((x, y), rgba) in enumerate(zip(rotor_positions, colors)):
        links.append(f'''  <link name="rotor_{i}">
    <inertial><mass value="0"/><inertia ixx="0" ixy="0" ixz="0" iyy="0" iyz="0" izz="0"/></inertial>
    <visual name="rotor_{i}_visual"><geometry><cylinder radius="0.075" length="0.012"/></geometry>
      <material name="rotor_color_{i}"><color rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}"/></material></visual>
  </link>
  <joint name="rotor_joint_{i}" type="fixed">
    <parent link="base_link"/><child link="rotor_{i}"/>
    <origin xyz="{x:.12g} {y:.12g} 0.025"/>
  </joint>''')
    return f'''<?xml version="1.0"?>
<robot name="agile_quad_x">
{chr(10).join(links)}
</robot>
'''


def ensure_quad_urdf(path: str | Path | None = None) -> Path:
    """Write the canonical URDF if absent; always validate its physical values."""
    target = Path(path) if path is not None else ASSET_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    params = QuadParams()
    if not target.exists():
        target.write_text(_urdf_text(params), encoding="utf-8")
    root = ET.parse(target).getroot()
    inertial = root.find("./link[@name='base_link']/inertial")
    if inertial is None or inertial.find("mass") is None or inertial.find("inertia") is None:
        raise ValueError(f"invalid quadrotor URDF (missing inertial): {target}")
    inertia_el = inertial.find("inertia")
    expected = {"mass": params.mass, "ixx": params.inertia[0, 0],
                "iyy": params.inertia[1, 1], "izz": params.inertia[2, 2]}
    for tag, value in expected.items():
        element = inertial.find("mass") if tag == "mass" else inertia_el
        actual = float(element.get("value") if tag == "mass" else element.get(tag))
        if abs(actual - value) > 1e-12:
            raise ValueError(f"URDF {tag}={actual}, expected {value}")
    collision = root.find("./link[@name='base_link']/collision/geometry/sphere")
    if collision is None or abs(float(collision.get("radius")) - 0.20) > 1e-12:
        raise ValueError("URDF must have a 0.20 m drone collision sphere")
    for i, (x, y) in enumerate(((params.d, params.d), (-params.d, -params.d),
                                (-params.d, params.d), (params.d, -params.d))):
        joint = root.find(f"./joint[@name='rotor_joint_{i}']/origin")
        if joint is None or not np_allclose(joint.get("xyz").split(), [x, y, 0.025]):
            raise ValueError(f"URDF rotor {i} does not match X-arm geometry")
    return target


def np_allclose(values, expected) -> bool:
    import numpy as np
    return bool(np.allclose(np.asarray(values, dtype=float), expected, atol=1e-10))
