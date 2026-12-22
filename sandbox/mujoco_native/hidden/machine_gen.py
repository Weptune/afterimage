"""Procedural random articulated MuJoCo machine generator (Task 1).

Generates diverse, stable, controllable articulated machines across 4 topological families so
models cannot memorize a small fixed list of XML files:
  - `serial_arm`   : 2 to 4 link articulated planar/3D manipulator arm with hinge joints
  - `cart_chain`   : sliding cart carrying 1 to 3 actuated pendulum links
  - `branch_arm`   : central base with two branching articulated limbs
  - `planar_walker`: floating/sliding torso with two 2-link actuated legs over a floor

Use disjoint seed ranges for train (100000+), dev (200000+), and test (300000+).
"""
from __future__ import annotations

from typing import Any

import mujoco as mj
import numpy as np

FAMILIES = ("serial_arm", "cart_chain", "branch_arm", "planar_walker")


def _serial_arm_xml(rng: np.random.Generator) -> tuple[str, dict[str, Any]]:
    n_links = int(rng.integers(2, 5))
    gravity = float(rng.uniform(-11.0, -7.5))
    dt = 0.01
    use_3d = bool(rng.random() < 0.45)

    bodies_close = []
    body_xml = []
    act_xml = []
    indent = "    "
    prev_len = 0.0
    for i in range(n_links):
        length = float(rng.uniform(0.18, 0.34))
        rad = float(rng.uniform(0.022, 0.042))
        mass = float(rng.uniform(0.35, 1.4))
        damp = float(rng.uniform(0.15, 0.8))
        gear = float(rng.uniform(6.0, 22.0))
        axis = "0 1 0" if (not use_3d or i % 2 == 0) else "0 0 1"
        pos_str = f"0 0 0.85" if i == 0 else f"{prev_len:.4f} 0 0"
        body_xml.append(
            f'{indent}<body name="link{i}" pos="{pos_str}">\n'
            f'{indent}  <joint name="j{i}" type="hinge" axis="{axis}" range="-145 145" limited="true" damping="{damp:.3f}"/>\n'
            f'{indent}  <geom name="g{i}" type="capsule" fromto="0 0 0 {length:.4f} 0 0" size="{rad:.4f}" mass="{mass:.3f}" rgba="0.25 0.55 0.85 1"/>\n'
        )
        act_xml.append(f'    <motor name="m{i}" joint="j{i}" gear="{gear:.2f}" ctrllimited="true" ctrlrange="-1 1"/>')
        bodies_close.append(f"{indent}</body>\n")
        indent += "  "
        prev_len = length

    # Add end-effector site/tip body for reach goals
    body_xml.append(f'{indent}<site name="tip" pos="{prev_len:.4f} 0 0" size="0.025"/>\n')
    tree = "".join(body_xml) + "".join(reversed(bodies_close))
    xml = f"""<mujoco model="proc_serial_arm">
  <option timestep="{dt}" gravity="0 0 {gravity:.3f}" integrator="RK4"/>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.85 0.87 0.90 1" friction="0.8 0.005 0.0001"/>
    <geom name="pedestal" type="cylinder" pos="0 0 0.42" size="0.06 0.42" rgba="0.4 0.4 0.45 1"/>
{tree}  </worldbody>
  <actuator>
{chr(10).join(act_xml)}
  </actuator>
</mujoco>"""
    return xml, {"family": "serial_arm", "n_links": n_links, "use_3d": use_3d}


def _cart_chain_xml(rng: np.random.Generator) -> tuple[str, dict[str, Any]]:
    n_poles = int(rng.integers(1, 4))
    gravity = float(rng.uniform(-11.0, -7.5))
    cart_m = float(rng.uniform(0.8, 2.2))
    cart_gear = float(rng.uniform(14.0, 34.0))
    cart_damp = float(rng.uniform(0.3, 1.2))
    act_xml = [f'    <motor name="m_cart" joint="slider" gear="{cart_gear:.2f}" ctrllimited="true" ctrlrange="-1 1"/>']

    pole_open, pole_close = [], []
    indent = "      "
    prev_z = 0.05
    for i in range(n_poles):
        plen = float(rng.uniform(0.22, 0.42))
        prad = float(rng.uniform(0.02, 0.036))
        pmass = float(rng.uniform(0.25, 0.9))
        pdamp = float(rng.uniform(0.08, 0.5))
        pgear = float(rng.uniform(4.0, 14.0))
        pole_open.append(
            f'{indent}<body name="pole{i}" pos="0 0 {prev_z:.4f}">\n'
            f'{indent}  <joint name="hinge{i}" type="hinge" axis="0 1 0" range="-150 150" limited="true" damping="{pdamp:.3f}"/>\n'
            f'{indent}  <geom name="gpole{i}" type="capsule" fromto="0 0 0 0 0 {plen:.4f}" size="{prad:.4f}" mass="{pmass:.3f}" rgba="0.90 0.48 0.16 1"/>\n'
        )
        act_xml.append(f'    <motor name="mp{i}" joint="hinge{i}" gear="{pgear:.2f}" ctrllimited="true" ctrlrange="-1 1"/>')
        pole_close.append(f"{indent}</body>\n")
        indent += "  "
        prev_z = plen

    pole_tree = "".join(pole_open) + "".join(reversed(pole_close))
    xml = f"""<mujoco model="proc_cart_chain">
  <option timestep="0.01" gravity="0 0 {gravity:.3f}" integrator="RK4"/>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.85 0.87 0.90 1"/>
    <body name="cart" pos="0 0 0.25">
      <joint name="slider" type="slide" axis="1 0 0" range="-1.2 1.2" limited="true" damping="{cart_damp:.3f}"/>
      <geom name="gcart" type="box" size="0.10 0.07 0.05" mass="{cart_m:.3f}" rgba="0.2 0.5 0.8 1"/>
{pole_tree}    </body>
  </worldbody>
  <actuator>
{chr(10).join(act_xml)}
  </actuator>
</mujoco>"""
    return xml, {"family": "cart_chain", "n_poles": n_poles}


def _branch_arm_xml(rng: np.random.Generator) -> tuple[str, dict[str, Any]]:
    gravity = float(rng.uniform(-10.5, -8.0))
    l1 = float(rng.uniform(0.20, 0.34))
    l2 = float(rng.uniform(0.18, 0.30))
    l3 = float(rng.uniform(0.18, 0.30))
    m1 = float(rng.uniform(0.5, 1.2))
    m2 = float(rng.uniform(0.35, 0.9))
    m3 = float(rng.uniform(0.35, 0.9))
    g1 = float(rng.uniform(10.0, 22.0))
    g2 = float(rng.uniform(6.0, 14.0))
    g3 = float(rng.uniform(6.0, 14.0))
    d1 = float(rng.uniform(0.2, 0.7))
    xml = f"""<mujoco model="proc_branch_arm">
  <option timestep="0.01" gravity="0 0 {gravity:.3f}" integrator="RK4"/>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.85 0.87 0.90 1"/>
    <body name="trunk" pos="0 0 0.75">
      <joint name="j_trunk" type="hinge" axis="0 1 0" range="-120 120" limited="true" damping="{d1:.3f}"/>
      <geom name="g_trunk" type="capsule" fromto="0 0 0 {l1:.4f} 0 0" size="0.036" mass="{m1:.3f}" rgba="0.3 0.5 0.75 1"/>
      <body name="left_limb" pos="{l1:.4f} 0.08 0">
        <joint name="j_left" type="hinge" axis="0 1 0" range="-135 135" limited="true" damping="{d1:.3f}"/>
        <geom name="g_left" type="capsule" fromto="0 0 0 {l2:.4f} 0 0" size="0.026" mass="{m2:.3f}" rgba="0.9 0.45 0.2 1"/>
      </body>
      <body name="right_limb" pos="{l1:.4f} -0.08 0">
        <joint name="j_right" type="hinge" axis="0 1 0" range="-135 135" limited="true" damping="{d1:.3f}"/>
        <geom name="g_right" type="capsule" fromto="0 0 0 {l3:.4f} 0 0" size="0.026" mass="{m3:.3f}" rgba="0.2 0.75 0.5 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_trunk" joint="j_trunk" gear="{g1:.2f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m_left" joint="j_left" gear="{g2:.2f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m_right" joint="j_right" gear="{g3:.2f}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>"""
    return xml, {"family": "branch_arm", "n_links": 3}


def _planar_walker_xml(rng: np.random.Generator) -> tuple[str, dict[str, Any]]:
    gravity = float(rng.uniform(-10.5, -8.5))
    thigh_l = float(rng.uniform(0.24, 0.34))
    shin_l = float(rng.uniform(0.22, 0.32))
    torso_m = float(rng.uniform(1.6, 3.0))
    limb_m = float(rng.uniform(0.4, 0.9))
    g_hip = float(rng.uniform(22.0, 42.0))
    g_knee = float(rng.uniform(16.0, 32.0))
    fric = float(rng.uniform(0.7, 1.3))
    z0 = thigh_l + shin_l + 0.08
    xml = f"""<mujoco model="proc_planar_walker">
  <option timestep="0.008" gravity="0 0 {gravity:.3f}" integrator="RK4"/>
  <worldbody>
    <geom name="floor" type="plane" size="6 6 0.1" friction="{fric:.2f} 0.005 0.0001" rgba="0.85 0.87 0.90 1"/>
    <body name="torso" pos="0 0 {z0:.4f}">
      <joint name="rootx" type="slide" axis="1 0 0" damping="0.1"/>
      <joint name="rootz" type="slide" axis="0 0 1" damping="0.1"/>
      <joint name="rooty" type="hinge" axis="0 1 0" damping="0.2"/>
      <geom name="g_torso" type="capsule" fromto="-0.12 0 0 0.12 0 0" size="0.055" mass="{torso_m:.3f}" rgba="0.25 0.50 0.80 1"/>
      <body name="f_thigh" pos="0.10 0 -0.02">
        <joint name="f_hip" type="hinge" axis="0 1 0" range="-95 95" limited="true" damping="0.4"/>
        <geom name="gf_thigh" type="capsule" fromto="0 0 0 0 0 -{thigh_l:.4f}" size="0.032" mass="{limb_m:.3f}" rgba="0.9 0.5 0.2 1"/>
        <body name="f_shin" pos="0 0 -{thigh_l:.4f}">
          <joint name="f_knee" type="hinge" axis="0 1 0" range="-105 45" limited="true" damping="0.3"/>
          <geom name="gf_shin" type="capsule" fromto="0 0 0 0 0 -{shin_l:.4f}" size="0.026" mass="{limb_m*0.7:.3f}" rgba="0.95 0.65 0.3 1"/>
        </body>
      </body>
      <body name="b_thigh" pos="-0.10 0 -0.02">
        <joint name="b_hip" type="hinge" axis="0 1 0" range="-95 95" limited="true" damping="0.4"/>
        <geom name="gb_thigh" type="capsule" fromto="0 0 0 0 0 -{thigh_l:.4f}" size="0.032" mass="{limb_m:.3f}" rgba="0.2 0.7 0.5 1"/>
        <body name="b_shin" pos="0 0 -{thigh_l:.4f}">
          <joint name="b_knee" type="hinge" axis="0 1 0" range="-105 45" limited="true" damping="0.3"/>
          <geom name="gb_shin" type="capsule" fromto="0 0 0 0 0 -{shin_l:.4f}" size="0.026" mass="{limb_m*0.7:.3f}" rgba="0.3 0.8 0.6 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_fh" joint="f_hip" gear="{g_hip:.2f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m_fk" joint="f_knee" gear="{g_knee:.2f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m_bh" joint="b_hip" gear="{g_hip:.2f}" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="m_bk" joint="b_knee" gear="{g_knee:.2f}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>"""
    return xml, {"family": "planar_walker", "n_links": 5}


def generate_machine(seed: int, family: str | None = None) -> tuple[mj.MjModel, dict[str, Any]]:
    """Generate and validate a random articulated MuJoCo machine from `seed`."""
    rng = np.random.default_rng(int(seed))
    fam = family if family is not None else str(FAMILIES[int(rng.integers(len(FAMILIES)))])
    if fam == "serial_arm":
        xml, meta = _serial_arm_xml(rng)
    elif fam == "cart_chain":
        xml, meta = _cart_chain_xml(rng)
    elif fam == "branch_arm":
        xml, meta = _branch_arm_xml(rng)
    elif fam == "planar_walker":
        xml, meta = _planar_walker_xml(rng)
    else:
        raise ValueError(f"Unknown family {fam}")

    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    # Smoke-check 30 steps under mild random actuation for guaranteed stability
    u = rng.uniform(-0.3, 0.3, size=m.nu)
    d.ctrl[:] = u
    mj.mj_step(m, d, nstep=30)
    assert np.isfinite(d.qpos).all() and not np.any(d.warning.number), f"Generated unstable machine seed={seed} fam={fam}"
    meta.update({"seed": int(seed), "nbody": int(m.nbody), "njnt": int(m.njnt), "nu": int(m.nu), "dt": float(m.opt.timestep), "xml": xml})
    return m, meta
