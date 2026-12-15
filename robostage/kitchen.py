"""Build a RoboCasa kitchen with SONIC's G1 in place of RoboCasa's robot.

RoboCasa lays out fixtures and objects around one of its own robots. We build that env, take
its MJCF, delete the robosuite robot, attach the G1 and copy the placed object poses over.
RoboCasa's own robot-placement helper gives a standing pose in front of each fixture.
"""
from __future__ import annotations

import hashlib
import math
import os
import xml.etree.ElementTree as ET

from pathlib import Path

import mujoco
import numpy as np
import robosuite

import robocasa  # noqa: F401  (registers the kitchen envs)
from robocasa.utils.env_utils import compute_robot_base_placement_pose

from .scene import SCENE_BIT, attach_g1

ROBOT_PREFIXES = ("robot0_", "mobilebase0_", "gripper0_")
REF_ATTRS = ("name", "joint", "joint1", "joint2", "body", "body1", "body2", "site", "tendon",
             "actuator", "objname", "geom1", "geom2", "jointinparent", "cranksite", "slidersite")
NAV_FIXTURES = ("fridge", "sink", "stove", "microwave", "coffee_machine", "dishwasher",
                "oven", "toaster", "counter", "cab", "island", "dining")
G1_BACKOFF_M = 0.15  # a G1 stands further from the counter than the Omron base's centre


def _is_robot(el: ET.Element) -> bool:
    return any((el.get(a) or "").startswith(ROBOT_PREFIXES) for a in REF_ATTRS)


def _strip_robot(xml: str) -> str:
    root = ET.fromstring(xml)
    for parent in list(root.iter()):
        for child in list(parent):
            if _is_robot(child):
                parent.remove(child)
    return ET.tostring(root, encoding="unicode")


WALL_GROUP = 3


def scene_option(walls=True) -> mujoco.MjvOption:
    """Render the visuals only: robosuite keeps collision geoms in group 0 (drawn red, z-fighting
    with the textured surfaces) and visuals in group 1. ``walls=False`` hides the room walls."""
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 0
    opt.geomgroup[WALL_GROUP] = int(walls)
    return opt


TEX_CAP = 1024  # px; full RoboCasa textures (up to 2048x3072) do not fit next to Alpamayo in 8 GB
TEX_CACHE = Path.home() / ".cache" / "robostage" / "tex"


def _shrink_textures(xml: str) -> str:
    """Point every texture larger than TEX_CAP at a cached downscaled copy."""
    from PIL import Image

    root = ET.fromstring(xml)
    TEX_CACHE.mkdir(parents=True, exist_ok=True)
    for tex in root.iter("texture"):
        f = tex.get("file")
        if not f or not os.path.exists(f):
            continue
        out = TEX_CACHE / (hashlib.sha1(f.encode()).hexdigest()[:16] + Path(f).suffix)
        if not out.exists():
            im = Image.open(f)
            if max(im.size) <= TEX_CAP:
                continue
            im.thumbnail((TEX_CAP, TEX_CAP))
            im.save(out)
        tex.set("file", str(out))
    return ET.tostring(root, encoding="unicode")


PARCEL_HALF = (0.09, 0.13, 0.25)  # m; tall enough for a squatting G1 to grip its upper sides
PARCEL_COM_Z = 0.13  # m above the box's bottom


def parcel_name(i):
    return "parcel" if i == 0 else f"parcel{i + 1}"


def _add_parcel(spec, x, y, yaw, name="parcel", half=PARCEL_HALF, z=0.0, com_z=PARCEL_COM_Z):
    """A free cardboard box (0.4 kg) with packing tape, its bottom at height ``z``."""
    hx, hy, hz = half
    b = spec.worldbody.add_body(name=name, pos=[x, y, z + hz + 0.002], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    b.add_freejoint(name=f"{name}_joint")
    m = 0.4  # explicit: RoboCasa's compiler takes inertia from group-0 geoms only, this one is group 1
    # Groceries settle at the bottom: centre of mass 0.13 m above the floor, not mid-height. The box
    # then tips at 35 degrees of lean instead of 20; in runs m3/m4 a knee bump in the squat rocked
    # the mid-height-CoM box past 20 degrees and it fell over.
    b.explicitinertial, b.mass, b.ipos, b.iquat = True, m, [0, 0, com_z - hz], [1, 0, 0, 0]
    b.inertia = [m / 3 * (hy**2 + hz**2), m / 3 * (hx**2 + hz**2), m / 3 * (hx**2 + hy**2)]
    b.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz],
               rgba=[0.56, 0.38, 0.22, 1], friction=[1.0, 0.1, 0.001], condim=4,  # cardboard; palm pads are 1.5
               conaffinity=1 | SCENE_BIT, group=1)  # SCENE_BIT: the G1 hand hulls touch it; group 1: drawn
    tape = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0, group=1, density=0, rgba=[0.86, 0.80, 0.66, 1])
    b.add_geom(size=[0.03, hy + 0.001, 0.0015], pos=[0, 0, hz], **tape)  # across the top
    b.add_geom(size=[0.03, 0.0015, 0.06], pos=[0, hy, hz - 0.06], **tape)  # down both sides
    b.add_geom(size=[0.03, 0.0015, 0.06], pos=[0, -hy, hz - 0.06], **tape)
    b.add_geom(size=[0.0015, 0.05, 0.035], pos=[hx, 0.03, 0.05], type=mujoco.mjtGeom.mjGEOM_BOX,
               contype=0, conaffinity=0, group=1, density=0, rgba=[0.95, 0.95, 0.93, 1])  # shipping label


def build(task="NavigateKitchen", layout=None, style=None, seed=0, parcels=()):
    """``parcels``: (x, y, yaw) of each cardboard box on the floor; bodies parcel, parcel2, ..."""
    kw = dict(robots="PandaOmron", has_renderer=False, has_offscreen_renderer=False,
              use_camera_obs=False, ignore_done=True, seed=seed, translucent_robot=False)
    if layout is not None:
        kw.update(layout_ids=[layout], style_ids=[style if style is not None else layout])
    env = robosuite.make(task, **kw)
    env.reset()
    sim = env.sim

    # object poses RoboCasa sampled at reset, by joint name
    objs = {}
    for j in range(sim.model.njnt):
        name = sim.model.joint_id2name(j)
        if sim.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and not name.startswith(ROBOT_PREFIXES):
            a = sim.model.jnt_qposadr[j]
            objs[name] = sim.data.qpos[a : a + 7].copy()

    # where RoboCasa's robot stands now = a free floor spot; plus a standing pose per fixture
    base = env.robots[0].robot_model.base
    start = (*sim.data.get_body_xpos(base.root_body)[:2], _yaw(sim.data.get_body_xquat(base.root_body)))
    spots = {}
    for name, fx in env.fixtures.items():
        if not any(k in name for k in NAV_FIXTURES):
            continue
        try:
            pos, ori = compute_robot_base_placement_pose(env, fx)
        except Exception:
            continue
        yaw = float(ori[2]) if np.ndim(ori) else float(ori)
        back = G1_BACKOFF_M
        spots[name] = (float(pos[0]) - back * math.cos(yaw), float(pos[1]) - back * math.sin(yaw), yaw)

    info = dict(task=task, layout=env.layout_id, style=env.style_id, start=start, spots=spots,
                lang=env.get_ep_meta().get("lang", ""), objects=sorted(objs))
    xml = _shrink_textures(_strip_robot(env.model.get_xml()))
    env.close()

    spec = mujoco.MjSpec.from_string(xml)
    attach_g1(spec)
    for i, p in enumerate(parcels):
        _add_parcel(spec, *p, name=parcel_name(i))
    info["parcels"] = [tuple(float(v) for v in p) for p in parcels]
    model = spec.compile()
    for i in range(model.ngeom):  # wall visuals -> group 3, so the video camera can hide them
        n = model.geom(i).name
        if n.startswith("wall_") and n.endswith("_vis"):
            model.geom_group[i] = WALL_GROUP
    data = mujoco.MjData(model)
    for name, q in objs.items():
        a = model.joint(name).qposadr[0]
        data.qpos[a : a + 7] = q
    mujoco.mj_forward(model, data)
    return model, data, info


def _yaw(q):  # wxyz
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
