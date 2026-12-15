"""Put SONIC's G1 (gear_sonic_deploy/g1/g1_29dof.xml) into any MuJoCo scene spec."""
from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
import numpy as np

from vlnce_eval.g1.planner import DEFAULT_HEIGHT_M
from vlnce_eval.g1.physics import (
    JOINT_ARMATURE,
    JOINT_DAMPING,
    JOINT_FRICTION,
    PHYSICS_STEP_S,
    WRIST_FRICTION,
)

SONIC_ROOT = Path(os.environ.get("SONIC_ROOT", Path.home() / "GR00T-WholeBodyControl"))
G1_XML = SONIC_ROOT / "gear_sonic_deploy" / "g1" / "g1_29dof.xml"
SCENE_BIT = 4  # G1 mesh hulls touch geoms with this conaffinity bit: the kitchen, not the floor


def g1_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.meshdir = str(G1_XML.parent / "meshes")
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        j.damping = JOINT_DAMPING
        j.armature = JOINT_ARMATURE
        j.frictionloss = WRIST_FRICTION if ("wrist_pitch" in j.name or "wrist_yaw" in j.name) else JOINT_FRICTION
    # Same contact split as Alpamayo's load_model(scene_boxes=...): primitives carry the robot on
    # the floor; collision mesh hulls only touch the scene (never the floor, never itself).
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and not (g.contype == 0 and g.conaffinity == 0):
            g.contype, g.conaffinity, g.density, g.margin = SCENE_BIT, 0, 0, 0
    # Palm sites on the palm surface of the rubber hands (thin axis = wrist-yaw y; the left palm
    # faces -y, the right +y). x runs along the fingers. Used by arm IK (arms.py).
    # A flat collision pad on each palm (group 0 = hidden in renders): the curled rubber-hand hull
    # touches a flat face at one point, and a box squeezed at two points pivots out of the grip.
    for side, sy in (("left", -1), ("right", 1)):
        wrist = spec.body(f"{side}_wrist_yaw_link")
        wrist.add_site(name=f"{side}_palm", pos=[0.11, 0.03 * sy, 0.01], size=[0.01, 0, 0])
        wrist.add_geom(name=f"{side}_palm_pad", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.11, 0.032 * sy, 0.01],
                       size=[0.05, 0.004, 0.035], contype=SCENE_BIT, conaffinity=0, group=0, density=0,
                       friction=[1.5, 0.02, 0.001])
    # Two cameras. nav: the camera Alpamayo was trained with (benchmark.yaml: 720x720, 120 deg,
    # 0.88 m above ground, level) on the pelvis. head: the real G1 head D455 pose from
    # Alpamayo's hand-eye calibration (g1_d455.yaml), for Claude's view and the video.
    nav = spec.body("pelvis").add_camera(name="nav", pos=[0.10, 0, 0.88 - DEFAULT_HEIGHT_M], fovy=120)
    nav.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    nav.alt.xyaxes = [0, -1, 0, 0, 0, 1]
    head = spec.body("torso_link").add_camera(
        name="head", pos=[0.0835, -0.0275, 0.4802], fovy=math.degrees(2 * math.atan(360 / 642.44)))
    head.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    head.alt.xyaxes = [-0.01162, -0.99981, 0.01590, 0.41465, 0.00965, 0.90993]  # optical x, -optical y
    # Manipulation cameras (robostage_xpolicylab), 640x480. ego: the G1's stock head D435 where
    # Unitree's g1_29dof URDF (this model's revision) mounts it, d435_joint on torso_link pitched
    # 0.8308 rad = 47.6 deg down, so it sees the hands and a table; fy 615 px, a D435i colour profile
    # at 640x480 (units vary). {left,right}_wrist: D405-like wrist cameras (fovy 58 deg, the D405's
    # vertical FOV per Intel). Their mount is ASSUMED, not measured: 6 cm off the wrist on the wrist
    # link's +z side, looking along the fingers, tilted 30 deg back toward the wrist and 25 deg
    # toward the palm side, so in a two-palm grasp they see the hand and the object.
    for side, sy in (("left", -1), ("right", 1)):
        pitch, toe = math.radians(30), math.radians(25)
        f = np.array([math.cos(pitch) * math.cos(toe), sy * math.cos(pitch) * math.sin(toe), -math.sin(pitch)])
        r = np.cross(f, [0, 0, 1])
        r /= np.linalg.norm(r)
        cam = spec.body(f"{side}_wrist_yaw_link").add_camera(name=f"{side}_wrist", pos=[0.04, 0, 0.06], fovy=58)
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = [*r, *np.cross(r, f)]
    p = 0.8307767239493009
    ego = spec.body("torso_link").add_camera(name="ego", pos=[0.0576235, 0.01753, 0.41987],
                                             fovy=math.degrees(2 * math.atan(240 / 615)))
    ego.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    ego.alt.xyaxes = [0, -1, 0, math.sin(p), 0, math.cos(p)]  # image right = -link y, image up = link z
    return spec


def attach_g1(scene: mujoco.MjSpec, floor_names=("floor",)) -> mujoco.MjSpec:
    """Attach the G1 under prefix ``g1/`` and make scene collision geoms visible to its hulls."""
    for g in scene.geoms:
        if g.conaffinity and not any(n in (g.name or "") for n in floor_names) and g.type != mujoco.mjtGeom.mjGEOM_PLANE:
            g.conaffinity |= SCENE_BIT
    g1 = g1_spec()
    scene.worldbody.add_frame().attach_body(g1.body("pelvis"), "g1/", "")
    scene.option.timestep = PHYSICS_STEP_S
    # Several contact points per convex pair (palm hull vs box face) instead of one: with a single
    # point per palm a squeezed box pivots freely about the line between the palms.
    scene.option.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD
    # Elliptic friction cones, friction 10x stiffer than normal: with the default pyramidal cone a
    # box squeezed at 13 N per palm crept 13 cm down the palms over a 15 s carry (soft-contact
    # creep); with this it moves under 1 cm after the lift. SONIC's walking was re-checked with it.
    scene.option.cone, scene.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    scene.visual.global_.offwidth, scene.visual.global_.offheight = 1920, 1080  # 720x720 nav + video frames
    return scene
