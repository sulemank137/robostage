"""Check: on a flat floor the G1 walks up to the box, picks it up by palm friction alone, carries it
(1 m walk, 90 deg turn) without it slipping in the palms, puts it down upright, and stays up.

    MUJOCO_GL=egl python check_pick.py          # ~3 min on a CPU; exits non-zero on failure

The pick has little margin (see skills.STAND_OFF_M), so sweep it from other approaches too:

    for s in 0.65,-0.28,160 0.9,0.5,-150 0.8,-0.6,140; do for o in -2 0 2 4; do
      python check_pick.py --start $s --yaw-off $o & done; done; wait

A start with a negative x needs the = form (--start=-0.84,0,0). Head-on, as in the kitchen runs:
    python check_pick.py --box-yaw 90 --start=0.12,-1.9,90
A failed grip must leave the robot standing with its arms back:  python check_pick.py --fail-grip
"""
import argparse
import math
import os
from pathlib import Path

import mujoco
import numpy as np
from vlnce_eval.g1.tracker import SonicTracker

from robostage.body import G1Body, Planner
from robostage.kitchen import PARCEL_HALF, _add_parcel
from robostage.scene import attach_g1
from robostage.skills import Grip, Hands, approach_pose, holding, pick_box, place_box, step_to

W = Path(os.environ.get("SONIC_WEIGHTS", Path.home() / ".cache/huggingface/hub/models--nvidia--GEAR-SONIC/"
                        "snapshots/6733128a3d8a523b1418b06bca3cdf61c8b0987f"))

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="0.65,-0.28,160", help="robot x,y,yaw_deg (box at the origin)")
ap.add_argument("--box-yaw", type=float, default=0.0, help="deg")
ap.add_argument("--yaw-off", type=float, default=0.0, help="deg added to the heading the pick squats at")
ap.add_argument("--standoff", type=float, default=None, help="m, overrides skills.STAND_OFF_M")
ap.add_argument("--fail-grip", action="store_true", help="make the grip fail; checks the robot ends standing, arms back")
a = ap.parse_args()
sx0, sy0, sw0 = (float(v) for v in a.start.split(","))

spec = mujoco.MjSpec.from_string('<mujoco><worldbody><geom name="floor" type="plane" size="0 0 0.05"/>'
                                 '</worldbody></mujoco>')
attach_g1(spec)
_add_parcel(spec, 0.0, 0.0, math.radians(a.box_yaw))
model = spec.compile()
data = mujoco.MjData(model)
body = G1Body(model, data, Planner(W / "planner_sonic.onnx"),
              SonicTracker(W / "model_encoder.onnx", W / "model_decoder.onnx"), sx0, sy0, math.radians(sw0))
b = model.body("parcel").id
pose = lambda: (data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy())  # noqa: E731
kick = [0.0, ""]  # box speed before the squeeze starts, and what touched it then (a knee, a foot, a hand)
stance = []  # at each squat start: lead foot to box near face, and front-back foot stagger (m)


def watch():
    if body.qpos[2] < 0.74 and (not stance or stance[-1][2] > 0.74):
        p0, R0 = data.xpos[model.body("g1/pelvis").id][:2], body.xy_yaw[2]
        fx = [math.cos(R0) * (data.xpos[model.body(f"g1/{s}_ankle_roll_link").id][0] - p0[0])
              + math.sin(R0) * (data.xpos[model.body(f"g1/{s}_ankle_roll_link").id][1] - p0[1]) for s in ("left", "right")]
        face = math.cos(R0) * (data.xpos[b][0] - p0[0]) + math.sin(R0) * (data.xpos[b][1] - p0[1]) - PARCEL_HALF[0]
        stance.append([round(face - max(fx), 3), round(abs(fx[0] - fx[1]), 3), body.qpos[2]])
    elif stance:
        stance[-1][2] = body.qpos[2]
    v = float(np.linalg.norm(data.qvel[model.jnt_dofadr[model.body_jntadr[b]]:][:2]))
    if hands.grip_ctl.goal == 0 and data.xpos[b][2] < 0.3 and v > kick[0]:
        who = {model.body(model.geom_bodyid[g]).name.replace("g1/", "") for c in data.contact[:data.ncon]
               for g in (c.geom1, c.geom2) if model.geom_bodyid[g] != b and b in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])}
        kick[:] = [v, f"{sorted(who - {'world'})} pelvis z {body.qpos[2]:.2f}"]


hands = Hands(body, watch, Grip(model, data, "parcel"))

body.stand(0.5)
pos, R = pose()
ax, ay, yaw = approach_pose(pos, R, body.xy_yaw[:2], **({"dist": a.standoff} if a.standoff else {}))
sx, sy, _ = approach_pose(pos, R, body.xy_yaw[:2], dist=0.65)
assert body.walk_to(sx, sy, speed=0.3, tol=0.1, timeout_s=15) and body.turn_to(yaw) and step_to(body, ax, ay, yaw)
if a.fail_grip:
    hands.grip_ctl.close = lambda: False
carry = pick_box(hands, pose, np.array(PARCEL_HALF), yaw + math.radians(a.yaw_off))
if a.fail_grip:  # run m7: the arms stayed in the reach pose after a failed grip
    tilt = math.degrees(math.acos(data.xmat[model.body("g1/torso_link").id][8]))
    assert carry is None and body.arms is None and body.qpos[2] > 0.74 and tilt < 10 and not body.fallen, \
        f"after a failed grip: arms held {body.arms is not None}, pelvis z {body.qpos[2]:.2f}, torso tilt {tilt:.0f} deg"
    print(f"OK failed grip: standing, arms back, torso tilt {tilt:.0f} deg")
    raise SystemExit
assert carry is not None, f"{a.start} off {a.yaw_off:+.0f} standoff {a.standoff} bump {kick[0]:.2f} m/s by {kick[1]} stance {[x[:2] for x in stance]}: pick failed, hand forces {getattr(hands.grip_ctl, 'forces', None)}"
assert data.xpos[b][2] > 0.5, f"box not lifted: z {data.xpos[b][2]:.2f}"


def in_palms():
    """Box centre in a frame on the two palm sites (no weld: this is what slips if friction fails)."""
    pl, pr = (data.site_xpos[model.site(f"g1/{s}_palm").id] for s in ("left", "right"))
    y = (pl - pr) / np.linalg.norm(pl - pr)
    z = np.array([0, 0, 1.0]) - y * y[2]
    z /= np.linalg.norm(z)
    return np.column_stack([np.cross(y, z), y, z]).T @ (data.xpos[b] - (pl + pr) / 2)


held = in_palms()
x, y, w = body.xy_yaw
assert body.walk_to(x + math.cos(w), y + math.sin(w), speed=0.35, tol=0.05, brake=0.15) and body.turn_to(w + math.pi / 2)
assert body.stand(2.0), "fell while carrying"
slip = np.linalg.norm(in_palms() - held)
assert slip < 0.03, f"box slipped {slip * 100:.1f} cm in the palms while carried"
assert holding(hands, pose, PARCEL_HALF), "agent's drop check misreads a held box"
tilt = math.degrees(math.acos(min(1.0, data.xmat[b][8])))
assert place_box(hands, carry, body.xy_yaw[2], pose, np.array(PARCEL_HALF)), "fell while putting down"
assert data.xmat[b][8] > 0.95, f"{a.start}: box not upright: up-axis z {data.xmat[b][8]:.2f}, tilt in the palms before {tilt:.0f} deg"
assert data.xpos[b][2] < 0.3 and not body.fallen and not hands.grip_ctl.closed
print(f"OK {a.start} box {a.box_yaw:+.0f} off {a.yaw_off:+.0f} standoff {a.standoff}: box bumped at {kick[0]:.2f} m/s by {kick[1]} before the grip, stance (lead foot to face, stagger) {[x[:2] for x in stance]}, picked with {hands.grip_ctl.forces}, slipped {slip * 100:.1f} cm over a 1 m walk and 90 deg turn, "
      f"box tilt in the palms {tilt:.0f} deg, down at {data.xpos[b].round(2)}, upright {data.xmat[b][8]:.3f}")
