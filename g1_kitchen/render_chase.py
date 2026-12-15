"""Re-render a replayed run (states.npy from replay.py) with a chase camera chosen offline: for every
frame, the clear views of the robot (no counter or fridge in the way), a front three-quarter angle
preferred, and one smooth camera path through the whole run (Viterbi over the candidates).

    MUJOCO_GL=egl python -m g1_kitchen.render_chase runs/c5_parcel
    MUJOCO_GL=egl python -m g1_kitchen.render_chase runs/p9_parcel --close 420-505,950-1020

--close also renders a fixed close-up on the box for each frame range (the grasp, the release) into
<run>/close: front three-quarter, at grip height, from the first clear angle. --reveal a-b,c-d renders
a wide shot of what the robot faces at the end of each range (a box set down at the fridge) into
<run>/reveal. While Alpamayo drives, its latest predicted path (nav_pred events) is drawn on the floor.
"""
import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .kitchen import build, scene_option

AZ = np.radians(np.arange(0, 360, 10))
EL = np.radians([-28.0, -42.0, -58.0])
DIST, NEAR = 2.3, 1.2          # preferred / closest camera distance (m)
LOOK_Z = 0.8                   # between a squatting and a standing pelvis
KNEE_Z = 0.45


def forward(az, el):
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def ray_clear(model, data, look, back, groups, gid):
    """Free distance behind the camera line from the pelvis and from knee height: from the pelvis
    alone, a camera above a counter the robot faces looks clear (run m6, at the coffee machine)
    while the counter hides its legs."""
    hits = [mujoco.mj_ray(model, data, look - [0, 0, dz], back, groups, 1, -1, gid) for dz in (0.0, LOOK_Z - KNEE_Z)]
    return min([h for h in hits if h >= 0], default=9.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--close", default="", help="frame ranges a-b,c-d for box close-ups")
    ap.add_argument("--reveal", default="", help="frame range a-b for the closing wide shot")
    a = ap.parse_args()
    task = json.loads(open(a.run / "events.jsonl").readline())
    parcels = task.get("parcels") or [task.get("parcel") or (0, 0, 0)]  # older runs: one "parcel"
    model, data, _ = build(layout=task["layout"], style=task["style"], seed=task.get("seed", 0),
                           parcels=[tuple(p) for p in parcels])  # states.npy sets their poses
    paths = nav_paths(a.run, len(np.load(a.run / "states.npy", mmap_mode="r")))
    states = np.load(a.run / "states.npy")
    qa = model.jnt_qposadr[model.joint("g1/floating_base_joint").id]
    groups = np.array([0, 1, 1, 0, 0, 0], np.uint8)     # visual geoms; walls (3) are hidden in renders
    gid = np.zeros(1, np.int32)
    root = model.body_rootid[model.jnt_bodyid[model.joint("g1/floating_base_joint").id]]
    # Camera rays start at the pelvis and must pass through the robot and the boxes: move their
    # geoms to group 5 (not in ``groups``) until rendering. Starting the rays 0.55 m out instead
    # jumped over a counter the robot stood 0.47 m from (run m6): the camera went behind the hidden
    # wall and the stove hid the robot.
    skip = [g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == root
            or model.body(model.geom_bodyid[g]).name.startswith("parcel")]
    geom_group = model.geom_group.copy()
    model.geom_group[skip] = 5
    cands = [(az, el) for el in EL for az in AZ]
    n, k = len(states), len(cands)
    dist = np.zeros((n, k))
    score = np.zeros((n, k))
    for f, q in enumerate(states):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        x, y = q[qa:qa + 2]
        w, _, _, z = q[qa + 3:qa + 7]
        yaw = 2 * math.atan2(z, w)
        look = np.array([x, y, LOOK_Z])
        for c, (az, el) in enumerate(cands):
            back = -forward(az, el)
            clear = ray_clear(model, data, look, back, groups, gid)
            d = min(DIST, clear - 0.2)
            dist[f, c] = d
            cam_side = az + math.pi                      # where the camera sits, seen from the robot
            front = max(math.cos(cam_side - yaw - 0.8), math.cos(cam_side - yaw + 0.8))
            score[f, c] = -1e3 if d < NEAR else d / DIST + 0.7 * front - 0.25 * (el < -0.9)
    # Viterbi: best total score minus a cost for moving the camera between frames
    caz = np.array([c[0] for c in cands])
    cel = np.array([c[1] for c in cands])
    daz = np.abs((caz[:, None] - caz[None, :] + math.pi) % (2 * math.pi) - math.pi)
    trans = 4.0 * daz + 6.0 * np.abs(cel[:, None] - cel[None, :])
    best, back_ptr = score[0].copy(), np.zeros((n, k), np.int32)
    for f in range(1, n):
        tot = best[:, None] - trans
        back_ptr[f] = tot.argmax(0)
        best = tot.max(0) + score[f]
    path = [int(best.argmax())]
    for f in range(n - 1, 0, -1):
        path.append(int(back_ptr[f, path[-1]]))
    path = path[::-1]
    # smooth the chosen angles and distance (Gaussian, ~1 s), never farther than the clear distance
    az = np.unwrap(caz[path])
    el = cel[path]
    d = np.array([dist[f, c] for f, c in enumerate(path)])
    ker = np.exp(-0.5 * (np.arange(-30, 31) / 12.0) ** 2)
    ker /= ker.sum()
    sm = lambda v: np.convolve(np.pad(v, 30, mode="edge"), ker, mode="valid")  # noqa: E731
    az, el = sm(az), sm(el)
    d = np.minimum(sm(np.array([d[max(0, f - 10):f + 11].min() for f in range(n)])), d)

    look_s = np.array([s[qa:qa + 2] for s in states])
    look_s = np.stack([sm(look_s[:, 0]), sm(look_s[:, 1])], 1)
    # Smoothing can swing the camera through a fixture between two clear angles (run p9: inside
    # the fridge housing for 20 frames). Re-check the final path and pull the camera in front.
    for f, q in enumerate(states):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        look = np.array([look_s[f, 0], look_s[f, 1], LOOK_Z])
        back = -forward(az[f], el[f])
        dist[f, 0] = ray_clear(model, data, look, back, groups, gid) - 0.2
    clear = dist[:, 0]
    d = np.minimum(d, np.minimum(sm(np.array([clear[max(0, f - 10):f + 11].min() for f in range(n)])), clear))

    model.geom_group[:] = geom_group
    W, H = (int(v) for v in a.size.split("x"))
    r = mujoco.Renderer(model, H, W)
    vis = scene_option(walls=False)
    out = a.run / "chase"
    out.mkdir(exist_ok=True)
    cam = mujoco.MjvCamera()
    for f, q in enumerate(states):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [look_s[f, 0], look_s[f, 1], LOOK_Z]
        cam.azimuth, cam.elevation, cam.distance = math.degrees(az[f]), math.degrees(el[f]), d[f]
        r.update_scene(data, cam, vis)
        if f in paths:
            draw_path(r.scene, *paths[f])
        Image.fromarray(r.render()).save(out / f"c{f:06d}.jpg", quality=92)
    low = np.flatnonzero(d < NEAR)
    print(f"{n} frames -> {out}  (distance {d.min():.2f}-{d.max():.2f} m, Alpamayo path on {len(paths)}; "
          f"{len(low)} frames closer than {NEAR} m: {low[:1].tolist()}..{low[-1:].tolist()})")
    if a.close:
        close_ups(model, data, states, qa, r, vis, groups, gid, a.run / "close",
                  [tuple(int(v) for v in w.split("-")) for w in a.close.split(",")])
    for w in filter(None, a.reveal.split(",")):
        reveal(model, data, states, qa, r, vis, groups, gid, a.run / "reveal", *(int(v) for v in w.split("-")))
    r.close()


PATH_RGBA = np.array([0.15, 0.45, 1.0, 0.9], np.float32)   # Alpamayo blue, as in the film


def nav_paths(run, n):
    """frame -> (robot xy at the prediction, the 8 predicted waypoints in the world), from each
    prediction until the next one or until that navigate call returns."""
    ev = [json.loads(line) for line in open(run / "events.jsonl")]
    out, cur = {}, None
    for e, nxt in zip(ev, ev[1:] + [None]):
        if e["kind"] == "nav_pred":
            cur = (e["pose"][:2], e["world"])
            end = nxt["frame"] if nxt else n
            for f in range(e["frame"], min(end, n)):
                out[f] = cur
    return out


def draw_path(scene, start, pts):
    """Floor discs at the waypoints, joined by a thin strip from the robot's feet."""
    z = 0.006
    prev = np.array([*start, z])
    for x, y in pts:
        p = np.array([x, y, z])
        for kind, size, a, b in ((mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, prev, p),
                                 (mujoco.mjtGeom.mjGEOM_CYLINDER, 0.035, p, None)):
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            if b is None:
                mujoco.mjv_initGeom(g, kind, np.array([size, size, 0.004]), a, np.eye(3).flatten(), PATH_RGBA)
            elif np.linalg.norm(b - a) > 1e-3:
                mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.eye(3).flatten(), PATH_RGBA)
                mujoco.mjv_connector(g, kind, size, a, b)
            else:
                continue
            scene.ngeom += 1
        prev = p


def reveal(model, data, states, qa, r, vis, groups, gid, out, f0, f1, el=np.radians(-35.0), far=3.0):
    """Fixed wide shot over the robot's shoulder (back three-quarter, else side) onto the floor 0.8 m
    in front of it, where it set the box down, as it stands at the end of the range."""
    out.mkdir(exist_ok=True)
    q = states[f1]
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    w, _, _, z = q[qa + 3:qa + 7]
    yaw = 2 * math.atan2(z, w)
    look = np.array([q[qa] + 0.8 * math.cos(yaw), q[qa + 1] + 0.8 * math.sin(yaw), 0.6])
    best = None                                          # the farthest clear view; ties go to the earlier angle
    for e in (el, np.radians(-55.0)):                    # a higher camera clears the counters in a corner
        for rel in np.radians([120, -120, 90, -90, 150, -150, 60, -60]):
            back = -forward(yaw + rel + math.pi, e)
            hit = mujoco.mj_ray(model, data, look + 0.3 * back, back, groups, 1, -1, gid)
            d = far if hit < 0 else min(far, 0.3 + hit - 0.15)
            if best is None or d > best[0] + 0.05:
                best = (d, rel, e)
    d, rel, el = best
    side = yaw + rel
    cam = mujoco.MjvCamera()
    cam.lookat[:] = look
    cam.azimuth, cam.elevation, cam.distance = math.degrees(side + math.pi), math.degrees(el), d
    for f in range(f0, f1 + 1):
        data.qpos[:] = states[f]
        mujoco.mj_forward(model, data)
        r.update_scene(data, cam, vis)
        Image.fromarray(r.render()).save(out / f"c{f:06d}.jpg", quality=92)
    print(f"reveal {f0}-{f1}: camera {math.degrees(rel):+.0f} deg from the robot's heading, {d:.2f} m -> {out}")


CLOSE_D, CLOSE_EL = 1.05, np.radians(-24.0)


def close_ups(model, data, states, qa, r, vis, groups, gid, out, windows):
    """One fixed camera per window, on the box at grip height: the first clear angle in order of
    preference (front three-quarter on either side, then side, then front)."""
    out.mkdir(exist_ok=True)
    boxes = [b for b in range(model.nbody) if model.body(b).name.startswith("parcel")]
    cam = mujoco.MjvCamera()
    for f0, f1 in windows:
        mid = (f0 + f1) // 2
        data.qpos[:] = states[mid]
        mujoco.mj_forward(model, data)
        box = min(boxes, key=lambda b: np.hypot(*(data.xpos[b][:2] - states[mid][qa:qa + 2])))  # the one in hand
        w, _, _, z = states[mid][qa + 3:qa + 7]
        yaw = 2 * math.atan2(z, w)
        look = data.xpos[box].copy()
        look[2] = 0.42                                   # palms grip 90 % up the 0.5 m box
        for rel in np.radians([55, -55, 75, -75, 35, -35, 90, -90]):
            side = yaw + rel                             # where the camera sits, seen from the box
            back = forward(side + math.pi, CLOSE_EL) * -1  # from the box towards the camera
            hit = mujoco.mj_ray(model, data, look + 0.35 * back, back, groups, 1, -1, gid)
            if hit < 0 or hit > CLOSE_D:
                break
        cam.azimuth, cam.elevation, cam.distance = math.degrees(side + math.pi), math.degrees(CLOSE_EL), CLOSE_D
        z = look[2]
        for f in range(f0, f1 + 1):
            data.qpos[:] = states[f]
            mujoco.mj_forward(model, data)
            z += 0.15 * (max(0.42, data.xpos[box][2] + 0.17) - z)   # tilt up with the lift, eased
            cam.lookat[:] = [look[0], look[1], z]
            r.update_scene(data, cam, vis)
            Image.fromarray(r.render()).save(out / f"c{f:06d}.jpg", quality=92)
        print(f"close-up {f0}-{f1}: camera {math.degrees(rel):+.0f} deg from the robot's heading -> {out}")


if __name__ == "__main__":
    main()
