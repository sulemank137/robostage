"""Claude plans, Alpamayo navigates, SONIC walks: a G1 humanoid doing a task in a RoboCasa kitchen.

    # terminal 1 (Alpamayo's own env, see README)
    third_party/alpamayo2-edge-robotics/.venv/bin/python -m g1_kitchen.alpamayo_server MODEL_DIR
    # terminal 2 (g1-kitchen env)
    MUJOCO_GL=egl python -m g1_kitchen.agent "Go to the coffee machine." --layout 52 --style 3

Claude only sees the robot's head camera and calls robot tools; it never gets the kitchen map.
Every tool runs on this machine against the MuJoCo simulation.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import time
from pathlib import Path

import anthropic
import mujoco
import numpy as np
from PIL import Image

from vlnce_eval.g1.tracker import SonicTracker

from .body import G1Body, Planner
from .kitchen import PARCEL_HALF, build, parcel_name, scene_option
from .nav import Navigator
from .skills import Grip, Hands, approach_pose, holding, let_go, pick_box, place_box, step_to

MODEL = "claude-opus-5-5"
SONIC_WEIGHTS = Path(os.environ.get(
    "SONIC_WEIGHTS",
    Path.home() / ".cache/huggingface/hub/models--nvidia--GEAR-SONIC/snapshots/6733128a3d8a523b1418b06bca3cdf61c8b0987f"))
MAX_TURNS = 60

SYSTEM = """You are the orchestrator of a Unitree G1 humanoid robot in a kitchen. The kitchen is a \
physics simulation (MuJoCo, RoboCasa scene), so every move is approximate.

You do not move the robot's joints yourself. You split the task into steps and hand each step to \
the model built for that kind of work:
- Alpamayo 2 (NVIDIA's vision-language navigation model, with its own chest-height camera): \
navigate(instruction) walks the robot toward something it can see, such as "Walk to the coffee \
machine." or "Walk to the cardboard box by the wall.", until it decides it has arrived. Give it \
every walk of more than about a metre while the hands are empty, including the walk up to a box. \
It walks toward what its forward camera shows, so before you call it, turn until the goal is ahead \
of the robot and nothing low (such as a box you just set down) is in the way. It sometimes stops \
short or at the wrong place; correct that with GEAR-SONIC.
- GEAR-SONIC (NVIDIA's whole-body controller, which keeps the robot balanced in everything it \
does): turn(degrees), walk(meters) and sidestep(meters), for short exact moves.
- Grasp skill (a GEAR-SONIC squat plus palm-force arm control; the hands have no fingers): \
pick_up_box() takes the box most straight ahead within about 1 m: it steps up to it, squats, \
presses it between both palms and stands up holding it. put_down_box() squats and sets the held \
box on the floor about 0.4 m in front of the robot, then lets go. It needs about 0.6 m of free \
floor in front: stop a step short of furniture. The hands open sideways to let go, so keep box \
centres at least 0.5 m apart side to side.

First call plan with the steps in order, one model per step. Every other tool call then names the \
step it works on (step = the step's number, from 1). If the plan has to change, call plan again \
with the whole new list, finished steps included.

You see through the robot's head camera (tilted about 25 degrees down). Every tool returns the \
head-camera image after the move; check it before the next step. Each result also ends with a \
localization line from the robot's map: for the main fixtures, how far away the middle of the \
fixture's front is, in which direction, and how far to turn to face that front square on. Use it \
to steer when the camera view is blocked or unclear.

While the robot holds a box, the box blocks Alpamayo's camera, so navigate is unavailable: steer \
with GEAR-SONIC, checking the head camera after each move. The box is held by palm pressure only \
and sticks out about 0.6 m in front of the robot, so in a turn it sweeps a circle about 0.7 m in \
radius: back away from furniture before turning, or a bump can knock it out of the hands (the \
tool result says so if that happens).

A fixture is reached when it is in front of the robot, roughly centred, with the counter edge \
close in the lower part of the image. "In front of" means you see its front face square on: its \
vertical edges upright, its top edge roughly level across the image, and neither of its side \
panels visible. If you can see one of its side panels, the robot is off to that side and is looking \
at it at an angle, even if it looks centred: turn so the front face is square, then sidestep away \
from the visible side panel until the fixture is centred. When the task is done, or cannot be done, \
answer with a two-sentence summary.

Before each tool call, write one short plain sentence: what you see and what you will do next. \
These sentences are shown as captions in a demo video."""

MODELS = ["Alpamayo 2", "GEAR-SONIC", "Grasp skill"]
EXECUTOR = {"navigate": "Alpamayo 2", "turn": "GEAR-SONIC", "walk": "GEAR-SONIC", "sidestep": "GEAR-SONIC",
            "pick_up_box": "Grasp skill", "put_down_box": "Grasp skill"}
STEP = {"step": {"type": "integer", "description": "Number of the plan step this call works on, from 1."}}


def _tool(name, description, **props):
    props = {**props, **STEP}
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}


METERS = {"type": "number"}
TOOLS = [
    {"name": "plan", "strict": True,
     "description": "Set the plan: the task's steps in order, each handed to one model. Call it first, and again with the whole list whenever the plan changes.",
     "input_schema": {"type": "object", "additionalProperties": False, "required": ["steps"], "properties": {
         "steps": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["task", "model"],
                   "properties": {"task": {"type": "string", "description": "A few words, e.g. 'Go to the first box'."},
                                  "model": {"type": "string", "enum": MODELS}}}}}}},
    _tool("navigate", "Alpamayo 2: walk with the navigation model until it stops. Use a short instruction such as 'Walk to the coffee machine.'",
          instruction={"type": "string"}),
    _tool("turn", "GEAR-SONIC: turn in place. Positive = left (counter-clockwise), negative = right. Degrees, -180 to 180.",
          degrees={"type": "number"}),
    _tool("walk", "GEAR-SONIC: walk straight forward (positive) or back up (negative), keeping the heading. Meters, -1 to 1. The smallest step it takes is about 0.2 m; shorter moves do nothing.",
          meters=METERS),
    _tool("sidestep", "GEAR-SONIC: step sideways, keeping the heading. Positive = left, negative = right. Meters, -1 to 1; lands within about 0.1 m. Safe while holding a box.",
          meters=METERS),
    _tool("pick_up_box", "Grasp skill: step up to the box most straight ahead (within about 1 m), squat, press it between both palms and stand up holding it."),
    _tool("put_down_box", "Grasp skill: squat and set the held box on the floor about 0.4 m in front of the robot, then stand up empty-handed."),
    {"name": "look", "description": "Get the current head-camera image.", "strict": True,
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
]
# list price per million tokens, claude-opus-5-5: input, cache write (5 min), cache read, output
PRICE = {"input": 4.0, "cache_write": 5.0, "cache_read": 0.20, "output": 20.0}
PICK_RANGE_M = 1.0
LANDMARKS = ("fridge", "coffee_machine", "stove")  # RoboCasa fixture-name prefixes; the sink ray passes through its cabinet


class Robot:
    """The simulated G1 plus everything a tool call needs; records video frames as it moves."""

    def __init__(self, layout, style, seed, out: Path, video_every=2, parcels=(), start=None):
        self.model, self.data, self.info = build("NavigateKitchen", layout=layout, style=style, seed=seed, parcels=parcels)
        self.body = G1Body(self.model, self.data,
                           Planner(SONIC_WEIGHTS / "planner_sonic.onnx"),
                           SonicTracker(SONIC_WEIGHTS / "model_encoder.onnx", SONIC_WEIGHTS / "model_decoder.onnx"),
                           *(start or self.info["start"]))
        self.r = mujoco.Renderer(self.model, 720, 1280)  # the one GL context (GPU memory is shared with Alpamayo)
        self.nav = Navigator(self.body, self.data, self.r)
        self.out = out
        (out / "frames").mkdir(parents=True, exist_ok=True)
        (out / "nav").mkdir(exist_ok=True)
        self.npred = 0
        self.events = open(out / "events.jsonl", "a")
        self.frame, self.tick, self.every = 0, 0, video_every
        self.states, self.forces = [], []  # per video frame: qpos, palm forces on the box (N) -> render_chase, film
        floor = [i for i in range(self.model.ngeom)
                 if self.model.geom(i).name.startswith("floor") and self.model.geom(i).name.endswith("_vis")]
        self.center = self.data.geom_xpos[floor, :2].mean(0) if floor else self.data.qpos[self.body.qa:self.body.qa + 2].copy()
        self.cam_az = None
        self.vis, self.vis_nowalls = scene_option(), scene_option(walls=False)
        self.half = np.array(PARCEL_HALF)
        self.boxes = [parcel_name(i) for i in range(len(parcels))]
        self.grips = {n: Grip(self.model, self.data, n) for n in self.boxes}
        self.hands = Hands(self.body, self.on_frame, self.grips[self.boxes[0]] if self.boxes else None)
        self.carry, self.held, self.plan = None, None, None
        self.landmarks = self._landmarks()

    def _landmarks(self):
        """Middle of each landmark fixture's front face and the heading that faces it: RoboCasa's
        standing spot, pushed forward to the first surface. Run m5 lost the fridge after backing a
        box out of an alcove (head camera only) and walked it into a counter; a real G1 has a lidar
        map for this. Here the map comes from the simulator."""
        out, gid = {}, np.zeros(1, np.int32)
        for key in LANDMARKS:
            name = next((n for n in sorted(self.info["spots"]) if n.startswith(key)), None)
            if name is None:
                continue
            x, y, yaw = self.info["spots"][name]
            d = mujoco.mj_ray(self.model, self.data, np.array([x, y, 0.6]), np.array([math.cos(yaw), math.sin(yaw), 0.0]),
                              np.array([1, 1, 0, 0, 0, 0], np.uint8), 1, -1, gid)
            d = d if 0 < d < 1.5 else 0.0
            out[key.replace("_", " ")] = (x + d * math.cos(yaw), y + d * math.sin(yaw), yaw)
        return out

    def localize(self) -> str:
        x0, y0, yaw0 = self.body.xy_yaw
        wrap = lambda a: math.degrees((a + math.pi) % (2 * math.pi) - math.pi)  # noqa: E731
        parts = []
        for name, (x, y, yaw) in self.landmarks.items():
            b = wrap(math.atan2(y - y0, x - x0) - yaw0)
            parts.append(f"{name} {math.hypot(x - x0, y - y0):.1f} m, {abs(b):.0f} degrees "
                         f"{'left' if b > 0 else 'right'} (square on: turn {wrap(yaw - yaw0):+.0f})")
        return "Localization: " + "; ".join(parts) + "."

    def box_pose(self, name=None):
        b = self.model.body(name or self.held).id
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def nearest_box(self):
        """The box pick_up_box goes for: the one most straight ahead, then the nearest; 2 m per rad
        of bearing. At 0.5 m per rad run m1 re-picked the box it had already set down 35 degrees to
        the right instead of the one Claude faced, 0.4 m farther. Returns (score, dist, deg, name)."""
        x0, y0, yaw0 = self.body.xy_yaw
        best = None
        for n in self.boxes:
            pos, _ = self.box_pose(n)
            d = math.hypot(pos[0] - x0, pos[1] - y0)
            off = (math.atan2(pos[1] - y0, pos[0] - x0) - yaw0 + math.pi) % (2 * math.pi) - math.pi
            if n != self.held and (best is None or d + 2.0 * abs(off) < best[0]):
                best = (d + 2.0 * abs(off), d, math.degrees(off), n)
        return best

    def box_ahead(self, reach=0.8, half_width=0.35):
        """Distance to a box on the floor in the robot's way (within ``reach`` ahead), else None. Reads
        the simulator, standing in for the depth check a real robot would make."""
        x0, y0, yaw0 = self.body.xy_yaw
        c, s = math.cos(yaw0), math.sin(yaw0)
        for n in self.boxes:
            if n == self.held:
                continue
            dx, dy = self.box_pose(n)[0][:2] - (x0, y0)
            fwd, side = c * dx + s * dy, -s * dx + c * dy
            if 0 < fwd < reach and abs(side) < half_width:
                return fwd
        return None

    def on_predict(self, img, w, pose):
        """One Alpamayo prediction: what it saw and the 8 waypoints it planned, in the world frame."""
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        Image.fromarray(img).resize((480, 480)).save(self.out / "nav" / f"n{self.npred:03d}.jpg", quality=90)
        self.log("nav_pred", k=self.npred, pose=[x, y, yaw], waypoints=np.round(np.asarray(w, float), 3).tolist(),
                 world=[[round(x + c * fx - s * fy, 3), round(y + s * fx + c * fy, 3)] for fx, fy, _ in np.asarray(w, float)])
        self.npred += 1

    def log(self, kind, **kw):
        self.events.write(json.dumps({"frame": self.frame, "t": time.time(), "kind": kind, **kw}, default=str) + "\n")
        self.events.flush()

    # video: camera on the room-centre side of the robot (cabinets line the walls) + head camera
    def on_frame(self):
        self.tick += 1
        if self.tick % self.every:
            return
        x, y, yaw = self.body.xy_yaw
        dx, dy = x - self.center[0], y - self.center[1]
        az = math.atan2(dy, dx) if math.hypot(dx, dy) > 0.3 else yaw  # MuJoCo azimuth = viewing direction
        az += math.radians(25)
        self.cam_az = az if self.cam_az is None else self.cam_az + 0.04 * ((az - self.cam_az + math.pi) % (2 * math.pi) - math.pi)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [x, y, 0.95]
        cam.distance, cam.azimuth, cam.elevation = self._clear_distance(x, y, self.cam_az, -35, 2.4), math.degrees(self.cam_az), -35
        self.r.update_scene(self.data, camera=cam, scene_option=self.vis_nowalls)
        Image.fromarray(self.r.render()).save(self.out / "frames" / f"c{self.frame:06d}.jpg", quality=90)
        self.r.update_scene(self.data, camera="g1/head", scene_option=self.vis)
        Image.fromarray(self.r.render()).resize((640, 360)).save(self.out / "frames" / f"h{self.frame:06d}.jpg", quality=90)
        self.states.append(self.data.qpos.copy())
        g = self.hands.grip_ctl
        f = g.palm_forces() if g is not None else {"left": 0.0, "right": 0.0}
        self.forces.append((f["left"], f["right"]))
        self.frame += 1

    def _clear_distance(self, x, y, az, el_deg, dist):
        """Pull the camera in front of the first kitchen surface between it and the robot."""
        el = math.radians(el_deg)
        back = np.array([-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)])
        start = np.array([x, y, 0.95]) + 0.45 * back  # outside the robot's own body
        geomid = np.zeros(1, np.int32)
        groups = np.array([0, 1, 0, 0, 0, 0], np.uint8)  # visual geoms; walls (group 3) are hidden anyway
        hit = mujoco.mj_ray(self.model, self.data, start, back, groups, 1, -1, geomid)
        return dist if hit < 0 else max(0.8, min(dist, 0.45 + hit - 0.15))

    def head_jpeg(self) -> str:
        self.r.update_scene(self.data, camera="g1/head", scene_option=self.vis)
        buf = io.BytesIO()
        Image.fromarray(self.r.render()).resize((800, 450)).save(buf, "JPEG", quality=85)
        return base64.standard_b64encode(buf.getvalue()).decode()

    def run_tool(self, name, args) -> str:
        x0, y0, yaw0 = self.body.xy_yaw
        if name == "plan":
            self.plan = [dict(s) for s in args["steps"]]
            self.log("plan", steps=self.plan)
            return f"Plan set: {len(self.plan)} steps."
        if name != "look" and self.plan is None:
            raise ValueError("Call plan first.")
        if name == "navigate":
            if self.carry is not None:
                raise ValueError("The navigation model's camera is at chest height and the held box "
                                 "blocks it. Steer with turn and walk, using the head camera.")
            ahead = self.box_ahead()
            if ahead is not None:  # run m2: Alpamayo walked straight through a box set down 0.4 m ahead
                raise ValueError(f"A box is on the floor {ahead:.1f} m straight ahead. Alpamayo walks forward "
                                 "and would run into it: back up or turn first.")
            status, n = self.nav.go(args["instruction"], on_frame=self.on_frame, on_predict=self.on_predict)
            note = {"stopped": "The navigation model stopped (it judged the goal reached)",
                    "max_predictions": "The navigation model ran out of steps without stopping",
                    "fell": "The robot fell"}[status] + f" after {n} predictions."
        elif name == "turn":
            deg = max(-180.0, min(180.0, float(args["degrees"])))
            ok = self.body.turn_to(yaw0 + math.radians(deg), on_frame=self.on_frame)
            note = f"Asked to turn {deg:+.0f} degrees." if ok else "The robot fell."
        elif name == "walk":
            m = max(-1.0, min(1.0, float(args["meters"])))
            ok = self.body.walk_to(x0 + m * math.cos(yaw0), y0 + m * math.sin(yaw0), speed=0.35, tol=0.05,
                                   timeout_s=15, on_frame=self.on_frame, facing=yaw0 if m < 0 else None,
                                   brake=min(0.15 if m > 0 else 0.08, abs(m) / 2))  # lands within ~0.1 m (measured);
            # a fixed 0.15 brake + 0.05 tol never started a 0.2 m walk (run p4)
            if ok:
                ok = self.body.turn_to(yaw0, on_frame=self.on_frame)
            note = f"Asked to walk {m:+.2f} m." if ok else "The robot fell."
        elif name == "sidestep":
            m = max(-1.0, min(1.0, float(args["meters"])))
            # no brake: sideways steps stop within ~0.1 m on their own (measured 0.2-0.5 m, holding the box)
            ok = self.body.walk_to(x0 - m * math.sin(yaw0), y0 + m * math.cos(yaw0), speed=0.3, tol=0.05,
                                   timeout_s=15, on_frame=self.on_frame, facing=yaw0) \
                and self.body.turn_to(yaw0, on_frame=self.on_frame)
            note = f"Asked to sidestep {m:+.2f} m." if ok else "The robot fell."
        elif name == "pick_up_box":
            if not self.boxes:
                raise ValueError("There is no box in this kitchen.")
            if self.carry is not None:
                raise ValueError("The robot is already holding a box.")
            _, dist, deg, box = self.nearest_box()
            if abs(deg) > 60:
                raise ValueError(f"No box ahead; the nearest one is {abs(deg):.0f} degrees to the "
                                 f"{'left' if deg > 0 else 'right'}. Turn to face it first.")
            if dist > PICK_RANGE_M:  # longer walks are the navigation model's job
                raise ValueError(f"The nearest box is {dist:.2f} m away; pick_up_box reaches {PICK_RANGE_M:.2f} m. Get closer first.")
            pos, R = self.box_pose(box)
            if R[2, 2] < 0.9:
                raise ValueError("The box is lying on its side. The robot can only pick it up standing upright.")
            self.held, self.hands.grip_ctl = box, self.grips[box]
            ax, ay, ayaw = approach_pose(pos, R, (x0, y0))
            sx, sy, _ = approach_pose(pos, R, (x0, y0), dist=0.65)  # full strides would kick the box
            ok = self.body.walk_to(sx, sy, speed=0.3, tol=0.1, timeout_s=15, on_frame=self.on_frame) \
                and self.body.turn_to(ayaw, on_frame=self.on_frame) \
                and step_to(self.body, ax, ay, ayaw, self.on_frame)
            self.log("approach", target=[ax, ay, ayaw], reached=list(self.body.xy_yaw))
            self.carry = pick_box(self.hands, self.box_pose, self.half, ayaw) if ok else None
            self.log("grip", box_name=box, forces=getattr(self.hands.grip_ctl, "forces", None),
                     palms={k: self.data.site_xpos[v].round(3).tolist() for k, v in self.hands.palm.items()},
                     box=self.box_pose()[0].round(3).tolist(), pelvis=list(self.body.xy_yaw))
            if self.carry is None:
                self.held = None
                moved = math.hypot(*(self.box_pose(box)[0][:2] - pos[:2]))
                pos, R = self.box_pose(box)
                note = "The robot fell." if self.body.fallen else \
                    (f"The grip failed; the robot's feet pushed the box {moved:.2f} m and it is still on the floor, "
                     f"{'upright: back up a little and try again' if R[2, 2] > 0.9 else 'lying on its side'}.")
            else:
                note = (f"Picked up the box that was {dist:.1f} m away, {abs(deg):.0f} degrees "
                        f"{'left' if deg > 0 else 'right'} of straight ahead. The robot is standing and holding it.")
        elif name == "put_down_box":
            if self.carry is None:
                raise ValueError("The robot is not holding a box.")
            ok = place_box(self.hands, self.carry, yaw0, self.box_pose, self.half)
            pos, R = self.box_pose()
            self.log("placed", box_name=self.held, box=pos.round(3).tolist(), upright=bool(R[2, 2] > 0.9))
            self.carry, self.held = None, None
            box = "upright on the floor" if R[2, 2] > 0.9 else "on the floor but tipped over"
            note = f"The box is {box} and the robot is standing." if ok else "The robot fell."
        elif name == "look":
            note = "Current view."
        else:
            raise ValueError(f"unknown tool {name}")
        if name in ("turn", "walk", "sidestep") and self.carry is not None and not holding(self.hands, self.box_pose, self.half):
            let_go(self.hands)
            pos, R = self.box_pose()
            self.carry, self.held = None, None
            self.log("drop", box=pos.round(3).tolist())
            note += (" The box was knocked out of the robot's hands while it moved and is now "
                     f"{'upright' if R[2, 2] > 0.9 else 'lying on its side'} on the floor.")
        x, y, yaw = self.body.xy_yaw
        moved = math.hypot(x - x0, y - y0)
        turned = math.degrees((yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi)
        if name != "look":
            note += f" Moved {moved:.2f} m, turned {turned:+.0f} degrees in total."
        return note


def run(task, layout, style, seed, out: Path, effort="medium", parcels=(), start=None):
    out.mkdir(parents=True, exist_ok=True)
    robot = Robot(layout, style, seed, out, parcels=parcels, start=start)
    robot.log("task", text=task, layout=robot.info["layout"], style=robot.info["style"], seed=seed,
              parcels=list(parcels), start=start)  # everything replay.py / render_chase.py need
    robot.body.stand(0.5, on_frame=robot.on_frame)
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": robot.head_jpeg()}},
        {"type": "text", "text": f"Task: {task}\nThe image is the robot's current head-camera view.\n{robot.localize()}"}]}]
    usage = dict.fromkeys(PRICE, 0)
    for turn in range(MAX_TURNS):
        try:
            resp = client.beta.messages.create(
                model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
                thinking={"type": "adaptive", "display": "updates"},
                output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01", "thinking-display-updates-2026-08-18"],
                fallbacks="default",
                cache_control={"type": "ephemeral"},  # each turn re-sends the whole episode, images included
            )
        except anthropic.APIStatusError as e:
            robot.log("api_error", status=e.status_code, message=e.message)
            raise
        u = resp.usage
        usage["input"] += u.input_tokens
        usage["cache_write"] += u.cache_creation_input_tokens or 0
        usage["cache_read"] += u.cache_read_input_tokens or 0
        usage["output"] += u.output_tokens
        messages.append({"role": "assistant", "content": resp.content})  # unchanged, thinking included
        for b in resp.content:
            if b.type == "thinking" and b.thinking.strip():
                robot.log("claude_update", text=b.thinking.strip())
            elif b.type == "text" and b.text.strip():
                robot.log("claude_text", text=b.text.strip())
        if resp.stop_reason == "refusal":
            robot.log("refusal", details=str(resp.stop_details))
            break
        if resp.stop_reason != "tool_use":
            break
        results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            robot.log("tool", name=b.name, input=b.input)
            try:
                note = robot.run_tool(b.name, b.input)
                robot.log("tool_result", name=b.name, text=note)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": robot.head_jpeg()}},
                    {"type": "text", "text": f"{note}\n{robot.localize()}"}]})
            except Exception as e:  # report to Claude, keep the episode going
                robot.log("tool_error", name=b.name, text=str(e))
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": str(e), "is_error": True})
            if robot.body.fallen:
                break
        messages.append({"role": "user", "content": results})
        if robot.body.fallen:
            robot.log("fell")
            break
    robot.body.stand(1.0, on_frame=robot.on_frame)
    cost = sum(usage[k] * PRICE[k] for k in PRICE) / 1e6
    robot.log("end", usage=usage, cost_usd=round(cost, 4), turns=turn + 1, pose=list(robot.body.xy_yaw),
              boxes={n: robot.box_pose(n)[0].round(3).tolist() for n in robot.boxes})
    np.save(out / "states.npy", np.array(robot.states))
    np.save(out / "forces.npy", np.array(robot.forces))
    robot.nav.close()
    robot.r.close()
    return usage


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--layout", type=int, default=52)
    ap.add_argument("--style", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--out", type=Path, default=Path("runs") / time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--parcel", action="append", default=[], help="x,y,yaw of a cardboard box on the floor (repeat for more)")
    ap.add_argument("--start", help="x,y,yaw of the robot (default: the kitchen's own start)")
    a = ap.parse_args()
    xyz = lambda v: tuple(float(t) for t in v.split(",")) if v else None  # noqa: E731
    print(run(a.task, a.layout, a.style, a.seed, a.out, a.effort, [xyz(p) for p in a.parcel], xyz(a.start)))
