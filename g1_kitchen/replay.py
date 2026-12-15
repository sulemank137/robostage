"""Replay a recorded run's tool calls without Claude and save the simulation state of every video
frame, so the run can be re-rendered from any camera (render_chase.py), plus each palm's measured
contact force on the box (forces.npy, N, left/right) for the film's force readout.

    MUJOCO_GL=egl python -m g1_kitchen.replay runs/c5_parcel --parcel 1.15,-0.95,1.5708 --start 2.4,-2.3,2.35

The replay is not bit-exact: ONNX Runtime's multithreaded kernels and Alpamayo on the GPU differ
between processes, so a replay drifts (run p6: a 0.5 m walk moved 0.40 m instead of 0.46 m, and the
pick that had failed then succeeded). It compares every tool result with the log and stops at the
first difference. The agent now saves states.npy and forces.npy during the live run, so
render_chase.py works on that directly; this is only for runs recorded before that.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .agent import Robot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--parcel")
    ap.add_argument("--start")
    a = ap.parse_args()
    ev = [json.loads(line) for line in open(a.run / "events.jsonl")]
    task = ev[0]
    xyz = lambda v: tuple(float(t) for t in v.split(",")) if v else None  # noqa: E731
    parcel = xyz(a.parcel) or (tuple(task["parcel"]) if task.get("parcel") else None)
    parcels = [parcel] if parcel else [tuple(p) for p in task.get("parcels", [])]
    start = xyz(a.start) or (tuple(task["start"]) if task.get("start") else None)
    out = a.run / "replay"
    robot = Robot(task["layout"], task["style"], task.get("seed", 0), out, parcels=parcels, start=start)
    states, forces = [], []
    grip = robot.hands.grip_ctl

    def record():  # same cadence as Robot.on_frame, state instead of pictures
        robot.tick += 1
        if robot.tick % robot.every == 0:
            states.append(robot.data.qpos.copy())
            f = grip.palm_forces() if grip is not None else {"left": 0.0, "right": 0.0}
            forces.append((f["left"], f["right"]))
            robot.frame += 1

    robot.on_frame = robot.hands.on_frame = record
    robot.body.stand(0.5, on_frame=record)
    results = iter(e for e in ev if e["kind"] in ("tool_result", "tool_error"))
    for e in (e for e in ev if e["kind"] == "tool"):
        try:
            got = robot.run_tool(e["name"], e["input"])
        except Exception as err:  # noqa: BLE001  (the agent reports these to Claude the same way)
            got = str(err)
        want = next(results)
        ok = got == want["text"]
        print(f"{'same' if ok else 'DIFF'}  frame {robot.frame:5d}/{want['frame']:5d}  {e['name']}: {got}", flush=True)
        if not ok or robot.frame != want["frame"]:
            raise SystemExit(f"replay diverged at {e['name']}: logged {want['text']!r}")
    robot.body.stand(1.0, on_frame=record)
    np.save(a.run / "states.npy", np.array(states))
    np.save(a.run / "forces.npy", np.array(forces))
    print(f"{len(states)} states -> {a.run / 'states.npy'}")
    robot.nav.close()


if __name__ == "__main__":
    main()
