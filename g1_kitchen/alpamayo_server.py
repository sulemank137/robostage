"""Alpamayo 2 Edge Robotics as a local waypoint server (run with Alpamayo's own .venv, Python 3.12).

The kitchen sim (Python 3.11, RoboCasa pins) sends front-camera frames as the robot moves and
asks for waypoints; this process keeps the episode's frames and picks the history the policy
was trained with. Weights are NOT part of this repo: download them from Hugging Face
(nvidia/Alpamayo2-Edge-Robotics, NVIDIA non-commercial licence).

    third_party/alpamayo2-edge-robotics/.venv/bin/python -m g1_kitchen.alpamayo_server MODEL_DIR
"""
import sys
import time
from multiprocessing.connection import Listener

from alpamayo2_edge_robotics.policy import WaypointPolicy
from alpamayo2_edge_robotics.prompt import history_frame_indices

from g1_kitchen.ipc import ADDRESS, AUTHKEY


def main(model_dir):
    policy = WaypointPolicy(model_dir)
    frames = []
    print(f"alpamayo ready on {ADDRESS}", flush=True)
    with Listener(ADDRESS, authkey=AUTHKEY) as listener:
        while True:
            with listener.accept() as conn:
                while True:
                    try:
                        req = conn.recv()
                    except EOFError:
                        break
                    if req.get("reset"):
                        frames.clear()
                    frames.extend(req.get("frames", []))
                    if "goal" not in req:
                        conn.send(None)
                        continue
                    idx = history_frame_indices(len(frames) - 1)
                    t = time.time()
                    w = policy.predict(goal=req["goal"], frames=[frames[i] for i in idx],
                                       frame_indices=idx, embodiment="indoor", seed=req.get("seed"))
                    print(f"predict {len(idx)} frames {time.time() - t:.2f}s", flush=True)
                    conn.send(w)


if __name__ == "__main__":
    main(sys.argv[1])
