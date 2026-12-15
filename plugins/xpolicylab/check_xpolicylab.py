"""End-to-end check of the XPolicyLab bridge, no GPU policy needed: start XPolicyLab's demo_policy
server (it answers every observation with zero joint targets in 2-step chunks), run it on the G1 on
the floor stage for 3 s, and check that the G1 stays up and its arms reach the zero pose.

    MUJOCO_GL=egl python plugins/xpolicylab/check_xpolicylab.py      # from the repo root, ~1 min
"""
import socket

from robostage_xpolicylab import run, serve, wait_port

with socket.socket() as s:
    s.bind(("localhost", 0))
    port = s.getsockname()[1]
server = serve("demo_policy", port, log="runs/xpolicylab/demo_server.log")
try:
    wait_port("localhost", port, proc=server)
    r = run("demo_policy", f"ws://localhost:{port}", "hold both arms down", seconds=3.0,
            out="runs/xpolicylab/check_demo.mp4", size="640x360")
finally:
    server.kill()
assert r["steps"] == 90 and not r["fallen"], r
assert max(map(abs, r["arm_goal"])) == 0.0, r  # the demo policy's targets arrived
assert r["arm_error_rad"] < 0.15, r  # and the arms followed them
calls = open("runs/xpolicylab/demo_server.log").read().count("[Model] Generated action")
assert calls == 45, calls  # 90 control steps / 2-step chunks: every action came from the server
print("OK", {k: r[k] for k in ("steps", "seconds", "fallen", "pelvis_z", "arm_error_rad")}, "get_action calls", calls)
