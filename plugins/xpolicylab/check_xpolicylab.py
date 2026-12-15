"""End-to-end check of the XPolicyLab plugin, no GPU policy needed.
1. Bridge: start XPolicyLab's demo_policy server (it answers every observation with zero joint
   targets in 2-step chunks), run it on the G1 on the floor stage for 3 s: the G1 stays up and its
   arms reach the zero pose.
2. Recording: record one expert table lift, read it back with XPolicyLab's own loaders, and replay
   its actions: the box rises as far as it did when it was recorded.

    MUJOCO_GL=egl python plugins/xpolicylab/check_xpolicylab.py      # from the repo root, ~40 s
"""
import socket
import tempfile

from robostage_xpolicylab import record, replay, run, serve, wait_port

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

with tempfile.TemporaryDirectory() as tmp:
    rec = record(episodes=1, out=tmp)
    assert rec["saved"] == 1, rec
    from XPolicyLab.utils.load_file import load_hdf5
    from XPolicyLab.utils.process_data import decode_image_bit, get_robot_action_dim_info, pack_robot_state

    path = f"{tmp}/episode_0000000.hdf5"
    ep, info = load_hdf5(path), get_robot_action_dim_info("robostage_g1")
    state = pack_robot_state(ep, "joint", info, source_type="dataset", state_type="state")
    action = pack_robot_state(ep, "joint", info, source_type="dataset", state_type="action")
    frames = [decode_image_bit(ep["vision"][k]["colors"][0]) for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")]
    frame = frames[0]
    assert state.shape == action.shape == (240, 16) and all(f.shape == (480, 640, 3) for f in frames), (state.shape, frame.shape)
    assert ep["_attrs"]["sim"] == 1, ep["_attrs"]  # a boolean: ACT's loader rejects anything else
    rp = replay(path)
    assert abs(rp["lift_m"] - rp["recorded_lift_m"]) < 0.005 and rp["lift_m"] >= 0.06, rp
print("OK record", {"state": state.shape, "frame": frame.shape, "recorded_lift_m": rp["recorded_lift_m"],
                   "replayed_lift_m": rp["lift_m"]})
