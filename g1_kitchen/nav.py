"""Language navigation: Alpamayo predicts waypoints from the G1's nav camera, SONIC walks them.

Step rule is NVIDIA's (vlnce_eval.runner.adapter.moving_segments): follow the first four
moving segments of each prediction; a prediction with none means STOP.
"""
from __future__ import annotations

import math
from multiprocessing.connection import Client


from vlnce_eval.runner.adapter import moving_segments

from .ipc import ADDRESS, AUTHKEY
from .kitchen import scene_option

VIS = scene_option()

RECORD_M, RECORD_RAD = 0.25, math.radians(15)  # one frame per discrete step, as in training


class Navigator:
    def __init__(self, body, data, renderer):
        """``renderer``: the app's one shared mujoco.Renderer, 720 px tall (one GL context, one
        copy of the kitchen textures on the GPU)."""
        self.body, self.data, self.r = body, data, renderer
        self.conn = Client(ADDRESS, authkey=AUTHKEY)
        self.last = None

    def _frame(self):
        """720x720 nav view = centre crop of the 720-tall render (same pinhole, fovy 120)."""
        self.r.update_scene(self.data, camera="g1/nav", scene_option=VIS)
        img = self.r.render()
        c = img.shape[1] // 2
        return img[:, c - 360 : c + 360].copy()

    def _maybe_record(self, pending):
        x, y, yaw = self.body.xy_yaw
        lx, ly, lyaw = self.last
        if math.hypot(x - lx, y - ly) >= RECORD_M or abs((yaw - lyaw + math.pi) % (2 * math.pi) - math.pi) >= RECORD_RAD:
            pending.append(self._frame())
            self.last = (x, y, yaw)

    def go(self, instruction, max_predictions=25, on_frame=None, seed=0, on_predict=None):
        """Walk until Alpamayo says STOP. Returns (status, predictions_used). on_predict(image,
        waypoints, pose) gets the last nav frame Alpamayo saw, its 8 waypoints (x, y, yaw in the
        robot frame at ``pose``) and the robot's world pose, once per prediction."""
        self.last = self.body.xy_yaw
        pending = [self._frame()]
        reset = True

        def tick():
            self._maybe_record(pending)
            if on_frame:
                on_frame()

        for n in range(1, max_predictions + 1):
            self.conn.send({"reset": reset, "frames": pending[:], "goal": instruction, "seed": seed + n})
            seen = pending[-1]
            reset, pending[:] = False, []
            w = self.conn.recv()
            if on_predict:
                on_predict(seen, w, self.body.xy_yaw)
            segs = moving_segments(w)
            if not segs:
                return "stopped", n
            fx, fy, fyaw = (float(v) for v in w[segs[-1][0]])
            x, y, yaw = self.body.xy_yaw
            c, s = math.cos(yaw), math.sin(yaw)
            ok = True
            if math.hypot(fx, fy) >= 0.05:
                ok = self.body.walk_to(x + c * fx - s * fy, y + s * fx + c * fy, tol=0.1, timeout_s=4, on_frame=tick)
            if ok:
                ok = self.body.turn_to(yaw + fyaw, on_frame=tick)
            if not ok:
                return "fell", n
            pending.append(self._frame())  # the view the next prediction starts from
            self.last = self.body.xy_yaw
        return "max_predictions", max_predictions

    def close(self):
        self.conn.close()
