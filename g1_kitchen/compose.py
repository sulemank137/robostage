"""Cut a run directory (events.jsonl + frames/) into an mp4 with captions.

    python -m g1_kitchen.compose runs/r1_coffee [runs/r2 ...] -o demo.mp4

Frames are 15 per simulated second, so the robot moves in real time. Claude's decisions take no
simulated time, so each new Claude note freezes the frame for HOLD_S to make it readable.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS, HOLD_S = 1280, 720, 15, 2.8
SPEED = 1
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CLAUDE, ALPAMAYO, SONIC, GRASP = (217, 119, 87), (118, 185, 0), (90, 160, 255), (220, 60, 60)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def chip(d, xy, text, color, size=18):
    f = font(size, True)
    x, y = xy
    w = d.textlength(text, font=f)
    d.rounded_rectangle([x, y, x + w + 20, y + size + 12], 8, fill=color)
    d.text((x + 10, y + 5), text, font=f, fill=(255, 255, 255))
    return x + w + 28


def action_text(ev):
    n, a = ev["name"], ev["input"]
    if n == "navigate":
        return ALPAMAYO, "ALPAMAYO 2 EDGE", f'"{a["instruction"]}"'
    if n == "turn":
        return SONIC, "SONIC WBC", f"turn {a['degrees']:+.0f} deg"
    if n == "walk":
        return SONIC, "SONIC WBC", f"walk {a['meters']:+.2f} m"
    if n == "sidestep":
        return SONIC, "SONIC WBC", f"sidestep {a['meters']:+.2f} m"
    if n in ("pick_up_box", "put_down_box"):
        return GRASP, "GRASP SKILL", n.replace("_", " ")
    if n == "plan":
        return CLAUDE, "CLAUDE", f"plan: {len(a['steps'])} steps"
    return (120, 120, 120), "CAMERA", "look"


def card(lines, sub=None):
    im = Image.new("RGB", (W, H), (18, 20, 24))
    d = ImageDraw.Draw(im)
    y = 230
    for text, size, color in lines:
        f = font(size, True)
        d.text(((W - d.textlength(text, font=f)) / 2, y), text, font=f, fill=color)
        y += size + 22
    if sub:
        f = font(18)
        for line in sub:
            d.text(((W - d.textlength(line, font=f)) / 2, H - 70), line, font=f, fill=(150, 150, 150))
    return im


def frame(run: Path, i, task, note, action):
    im = Image.open(run / "frames" / f"c{i:06d}.jpg").convert("RGB").resize((W, H))
    head = Image.open(run / "frames" / f"h{i:06d}.jpg").convert("RGB").resize((384, 216))
    d = ImageDraw.Draw(im, "RGBA")
    # head-camera inset
    d.rectangle([W - 384 - 22, 14, W - 14, 14 + 216 + 34], fill=(0, 0, 0, 170))
    im.paste(head, (W - 384 - 18, 18))
    d.text((W - 384 - 14, 18 + 216 + 6), "G1 head camera: all Claude sees", font=font(15), fill=(230, 230, 230))
    # task
    d.rounded_rectangle([14, 14, 30 + d.textlength(f"Task: {task}", font=font(20, True)), 52], 8, fill=(0, 0, 0, 170))
    d.text((22, 22), f"Task: {task}", font=font(20, True), fill=(255, 255, 255))
    if SPEED > 1:
        d.text((22, 60), f"walking shown {SPEED}x", font=font(15), fill=(220, 220, 220))
    # bottom band: Claude's note + current action
    d.rectangle([0, H - 150, W, H], fill=(0, 0, 0, 185))
    x = chip(d, (18, H - 140), "CLAUDE (planner)", CLAUDE)
    if note:
        for k, line in enumerate(textwrap.wrap(note, 105)[:3]):
            d.text((24, H - 102 + 30 * k), line, font=font(20), fill=(255, 255, 255))
    if action:
        color, who, what = action
        x = chip(d, (x + 12, H - 140), who, color)
        d.text((x, H - 135), what, font=font(19, True), fill=color)
    return im


def compose(runs, out: Path, speed=1):
    global SPEED
    SPEED = speed
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS),
                           "-i", "-", "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)],
                          stdin=subprocess.PIPE)
    put = lambda im, n=1: [im.save(ff.stdin, "JPEG", quality=92) for _ in range(n)]
    put(card([("A humanoid robot that plans with Claude", 40, (255, 255, 255)),
              ("Claude plans  ·  NVIDIA Alpamayo 2 Edge navigates  ·  NVIDIA SONIC walks", 24, (200, 200, 200)),
              ("Unitree G1 in a RoboCasa kitchen, MuJoCo simulation", 22, (150, 150, 150))]), int(3.5 * FPS))
    for run in runs:
        events = [json.loads(l) for l in open(run / "events.jsonl")]
        task = next(e["text"] for e in events if e["kind"] == "task")
        nframes = len(list((run / "frames").glob("c*.jpg")))
        by_frame = {}
        for e in events:
            by_frame.setdefault(e["frame"], []).append(e)
        note, action = None, None
        for i in range(nframes):
            for e in by_frame.get(i, []):
                if e["kind"] in ("claude_text", "claude_update"):
                    note, action = e["text"], None
                    put(frame(run, i, task, note, None), int(HOLD_S * FPS))
                elif e["kind"] == "tool":
                    action = action_text(e)
            if i % speed == 0:  # movement plays ``speed`` x faster; Claude holds stay real-time
                put(frame(run, i, task, note, action))
        put(frame(run, nframes - 1, task, note, None), int(1.5 * FPS))
    put(card([("Claude: task planning from the robot's camera", 26, CLAUDE),
              ("Alpamayo 2 Edge: language -> waypoints", 26, ALPAMAYO),
              ("SONIC: waypoints -> 29 joints at 50 Hz", 26, SONIC)],
             ["Simulation. Alpamayo 2 Edge Robotics weights: NVIDIA non-commercial licence, research use."]),
        int(4 * FPS))
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("demo.mp4"))
    ap.add_argument("--speed", type=int, default=2, help="movement speed-up (shown on screen)")
    a = ap.parse_args()
    compose(a.runs, a.out, a.speed)
