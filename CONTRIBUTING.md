# Contributing to RoboStage

RoboStage is a harness: the tools, guards and checks around the models that run a humanoid.
Contributions welcome: a robot, a stage, a controller, a navigator, a skill or an orchestrator as a
plugin, a fix for one of the open problems below, or a new guard that stops a failure you hit.

## Open problems

Good places to start. Each points at the code and at the run where it showed up.

- **The knee touch in the squat.** In most squats at the 0.34 m stand-off the left knee grazes the
  box, and in run m7 it knocked the box onto its side ([run table](docs/kitchen_mission.md#the-runs-behind-the-video)).
  Code: `pick_box` and `STAND_OFF_M` in `robostage/skills.py`. Reproduce with the approach sweep in
  the docstring of `check_pick.py`.
- **Another orchestrator on the same tools.** Claude's tools (`navigate`, `turn`, `walk`,
  `sidestep`, `pick_up_box`, `put_down_box`, ...) are defined with `_tool(...)` in
  `robostage/agent.py`. Run a different model on them, register it under `robostage.orchestrators`,
  and report the same numbers as run m6: turns, cost, time and whether both boxes ended upright.
- **XPolicyLab end-effector actions.** The plugin sends `joint` actions only; `ee` poses are not
  wired yet ([docs/xpolicylab.md](docs/xpolicylab.md)).
- **RoboJuDo in the kitchen.** The plugin needs the robot to be the stage's only jointed body, so
  it runs on `floor` only ([docs/robojudo.md](docs/robojudo.md)).
- **A policy trained on the recorded G1 episodes.** The XPolicyLab plugin records G1 table lifts in
  XPolicyLab's format; no policy has been fine-tuned on them yet.

## Write a plugin

A plugin is any installed Python package that declares entry points in RoboStage's groups:
`robostage.robots`, `robostage.stages`, `robostage.controllers`, `robostage.navigators`,
`robostage.skills`, `robostage.orchestrators`.

```toml
# your package's pyproject.toml
[project.entry-points."robostage.stages"]
dance_floor = "my_package.stage:build"
```

```bash
pip install -e .
python -m robostage.registry      # your plugin should appear in its group
```

What each kind receives and returns:

- **robots**: a function that takes a `mujoco.MjSpec` and attaches the robot to it
  (`robostage.scene:attach_g1`).
- **stages**: a function called with `robot=` (a robots plugin name, or an attach function) that
  returns `(model, data, info)` (`robostage.floor:build`, `robostage.floor:table`).
- **controllers, navigators, skills, orchestrators**: no shared interface yet. Copy the shape of
  the closest existing one from the `python -m robostage.registry` list.

Two working plugins to copy from: [`plugins/robojudo`](plugins/robojudo) and
[`plugins/xpolicylab`](plugins/xpolicylab). Each has one module, a `pyproject.toml` and a
check script.

## Adding a guard or a tool

Most guards in the kitchen tools came from a failed run (the right column of the
[run table](docs/kitchen_mission.md#the-runs-behind-the-video)). If you add one:

- Describe the run that failed in the pull request: the command, what happened, and the run's
  `events.jsonl` if it came from a mission.
- A tool that refuses should say why and what to do instead (how far away the box is, not just
  "failed").
- Add a check that fails without your change, like `check_pick.py --fail-grip`.

## Before you open a pull request

Run the checks that cover what you changed, from the repo root:

```bash
MUJOCO_GL=egl python check_pick.py                             # grasp skill, G1 body, boxes
MUJOCO_GL=egl python check_pick.py --fail-grip                 # a failed pick ends standing
MUJOCO_GL=egl python plugins/robojudo/check_robojudo.py        # RoboJuDo plugin
MUJOCO_GL=egl python plugins/xpolicylab/check_xpolicylab.py    # XPolicyLab plugin
```

Each exits non-zero on failure and prints `OK ...` on success. In the pull request, paste the
`OK` lines and name any check you did not run.

- Keep MuJoCo at 3.3.1 unless you re-measure: every number in the docs was measured on it.
- A number you add to the README or the docs must come from a run you did. Say which command
  produced it.
- Plugin-specific setup goes in its docs page under `docs/`, linked from the README.

## Licences

RoboStage's code is Apache-2.0 ([LICENSE](LICENSE)). Unless you state otherwise, a contribution
you submit is under the same licence (section 5 of the Apache License).

Before you add a dependency, model, dataset, motion file or asset:

- Check its licence first, and add a row to the [Licences](README.md#licences) table.
- Do not commit third-party code, weights or data. Install or download them from their source,
  pinned to a commit or revision, the way `setup_env.sh` and the plugin docs do.
- Say plainly if something is non-commercial (like the Alpamayo 2 weights) or has no clear
  licence. Leave out a file whose licence you cannot find.

## Questions and bugs

Open an issue with the command you ran, its output, your MuJoCo version and GPU, and the run
folder's `events.jsonl` if it came from a mission.
