"""RoboStage plugins: robots, stages, controllers, navigators, skills and orchestrators.

A plugin is any installed Python package that declares entry points in these groups, the way
this repository's pyproject.toml declares the built-ins:

    [project.entry-points."robostage.stages"]
    dance_floor = "my_package.stage:build"

    python -m robostage.registry        # list what is installed
"""
from importlib.metadata import entry_points

KINDS = ("robots", "stages", "controllers", "navigators", "skills", "orchestrators")


def installed(kind):
    """name -> entry point, for one kind of plugin."""
    return {ep.name: ep for ep in entry_points(group=f"robostage.{kind}")}


def load(kind, name):
    eps = installed(kind)
    if name not in eps:
        raise KeyError(f"no {kind} plugin {name!r}; installed: {', '.join(sorted(eps)) or 'none'}")
    return eps[name].load()


if __name__ == "__main__":
    for kind in KINDS:
        eps = installed(kind)
        print(f"{kind:14s}" + ("  ".join(f"{n} ({ep.value})" for n, ep in sorted(eps.items())) or "-"))
