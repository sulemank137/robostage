"""An empty stage (a floor, a sky and lights, for any robot plugin) and a table stage on it.

    from robostage.registry import load
    model, data, info = load("stages", "floor")(robot="robojudo_h1")
"""
import mujoco

from .registry import load


def build(robot="g1", props=(), **_):
    """robot: a robots plugin name, or a function that attaches a robot to a MjSpec. props:
    functions that add things to the spec before the robot (a table, a box)."""
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.95, 0.98], rgb2=[0.55, 0.62, 0.72], width=512, height=512)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.82, 0.84, 0.88], rgb2=[0.74, 0.77, 0.82], width=512, height=512)
    mat = spec.add_material(name="floor", texrepeat=[8, 8], reflectance=0.08)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor",
                            group=1)  # drawn by visuals-only renders (collision geoms are group 0)
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], directional=True, diffuse=[0.7, 0.7, 0.7])
    spec.worldbody.add_light(pos=[2, -2, 3], dir=[-0.5, 0.5, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    for add in props:
        add(spec)
    (load("robots", robot) if isinstance(robot, str) else robot)(spec)
    model = spec.compile()
    return model, mujoco.MjData(model), {"stage": "floor"}


TABLE_TOP = 0.72  # m; a G1 standing at the table grips a box on it without squatting
TABLE_BOX = (0.09, 0.13, 0.09)  # m, half sizes: 18 x 26 x 18 cm; the palms press its two 18 x 18 cm ends, 26 cm apart


def table(robot="g1", box=(0.40, 0.0, 0.0), **_):
    """The floor with a table in front of the robot (which starts at the origin facing +x) and a
    0.4 kg box on it. box: its centre (x, y) and yaw. info: the box body name, half sizes and the
    table top height."""
    from .kitchen import _add_parcel

    x, y, yaw = box

    def add(spec):
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.45, TABLE_TOP / 2],
                                pos=[0.53, 0, TABLE_TOP / 2], rgba=[0.75, 0.72, 0.68, 1], friction=[1.0, 0.1, 0.001], group=1)
        _add_parcel(spec, x, y, yaw, name="box", half=TABLE_BOX, z=TABLE_TOP, com_z=TABLE_BOX[2])

    model, data, _ = build(robot, props=(add,))
    return model, data, {"stage": "table", "start": (0.0, 0.0, 0.0), "box": "box", "box_half": TABLE_BOX,
                         "table_top": TABLE_TOP}
