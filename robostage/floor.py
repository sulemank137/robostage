"""An empty stage: a floor, a sky and lights, for any robot plugin.

    from robostage.registry import load
    model, data, info = load("stages", "floor")(robot="robojudo_h1")
"""
import mujoco

from .registry import load


def build(robot="g1", **_):
    """robot: a robots plugin name, or a function that attaches a robot to a MjSpec."""
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.95, 0.98], rgb2=[0.55, 0.62, 0.72], width=512, height=512)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.82, 0.84, 0.88], rgb2=[0.74, 0.77, 0.82], width=512, height=512)
    mat = spec.add_material(name="floor", texrepeat=[8, 8], reflectance=0.08)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor")
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], directional=True, diffuse=[0.7, 0.7, 0.7])
    spec.worldbody.add_light(pos=[2, -2, 3], dir=[-0.5, 0.5, -1], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    (load("robots", robot) if isinstance(robot, str) else robot)(spec)
    model = spec.compile()
    return model, mujoco.MjData(model), {"stage": "floor"}
