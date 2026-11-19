"""Themed MJCF building blocks, so every MuJoCo scene in the series looks the same.

Use ``themed(worldbody=...)`` to wrap a worldbody snippet into a complete model with
the dark skybox, floor, lighting, haze and an offscreen buffer large enough for the
SQUARE and WIDE render presets. For models you don't write yourself (vendor MJCF),
call ``apply_to_model(model)`` after loading and before creating a Renderer.

Materials available inside a themed model: ``floor``, ``accent``, ``fg``, ``muted``,
``panel``.
"""

from .theme import ACCENT, BG, FG, MUTED, PANEL, mjcf_rgba

OFFSCREEN = 1920  # covers SQUARE (1080x1080) and WIDE (720x1280)


def _rgb3(hex_color: str, scale: float = 1.0) -> str:
    r, g, b, _ = (float(x) for x in mjcf_rgba(hex_color).split())
    return f"{r * scale:.3f} {g * scale:.3f} {b * scale:.3f}"


THEMED_VISUAL = f"""
  <visual>
    <global offwidth="{OFFSCREEN}" offheight="{OFFSCREEN}" azimuth="135" elevation="-20"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.25 0.25 0.27" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/>
    <rgba haze="{mjcf_rgba(BG)}"/>
    <map haze="0.6" znear="0.01" zfar="60"/>
  </visual>
"""

THEMED_ASSETS = f"""
    <texture name="sky" type="skybox" builtin="gradient"
             rgb1="{_rgb3(PANEL)}" rgb2="{_rgb3(BG, 0.6)}" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="{_rgb3(BG)}" rgb2="{_rgb3(PANEL)}" mark="edge" markrgb="{_rgb3(MUTED, 0.6)}"/>
    <material name="floor" texture="grid" texrepeat="8 8" texuniform="true" reflectance="0.15"/>
    <material name="accent" rgba="{mjcf_rgba(ACCENT)}" specular="0.4" shininess="0.6"/>
    <material name="fg" rgba="{mjcf_rgba(FG)}" specular="0.3" shininess="0.4"/>
    <material name="muted" rgba="{mjcf_rgba(MUTED)}" specular="0.2" shininess="0.3"/>
    <material name="panel" rgba="{mjcf_rgba(PANEL)}" specular="0.1"/>
"""

FLOOR = '<geom name="floor" type="plane" size="0 0 0.05" material="floor"/>'
KEY_LIGHT = (
    '<light name="key" pos="1.5 -1.5 3.5" dir="-0.4 0.4 -1" diffuse="0.8 0.8 0.8" '
    'specular="0.3 0.3 0.3" castshadow="true"/>'
)


def themed(
    worldbody: str,
    *,
    assets: str = "",
    option: str = '<option timestep="0.002"/>',
    extra: str = "",
    model_name: str = "rfs",
    floor: bool = True,
    light: bool = True,
) -> str:
    """Full MJCF string: theme + your worldbody snippet.

    ``assets`` is appended inside <asset>, ``extra`` after </worldbody> (actuators,
    sensors, contact excludes...).
    """
    return f"""<mujoco model="{model_name}">
  {option}
  {THEMED_VISUAL}
  <asset>
    {THEMED_ASSETS}
    {assets}
  </asset>
  <worldbody>
    {KEY_LIGHT if light else ""}
    {FLOOR if floor else ""}
    {worldbody}
  </worldbody>
  {extra}
</mujoco>"""


def apply_to_model(model) -> None:
    """Theme a loaded MjModel you didn't write (offscreen size, haze, headlight).

    Note: the offscreen buffer size is fixed when the GL context is created, so call
    this before constructing a Renderer.
    """
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, OFFSCREEN)
    model.vis.global_.offheight = max(model.vis.global_.offheight, OFFSCREEN)
    model.vis.rgba.haze[:] = [float(x) for x in mjcf_rgba(BG).split()]
    model.vis.headlight.ambient[:] = [0.25, 0.25, 0.27]
    model.vis.headlight.diffuse[:] = [0.55, 0.55, 0.55]
