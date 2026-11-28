"""Themed MJCF building blocks, so every MuJoCo scene in the series looks the same.

Use ``themed(worldbody=...)`` to wrap a worldbody snippet into a complete model with the
flat BG sky, the hairline-grid floor, lighting, haze and an offscreen buffer large enough
for the SQUARE and WIDE render presets. For models you don't write yourself (vendor MJCF):
``theme_spec(spec)`` recolours an MjSpec's skybox and floor before compiling, and
``apply_to_model(model)`` sets the sky, haze and offscreen size of a compiled model (call
it before creating a Renderer).

The sky is flat BG, the same colour as every title card, so a cut from card to footage has
no colour jump. The floor is BG with thin FLOOR_LINE grid lines, low reflectance, fading
into BG with distance through the haze.

Materials available inside a themed model: ``floor``, ``accent``, ``fg``, ``muted``,
``panel``.
"""

import numpy as np

from .theme import ACCENT, BG, FG, FLOOR_LINE, MUTED, PANEL, mjcf_rgba, rgb

OFFSCREEN = 1920  # covers SQUARE (1080x1080) and WIDE (720x1280)
FLOOR_REFLECTANCE = 0.05
FLOOR_REPEAT = 8  # grid cells per metre-ish (texrepeat with texuniform)
HEADLIGHT_AMBIENT = 0.25
HEADLIGHT_DIFFUSE = 0.55


def _rgb3(hex_color: str, scale: float = 1.0) -> str:
    # 6 decimals: 3 round #08 to 7/255 and the sky would not equal BG exactly
    r, g, b = (c / 255 * scale for c in rgb(hex_color))
    return f"{r:.6f} {g:.6f} {b:.6f}"


def _rgb01(hex_color: str) -> np.ndarray:
    return np.array(rgb(hex_color), dtype=float) / 255


THEMED_VISUAL = f"""
  <visual>
    <global offwidth="{OFFSCREEN}" offheight="{OFFSCREEN}" azimuth="135" elevation="-20"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="{HEADLIGHT_AMBIENT} {HEADLIGHT_AMBIENT} {HEADLIGHT_AMBIENT}"
               diffuse="{HEADLIGHT_DIFFUSE} {HEADLIGHT_DIFFUSE} {HEADLIGHT_DIFFUSE}"
               specular="0.1 0.1 0.1"/>
    <rgba haze="{mjcf_rgba(BG)}"/>
    <map haze="0.6" znear="0.01" zfar="60"/>
  </visual>
"""

THEMED_ASSETS = f"""
    <texture name="sky" type="skybox" builtin="flat"
             rgb1="{_rgb3(BG)}" rgb2="{_rgb3(BG)}" width="64" height="384"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="{_rgb3(BG)}" rgb2="{_rgb3(BG)}" mark="edge" markrgb="{_rgb3(FLOOR_LINE)}"/>
    <material name="floor" texture="grid" texrepeat="{FLOOR_REPEAT} {FLOOR_REPEAT}"
              texuniform="true" reflectance="{FLOOR_REFLECTANCE}"/>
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


def theme_spec(spec, floor_textures: tuple[str, ...] = ("groundplane",),
               floor_materials: tuple[str, ...] = ("groundplane",)) -> None:  # fmt: skip
    """Colour-only edits to a vendor MjSpec before compiling: every skybox texture flat BG,
    the named floor textures BG with FLOOR_LINE grid lines, the floor materials' reflectance
    lowered. No physics change."""
    import mujoco

    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_FLAT
            tex.rgb1, tex.rgb2 = _rgb01(BG), _rgb01(BG)
        elif tex.name in floor_textures:
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
            tex.rgb1, tex.rgb2 = _rgb01(BG), _rgb01(BG)
            tex.mark = mujoco.mjtMark.mjMARK_EDGE
            tex.markrgb = _rgb01(FLOOR_LINE)
    for mat in spec.materials:
        if mat.name in floor_materials:
            mat.reflectance = FLOOR_REFLECTANCE


def apply_to_model(model) -> None:
    """Theme a loaded MjModel you didn't write: offscreen size, haze, headlight, and every
    skybox texture repainted flat BG (so its frames' top corners match the cards).

    Note: the offscreen buffer size is fixed when the GL context is created, so call
    this before constructing a Renderer.
    """
    import mujoco

    model.vis.global_.offwidth = max(model.vis.global_.offwidth, OFFSCREEN)
    model.vis.global_.offheight = max(model.vis.global_.offheight, OFFSCREEN)
    model.vis.rgba.haze[:] = [float(x) for x in mjcf_rgba(BG).split()]
    model.vis.headlight.ambient[:] = [HEADLIGHT_AMBIENT] * 3
    model.vis.headlight.diffuse[:] = [HEADLIGHT_DIFFUSE] * 3
    bg = np.array(rgb(BG), dtype=np.uint8)
    for t in range(model.ntex):
        if model.tex_type[t] != mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            continue
        adr = model.tex_adr[t]
        n = model.tex_height[t] * model.tex_width[t]
        nc = model.tex_nchannel[t]
        px = model.tex_data[adr : adr + n * nc].reshape(n, nc)
        px[:, :3] = bg
