"""The owner's credit for web pages: who built it, where to find them, and the "TS" monogram.

scripts/theme_css.py turns this into common/web/brand.ts (the facts and glyph paths, no colour)
and common/web/favicon.svg (the mark drawn in theme colours), so the colours still come only from
common/theme.py and a site never types the glyphs or links by hand.
"""

NAME = "Thakorn Swaengkit"
HANDLE = "ThakornS"
ROLE = "Robotics & AI engineer"
SITE = "https://thakorns.com"
SITE_LABEL = "thakorns.com"
GITHUB = "https://github.com/thakorneyp11"
LINKEDIN = "https://www.linkedin.com/in/thakorns/"
X = "https://twitter.com/ThakornEyp"

# The "TS" monogram from the owner's favicon.svg (viewBox 0 0 64 64): Barlow-like letters as
# (path, transform). That tile is a rounded dark square; here it is square, in theme colours.
VIEWBOX = "0 0 64 64"
GLYPHS = (
    ("M227 0V597H11V710H572V597H357V0Z", "translate(7.799 38) scale(0.04085 -0.04085)"),
    (
        "M348 -16Q260 -16 196.0 15.0Q132 46 95.5 101.5Q59 157 53 231L185 239"
        "Q191 193 211.5 161.0Q232 129 266.5 112.5Q301 96 350 96Q392 96 421.5 106.5"
        "Q451 117 466.5 137.5Q482 158 482 188Q482 215 469.0 236.5Q456 258 419.0 275.5"
        "Q382 293 309 310Q221 330 168.0 355.5Q115 381 91.0 419.5Q67 458 67 516"
        "Q67 578 98.0 625.5Q129 673 186.0 699.5Q243 726 323 726Q408 726 467.0 695.5"
        "Q526 665 560.0 612.0Q594 559 602 490L471 484Q466 523 447.5 552.0Q429 581 397.5 597.5"
        "Q366 614 321 614Q265 614 232.5 588.5Q200 563 200 521Q200 492 213.5 473.0"
        "Q227 454 262.0 440.5Q297 427 360 412Q455 392 511.0 361.0Q567 330 591.0 289.0"
        "Q615 248 615 195Q615 130 582.0 82.5Q549 35 489.0 9.5Q429 -16 348 -16Z",
        "translate(30.632 38) scale(0.04085 -0.04085)",
    ),
)
# A thin horizon under the letters (the original has a horizon glow): x1, x2, y, stroke width.
HORIZON = (12.0, 52.0, 47.0, 2.0)


def mark_svg(tile: str, line: str, letters: str, horizon: str) -> str:
    """The mark as a standalone SVG: a square tile with a 1-unit hairline, the letters and
    the horizon."""
    x1, x2, y, w = HORIZON
    paths = "".join(f'<path d="{d}" transform="{t}"/>' for d, t in GLYPHS)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{VIEWBOX}">'
        f'<rect x="0.5" y="0.5" width="63" height="63" fill="{tile}" stroke="{line}"/>'
        f'<g fill="{letters}">{paths}</g>'
        f'<line x1="{x1:g}" x2="{x2:g}" y1="{y:g}" y2="{y:g}" stroke="{horizon}" '
        f'stroke-width="{w:g}"/>'
        "</svg>\n"
    )
