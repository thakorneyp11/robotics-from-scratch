"""The design guideline's hard rules that code can check (common/theme.py, CLAUDE.md Style)."""

import re
import subprocess
import sys
from pathlib import Path

import common  # noqa: F401
from common import theme

ROOT = Path(__file__).resolve().parents[1]
HEX = re.compile(r"""['"]#[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?['"]""")


def tracked_py() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.split()  # fmt: skip
    return [ROOT / p for p in out if "/vendor/" not in p]


def test_no_colour_literal_outside_theme():
    offenders = []
    for p in tracked_py():
        if p == ROOT / "common" / "theme.py":
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if HEX.search(line):
                offenders.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()}")
    assert not offenders, "colour literals belong in common/theme.py:\n" + "\n".join(offenders)


def test_tokens_are_colours():
    for name in ("BG", "PANEL", "LINE", "DIM", "FG", "MUTED", "ACCENT", "BAD", "FLOOR_LINE"):
        assert re.fullmatch(r"#[0-9A-F]{6}", getattr(theme, name)), name


def test_bundled_fonts_are_plex():
    for (family, _), f in theme.FONT_FILES.items():
        assert (theme.FONT_DIR / f).exists(), f
        assert f.startswith("IBMPlexSans" if family == "sans" else "IBMPlexMono"), f
    names = {p.name for p in theme.FONT_DIR.iterdir()}
    assert not any(n.startswith(("Inter", "JetBrains")) for n in names), names


# Web pages: colours come from common/web/tokens.css, which scripts/theme_css.py generates.
WEB_EXT = {".ts", ".tsx", ".js", ".jsx", ".css", ".html"}
WEB_SKIP = {"node_modules", "dist", "public"}
WEB_COLOUR = re.compile(
    r"""["'`]#[0-9A-Fa-f]{3,8}["'`]"""  # a quoted hex string (TS/JS)
    r"|:\s*[^;{}]*#[0-9A-Fa-f]{3,8}\b"  # a hex value in a CSS declaration
    r"|\b0x[0-9A-Fa-f]{6}\b"  # a three.js numeric colour
    r"|\b(?:rgba?|hsla?|oklch|oklab|lab|lch|hwb)\("  # a functional colour
    r"|\b(?:bg|text|border|fill|stroke|ring|outline|from|via|to)-(?:white|black|slate|gray|zinc"
    r"|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo"
    r"|violet|purple|fuchsia|pink|rose)\b"  # a Tailwind palette colour instead of a token
)
WEB_ROUNDED = re.compile(r"\brounded(?:-[a-z]+)*-(?!none\b)[\w\[]")  # square corners only


def web_sources() -> list[Path]:
    """Hand-written web files: common/web/ and each project's web/src/ and web/index.html."""
    files = {*ROOT.glob("common/web/**/*"), *ROOT.glob("projects/*/web/src/**/*")}
    files |= set(ROOT.glob("projects/*/web/index.html"))
    return sorted(
        p
        for p in files
        if p.is_file() and p.suffix in WEB_EXT and not WEB_SKIP & set(p.relative_to(ROOT).parts)
    )


def test_no_colour_literal_in_web_sources():
    tokens = ROOT / "common" / "web" / "tokens.css"
    offenders = []
    for p in web_sources():
        if p == tokens:
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if WEB_COLOUR.search(line):
                offenders.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()}")
    assert not offenders, "web colours come from common/web/tokens.css:\n" + "\n".join(offenders)


def test_web_corners_are_square():
    offenders = [
        f"{p.relative_to(ROOT)}:{i}: {m.group(0)}"
        for p in web_sources()
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        for m in WEB_ROUNDED.finditer(line)
    ]
    assert not offenders, "square corners only (rounded-none):\n" + "\n".join(offenders)


def test_favicon_colours_come_from_theme():
    """common/web/favicon.svg (the owner's TS mark) is drawn only in theme colours."""
    svg = (ROOT / "common" / "web" / "favicon.svg").read_text(encoding="utf-8")
    used = {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}\b", svg)}
    allowed = {
        getattr(theme, t).upper() for t in ("BG", "PANEL", "LINE", "DIM", "FG", "MUTED", "ACCENT")
    }
    assert used and used <= allowed, used - allowed


def test_web_tokens_up_to_date():
    """tokens.css, brand.ts and favicon.svg match what scripts/theme_css.py generates now."""
    out = subprocess.run([sys.executable, "scripts/theme_css.py", "--check"], cwd=ROOT,
                         capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0, out.stdout + out.stderr
