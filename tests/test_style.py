"""The design guideline's hard rules that code can check (common/theme.py, CLAUDE.md Style)."""

import re
import subprocess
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
