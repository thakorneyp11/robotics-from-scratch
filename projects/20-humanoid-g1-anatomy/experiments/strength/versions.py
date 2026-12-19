"""The same demand against every published version's torque limits. Writes results/against.json.

    uv run --no-sync python -m experiments.strength.versions

The demand is the 29-joint rev 1.0's (results/strength.json). Only the limits change: a version
that weighs more would also need more, and that is not in these numbers.
"""

import json

from ..core.paths import RESULTS

MOTIONS = ("Walk 1 m/s", "Dance 102", "Gangnam Style")


def main() -> None:
    demand = json.loads((RESULTS / "strength.json").read_text())
    versions = json.loads((RESULTS / "body.json").read_text())["versions"]
    out = {}
    for name, version in versions.items():
        if version["joints"] < 29:  # no lean in the waist: it could not do these motions
            continue
        out[name] = {}
        for motion in MOTIONS:
            need = demand[motion]["newton_metres"]["p99"]
            share = {part: round(need[part] / version["torque"][part], 3) for part in need}
            first, second = sorted(share, key=share.get, reverse=True)[:2]
            out[name][motion] = {"first": first, "share": share[first],
                                 "second": second, "second_share": share[second]}  # fmt: skip
    (RESULTS / "against.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, rows in out.items():
        print(name, *(f"{m}: {r['first']} {r['share']:.0%}, {r['second']} {r['second_share']:.0%}"
                      for m, r in rows.items()), sep="\n   ")  # fmt: skip


if __name__ == "__main__":
    main()
