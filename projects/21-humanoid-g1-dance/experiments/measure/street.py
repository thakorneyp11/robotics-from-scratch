"""Street: falls and scores of the four training setups on the same unseen worlds.

Practice A and B are the kit's settings; "Harder than B" is ours (trainer/g1dance/stress.py).
Seeds 50000+ were used to compare rounds, seeds 90000+ only to confirm the pick.

    uv run --no-sync python -m experiments.measure.street
"""

from ..core.paths import use_kit
from ..core.policies import path_of
from ..core.runs import parallel, save

SETUPS = ["street-01-r1600", "street-02-r300", "street-03-r300", "street-04-r300"]
SUITES = {
    "compare": ([*SETUPS, "street-04-r1000"], 24, 50_000),
    "confirm": (["street-01-r1000", "street-04-r1000"], 50, 90_000),
}


def main() -> None:
    use_kit("street")
    from g1dance import stress

    out = {}
    for suite, (names, seeds, first) in SUITES.items():
        worlds = stress.suites(seeds, first)
        jobs = [(str(path_of(n)), w) for n in names for w in worlds]
        done = parallel(stress.one, jobs)
        out[suite] = {"seeds": [first, seeds], "policies": {}}
        for name in names:
            path, table = str(path_of(name)), {}
            for setting in ("Practice A", "Practice B", "Harder than B"):
                rows = [
                    r
                    for (p, w), (_, rs) in zip(jobs, done, strict=True)
                    if p == path and w["label"] == setting
                    for r in rs
                ]
                table[setting] = {
                    "falls": sum(r["fell"] for r in rows),
                    "runs": len(rows),
                    "technical": round(sum(r["technical"] for r in rows) / len(rows), 2),
                }
            out[suite]["policies"][name] = table
            print(suite, name, table, flush=True)
    save("street", out)


if __name__ == "__main__":
    main()
