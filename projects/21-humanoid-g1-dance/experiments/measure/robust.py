"""What the robustness fine-tunes bought: runs with a constant sensor bias and late actions.

Each policy runs the pass-rule cells of trainer/g1dance/band.py on the seeds kept for the verdict.
"Biased and late" = its three hardest bias-and-delay cells, starts in the middle of the dance.

    uv run --no-sync python -m experiments.measure.robust
"""

from ..core.paths import use_kit
from ..core.policies import path_of
from ..core.runs import parallel, save

POLICIES = [
    "street-04-r3000",
    "control-r0",
    "bias-r1900",
    "bias-delay-r2400",
    "bias-delay-seed2-r1500",
    "bias-delay-starts-r1700",
]


def main() -> None:
    use_kit("street")
    from g1dance import band

    out = {}
    for name in POLICIES:
        path = str(path_of(name))
        jobs = [(path, "new", cell, s) for cell in band.NEW for s in band.SEEDS["verdict"]]
        groups = band.summarize(parallel(band.job, jobs), "new")["groups"]
        out[name] = {
            "biased_and_late": groups["extreme"]["mid"],
            "milder_bias_or_delay": groups["finish"]["all"],
            "disturbed_start": groups["recovery"]["mid"],
        }
        print(name, out[name], flush=True)
    save("robust", out)


if __name__ == "__main__":
    main()
