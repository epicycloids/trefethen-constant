"""Run one stage: from a seed to a certified enclosure of the norm.

The steps, each a program of its own that reads the stage directory:

    mesh.py                 the panel rule
    kernel_rows.py          audited kernel rows, for the value and for the slope
    trial.py                the trial vector
    tail.py                 audited tail factors, for the value and for the slope
    value.py                the enclosure of g at the seed
    slope.py                the enclosure of g'
    newton.py               the interval Newton step

Steps that do not depend on each other run side by side.  A step whose output
is already present is skipped, so an interrupted stage can be resumed.  The
number of threads changes the running time and nothing else: the native
libraries add integers, and integer sums do not depend on the order of their
terms.
"""
import argparse
from pathlib import Path
import subprocess
import sys

from plan import Files, Stage

HERE = Path(__file__).resolve().parent


class Runner:
    def __init__(self, root):
        self.root = Path(root)
        self.files = Files(root)
        self.files.logs.mkdir(parents=True, exist_ok=True)

    def start(self, label, program, *options):
        """Launch a step in the background, logging to logs/<label>.log."""
        command = [sys.executable, "-u", str(HERE / program), str(self.root), *map(str, options)]
        log = (self.files.logs / (label + ".log")).open("w")
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        print("started", label, flush=True)
        return label, process

    def wait(self, jobs):
        failed = [label for label, process in jobs if process.wait()]
        if failed:
            raise RuntimeError(f"{', '.join(failed)} failed; see {self.files.logs}")
        for label, _ in jobs:
            print("finished", label, flush=True)


def run(root, threads=4, stored_rules=()):
    """Run every missing step of the stage in `root`; return the certified places."""
    runner = Runner(root)
    files = runner.files
    Stage.load(root)  # fails here if the directory holds no stage

    jobs = []
    if not files.panel_rule.exists():
        jobs.append(runner.start("panel-rule", "mesh.py"))
    if not (files.kernel_rows / "manifest.json").exists():
        jobs.append(runner.start("kernel-rows", "kernel_rows.py"))
    if not (files.slope_kernel_rows / "manifest.json").exists():
        jobs.append(runner.start("slope-kernel-rows", "kernel_rows.py", "--slope"))
    runner.wait(jobs)

    trial_threads = max(1, (2 * threads) // 5)
    jobs = []
    if not files.trial.exists():
        rules = [option for rule in stored_rules for option in ("--stored-rule", rule)]
        jobs.append(runner.start("trial", "trial.py", "--threads", trial_threads, *rules))
    if not (files.factors / "manifest.json").exists():
        jobs.append(runner.start("factors", "tail.py", "--threads", max(1, threads - trial_threads)))
    runner.wait(jobs)

    slope_threads = max(1, threads // 4)
    jobs = []
    if not (files.slope_factors / "manifest.json").exists():
        jobs.append(runner.start("slope-factors", "tail.py", "--slope", "--threads", slope_threads))
    if not files.value.exists():
        jobs.append(runner.start("value", "value.py", "--threads", max(1, threads - slope_threads)))
    runner.wait(jobs)

    if not files.slope.exists():
        runner.wait([runner.start("slope", "slope.py", "--threads", threads)])
    runner.wait([runner.start("newton", "newton.py")])
    digits = files.digits.read_text().strip()
    places = len(digits) - 2
    print("certified", places, "decimal places", flush=True)
    return places


def main():
    parser = argparse.ArgumentParser(description="Run one stage from a decimal seed.")
    parser.add_argument("root", type=Path, help="directory for the stage's files")
    parser.add_argument("--digits", type=int, help="decimal places to aim for (new stage)")
    parser.add_argument("--seed", help="decimal seed, or a file containing it (new stage)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stored-rule", action="append", type=Path, default=[],
                        help="a panel rule from another stage that the trial vector may reuse")
    args = parser.parse_args()
    if args.digits is not None:
        if args.seed is None:
            parser.error("--digits needs --seed")
        seed = Path(args.seed).read_text().strip() if Path(args.seed).is_file() else args.seed.strip()
        Stage.with_default_sizes(args.digits, seed).save(args.root)
    run(args.root, args.threads, args.stored_rule)


if __name__ == "__main__":
    main()
