"""Run the chain of stages from a ten-place seed to the final enclosure.

The seed of a stage is the certified digits of the stage before it, cut to a
fixed number of places.  The first nine stages roughly double the number of
places, and the last three are sized to end at 10,030.  Because certified
digits are digits of the norm, every seed in the chain is a prefix of the same
number, and the chain is a fixed sequence of computations that does not depend
on how the earlier stages ran.

The enclosure of each stage is checked against those of all earlier stages:
they must overlap.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

from plan import Files, Stage
import stage as driver

FIRST_SEED = "1.2742241528"

# (digits, seed places, sizes).  A stage whose seed has s correct places can
# certify about 2s - 3.  Each of the first nine stages requests 2s - 6, and
# the next one takes all of those as its seed.  The last three request 2800,
# 5400 and 10030.  The sizes of the first ten stages follow the rule of thumb
# in `plan.Stage.with_default_sizes`; the last two are listed in full as
# (junction, corrections, panels, trial digits, slope digits).
CHAIN = [
    (14, 10, None),
    (22, 14, None),
    (38, 22, None),
    (70, 38, None),
    (134, 70, None),
    (262, 134, None),
    (518, 262, None),
    (1030, 518, None),
    (2054, 1030, None),
    (2800, 2054, None),
    (5400, 2800, (8971, 4180, 6, 2745, 2650)),
    (10030, 5419, (16651, 7750, 10, 5075, 4750)),
]


def stage_directory(root, digits):
    return Path(root) / f"stage-{digits:05d}"


def run(root, threads=4, last=None):
    """Run the chain in `root`, stopping after the stage that requests `last` places."""
    root = Path(root)
    certified = FIRST_SEED
    previous_rule = []
    enclosures = []
    for digits, places, sizes in CHAIN:
        available = len(certified) - 2
        if available < places:
            raise ArithmeticError(f"the stage for {digits} places needs a seed of {places} places; "
                                  f"only {available} are certified")
        seed = certified[:places + 2]
        if sizes is None:
            stage = Stage.with_default_sizes(digits, seed)
        else:
            stage = Stage(digits, *sizes, seed)
        directory = stage_directory(root, digits)
        stage.save(directory)
        print(f"stage for {digits} places, from a seed of {places} places", flush=True)
        driver.run(directory, threads, previous_rule)
        files = Files(directory)
        enclosure = json.loads(files.enclosure.read_text())
        low, high = Fraction(enclosure["decimal_lower"]), Fraction(enclosure["decimal_upper"])
        n = enclosure["common_decimal_places"]
        assert low < high and enclosure["decimal_lower"][:n + 2] == enclosure["decimal_upper"][:n + 2]
        for earlier_low, earlier_high in enclosures:
            assert max(low, earlier_low) < min(high, earlier_high), "enclosures of two stages do not overlap"
        enclosures.append((low, high))
        certified = files.digits.read_text().strip()
        previous_rule = [files.panel_rule]
        if digits == last:
            break
    print("the chain certifies", len(certified) - 2, "decimal places", flush=True)
    return certified


def main():
    parser = argparse.ArgumentParser(description="Run the chain of stages.")
    parser.add_argument("root", type=Path, help="directory for the stages")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--last", type=int, choices=[digits for digits, _, _ in CHAIN],
                        help="stop after the stage that requests this many places")
    args = parser.parse_args()
    run(args.root, args.threads, args.last)


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    main()
