"""The parameters of one stage and the files it leaves behind.

A stage starts from a decimal seed for the norm, encloses the scalar function
g and its derivative at that seed, and takes one interval Newton step.  The
functions are evaluated at the seed rounded to a dyadic rational, which the
programs call the shift.  The parameters of a stage fix every size in the
computation:

    digits        D, the decimal places the stage aims to certify
    junction      C, the lattice gives way to Lebesgue measure at b = C + 1/2
    corrections   L, the number of central-difference corrections at the junction
    panels        number of bridge panels; the tail begins at J = 64^panels b
    trial_digits  working digits of the trial vector
    slope_digits  working digits of the derivative
    seed          the decimal seed

The stage directory holds these in `stage.json`, next to everything the stage
computes.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from flint import arb

PANEL_RATIO_BITS = 6  # each bridge panel covers [ell, 2^6 ell)
SITE_BITS = 36        # panel nodes are multiples of 2^-36 times the left end ell


@dataclass(frozen=True)
class Stage:
    digits: int
    junction: int
    corrections: int
    panels: int
    trial_digits: int
    slope_digits: int
    seed: str

    @classmethod
    def with_default_sizes(cls, digits, seed):
        """Sizes by rule of thumb, for a seed given to `seed_places(seed)` places."""
        if digits < 400:
            panels = 3
        elif digits < 2000:
            panels = 4
        else:
            panels = 5
        return cls(
            digits=digits,
            junction=math.ceil(1.66 * digits) + 100,
            corrections=math.ceil(0.7727 * digits) + 8,
            panels=panels,
            trial_digits=digits // 2 + 60,
            slope_digits=default_slope_digits(digits, seed_places(seed)),
            seed=seed,
        )

    @property
    def shift_digits(self):
        """Decimal precision at which the seed is rounded to the dyadic shift."""
        return self.digits + 240

    @property
    def cutoff(self):
        """J = 64^panels (C + 1/2), where the tail begins."""
        return arb((2 * self.junction + 1, PANEL_RATIO_BITS * self.panels - 1))

    @property
    def panel_order(self):
        """Number of nodes in each bridge panel."""
        rate = math.asinh(2 * 2.3 / (PANEL_RATIO_BITS * math.log(2)))
        return math.ceil((self.digits + 22) * math.log(10) / rate) + 3

    @property
    def value_tail(self):
        """(degree P in the ratio, order M in J/t) of the tail factors for the value."""
        degree = int(1.39 * self.digits) + 20
        order = math.ceil((self.digits + 10) / math.log10(.16 * float(self.cutoff))) + 4
        return degree, order

    @property
    def slope_tail(self):
        """(degree, order) of the differentiated tail factors for the slope."""
        digits = self.slope_digits
        degree = math.ceil(1.39 * digits) + 28
        order = math.ceil((digits + 16) / math.log10(.16 * float(self.cutoff))) + 6
        return degree, order

    def save(self, root):
        """Record the parameters, refusing to reuse a directory made for other parameters."""
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / "stage.json"
        if path.exists():
            if Stage.load(root) != self:
                raise ValueError(f"{root} holds a stage with different parameters")
        else:
            path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, root):
        return cls(**json.loads((Path(root) / "stage.json").read_text()))


def seed_places(seed):
    """Number of digits after the decimal point in a decimal string."""
    return len(seed.strip().partition(".")[2])


def default_slope_digits(digits, places):
    """Working digits of the slope for a seed correct to about `places` places.

    The Newton correction g/g' is about 10^-places, so the slope needs only
    about `digits - places` correct digits.
    """
    return min(digits // 2 + 12, max(100, digits - places + 38))


class Files:
    """Names of the files in a stage directory."""

    def __init__(self, root):
        self.root = Path(root)
        self.panel_rule = self.root / "panel-rule.gz"
        self.kernel_rows = self.root / "kernel-rows"
        self.factors = self.root / "factors"
        self.slope_kernel_rows = self.root / "slope-kernel-rows"
        self.slope_factors = self.root / "slope-factors"
        self.trial = self.root / "trial.gz"
        self.value = self.root / "value.json"
        self.slope = self.root / "slope.json"
        self.enclosure = self.root / "enclosure.json"
        self.digits = self.root / "digits.txt"
        self.logs = self.root / "logs"


LIBRARIES = Path(__file__).resolve().parent / "build"
TAIL_LIBRARY = LIBRARIES / "libtail.so"
HEAD_LIBRARY = LIBRARIES / "libhead.so"
