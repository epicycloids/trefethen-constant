"""One interval Newton step, in exact rational arithmetic.

The value record encloses g(x) at the dyadic shift x and, because g' >= 1,
already confines the norm to [x - |g|, x + |g|].  The slope record encloses
g'(x).  On the confined interval |g''| < 100, so g' stays within 100 delta of
its value at x, where delta is the distance from x to the far end of the
interval.  The mean value theorem then gives

    norm = x - g(x)/g'(y)   for some y in the interval,

and the quotient of the two enclosures, intersected with the interval already
known, is the result.  Every quantity here is a rational number.

Run as a program this module writes the enclosure and the certified digits of
a stage.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

from plan import Files

SECOND_DERIVATIVE_BOUND = 100


def dyadic(pair):
    return Fraction(int(pair[0])) * Fraction(2) ** pair[1]


def refine(value, slope):
    """The enclosure of the norm from a value record and a slope record."""
    x = dyadic(value["shift_dyadic"])
    g_low = dyadic(value["value_lower_dyadic"])
    g_high = dyadic(value["value_upper_dyadic"])
    old_low = Fraction(value["decimal_lower"])
    old_high = Fraction(value["decimal_upper"])
    assert x == dyadic(slope["shift_dyadic"])
    delta = max(abs(x - old_low), abs(x - old_high))
    slope_low = dyadic(slope["slope_lower_dyadic"]) - SECOND_DERIVATIVE_BOUND * delta
    slope_high = dyadic(slope["slope_upper_dyadic"]) + SECOND_DERIVATIVE_BOUND * delta
    assert 1 < slope_low <= slope_high < 4
    quotients = [a / b for a in (g_low, g_high) for b in (slope_low, slope_high)]
    low = max(old_low, x - max(quotients))
    high = min(old_high, x - min(quotients))
    assert low < high
    places = value["requested_places"] + 40
    scale = 10 ** places

    def decimal(numerator):
        text = str(numerator).zfill(places + 1)
        return text[:-places] + "." + text[-places:]

    lower = decimal((low * scale).__floor__())
    upper = decimal((high * scale).__ceil__())
    common = next((i for i, (a, b) in enumerate(zip(lower[2:], upper[2:])) if a != b), places)
    return {
        "decimal_lower": lower,
        "decimal_upper": upper,
        "common_decimal_places": common,
        "decimal_scale": places,
        "width_numerator": str((high * scale).__ceil__() - (low * scale).__floor__()),
        "slope_lower": str((slope_low * 10 ** 220).__floor__()) + "e-220",
        "slope_upper": str((slope_high * 10 ** 220).__ceil__()) + "e-220",
    }


def main():
    parser = argparse.ArgumentParser(description="Take the interval Newton step of a stage.")
    parser.add_argument("stage", type=Path)
    files = Files(parser.parse_args().stage)
    enclosure = refine(json.loads(files.value.read_text()), json.loads(files.slope.read_text()))
    places = enclosure["common_decimal_places"]
    files.enclosure.write_text(json.dumps(enclosure, indent=2) + "\n")
    files.digits.write_text(enclosure["decimal_lower"][:places + 2] + "\n")
    print("certified", places, "decimal places", flush=True)


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    main()
