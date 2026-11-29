"""The certified enclosure of the norm, and the expansions it determines.

The file `digits/enclosure.json` is the enclosure record of the last stage of
the certified computation.  It holds two decimal strings, `decimal_lower` and
`decimal_upper`, with decimal_lower <= norm <= decimal_upper.  A digit of the
norm in some base, or a partial quotient of its continued fraction, is
certified when both endpoints agree on it and on everything before it.  Every
function here returns certified data only.
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

sys.set_int_max_str_digits(0)

ROOT = Path(__file__).resolve().parent.parent
ENCLOSURE = ROOT / "digits" / "enclosure.json"


def endpoints(path=ENCLOSURE):
    """The enclosure as integers (lower, upper, scale): lower/scale <= norm <= upper/scale."""
    record = json.loads(Path(path).read_text())
    whole, fraction = record["decimal_lower"].split(".")
    scale = 10 ** len(fraction)
    lower = int(whole + fraction)
    whole, fraction = record["decimal_upper"].split(".")
    assert scale == 10 ** len(fraction)
    upper = int(whole + fraction)
    assert lower < upper
    return lower, upper, scale


def _fraction_digits(numerator, scale, base, count):
    """The first `count` base-`base` digits of the fractional part of numerator/scale."""
    value = (numerator % scale) * base ** count // scale
    digits = []
    for _ in range(count):
        value, digit = divmod(value, base)
        digits.append(digit)
    return digits[::-1]


def digits(base):
    """The certified digits of the fractional part of the norm in the given base."""
    lower, upper, scale = endpoints()
    count = 1
    while base ** count < scale:  # more digits than the enclosure can determine
        count *= 2
    low = _fraction_digits(lower, scale, base, count)
    high = _fraction_digits(upper, scale, base, count)
    agree = next(i for i, (a, b) in enumerate(zip(low, high)) if a != b)
    return low[:agree]


def _quotients(numerator, denominator):
    while denominator:
        quotient, remainder = divmod(numerator, denominator)
        yield quotient
        numerator, denominator = denominator, remainder


def continued_fraction():
    """The certified partial quotients [a0; a1, a2, ...] of the norm.

    Every real number between two numbers whose expansions begin with the same
    k+1 partial quotients has an expansion that begins with those quotients.
    """
    lower, upper, scale = endpoints()
    certified = []
    for a, b in zip(_quotients(lower, scale), _quotients(upper, scale)):
        if a != b:
            break
        certified.append(a)
    return certified


def convergent(quotients):
    """The fraction [a0; a1, ..., ak] in lowest terms."""
    p_old, q_old, p, q = 1, 0, quotients[0], 1
    for a in quotients[1:]:
        p_old, q_old, p, q = p, q, a * p + p_old, a * q + q_old
    return Fraction(p, q)
