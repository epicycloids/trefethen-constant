"""The mesh: junction weights, bridge panels, and their assembly.

Sums over the lattice 1, 2, 3, ... are replaced by integrals against a measure
with three parts:

    head     the integers 1..C+L, with weight 1 up to C-L and corrected weights
             on the 2L integers around the junction b = C + 1/2;
    bridge   Lebesgue measure on [b, J), discretized on panels [ell, 64 ell) by
             one interpolatory rule in log x with positive weights;
    tail     Lebesgue measure on [J, oo), which is eliminated analytically and
             never discretized.

This module builds the head and the bridge, which together are the mesh.  Run
as a program it computes and stores the panel rule of a stage.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import struct
import sys
import time

from flint import arb, arb_poly, arb_series, ctx

from plan import PANEL_RATIO_BITS, SITE_BITS, Files, Stage


def junction_weights(junction, corrections, enclose):
    """Nodes 1..C+L and weights w with  sum_{k>=1} f(k) ~ sum_k w_k f(k) + int_b^oo f.

    For f(x) = exp(-s x) the sum over k > C is exp(-s b)/zeta, where
    zeta = 2 sinh(s/2), and the integral over [b, oo) is exp(-s b)/s, where
    s = 2 asinh(zeta/2).  Writing 1/(2 asinh(zeta/2)) = (1/zeta) sum_i gamma_i zeta^(2i),
    the difference is
        sum_{i>=1} gamma_i delta^(2i-1) f(b),
    where delta f(x) = f(x + 1/2) - f(x - 1/2).  Keeping the first L terms
    spreads corrections over the integers C-L+1, ..., C+L.

    With `enclose` the weights are balls containing the exact rationals;
    otherwise they are midpoints.
    """
    assert junction >= corrections
    old_cap = ctx.cap
    ctx.cap = corrections + 1
    try:
        # 2 asinh(zeta/2)/zeta as a power series in zeta^2.
        terms = [arb(1)]
        for k in range(corrections):
            terms.append(-terms[-1] * (2 * k + 1) ** 2 / (8 * (k + 1) * (2 * k + 3)))
        reciprocal = 1 / arb_series(terms, prec=corrections + 1)
        coefficients = [-reciprocal[k] for k in range(1, corrections + 1)]
    finally:
        ctx.cap = old_cap
    # With X the translation f(k) -> f(k+1), delta^2 is (1-X)^2/X.  The polynomial
    # sum_i coefficients[i] X^(L-1-i) (1-X)^(2i+1) lists the corrections to the
    # weights of C-L+1, ..., C+L in order.
    difference = arb_poly([1, -1])
    powers = {}

    def homogeneous(start, length):
        if length == 1:
            return arb_poly([coefficients[start]])
        mid = length // 2
        if mid not in powers:
            powers[mid] = difference ** (2 * mid)
        lower = homogeneous(start, mid).left_shift(length - mid)
        return lower + powers[mid] * homogeneous(start + mid, length - mid)

    correction = homogeneous(0, corrections) * difference
    weights = [arb(1)] * (junction - corrections)
    weights.extend(arb(int(k < corrections)) + correction[k] for k in range(2 * corrections))
    nodes = [arb(j + 1) for j in range(len(weights))]
    return nodes, weights if enclose else [w.mid() for w in weights]


def monic_product(shifts, lo, hi):
    """prod (X + shifts[i]) over lo <= i < hi, multiplied in a balanced tree."""
    if hi - lo == 1:
        return arb_poly([shifts[lo], 1])
    mid = (lo + hi) // 2
    return monic_product(shifts, lo, mid) * monic_product(shifts, mid, hi)


def panel_rule(order, site_bits, ratio=None):
    """An interpolatory rule in log x on a panel [ell, R ell), of total weight 1.

    The nodes are ell m 2^-site_bits for integers m near the Chebyshev points of
    the first kind in log x, so they are exact dyadic multiples of ell and lie
    strictly inside the panel.  The weights integrate polynomials in log x of
    degree below `order` exactly against d(log x)/log R.  Returns the integers
    m and the weights as balls.  R defaults to 2^6.
    """
    R = 2 ** PANEL_RATIO_BITS if ratio is None else ratio
    log_ratio = arb(R).log()
    nodes = []
    # Only the exact dyadic nodes matter, so they are chosen at low precision.
    with ctx.workprec(128):
        short_log = arb(R).log()
        for i in range(order):
            chebyshev = (-(arb(2 * i + 1) / (2 * order)).cos_pi() + 1) / 2
            value = (chebyshev * short_log).exp()
            nodes.append(int((value * 2 ** site_bits).mid().floor().unique_fmpz()))
    # t in (-1, 1) is the affine image of log x.
    t = [2 * arb((m, -site_bits)).log() / log_ratio - 1 for m in nodes]
    assert nodes[0] > 2 ** site_bits and arb((nodes[-1], -site_bits)) < R
    assert all(a < b for a, b in zip(nodes, nodes[1:]))
    node_polynomial = monic_product([-v for v in t], 0, order)
    # Half the moments of t^j on [-1, 1], for a rule of total weight one.
    moments = arb_poly([arb(1) / (j + 1) if j % 2 == 0 else arb(0) for j in range(order)])
    reversed_nodes = arb_poly([node_polynomial[order - j] for j in range(order)])
    convolution = reversed_nodes * moments
    numerators = arb_poly([convolution[order - 1 - i] for i in range(order)]).evaluate(t, algorithm="fast")
    denominators = node_polynomial.derivative().evaluate(t, algorithm="fast")
    weights = [v / d for v, d in zip(numerators, denominators)]
    assert all(v > 0 for v in weights), (order, min(v.rel_accuracy_bits() for v in weights))
    assert sum(weights, arb(0)).contains(1)
    return nodes, weights


def integer_floor(value, places):
    """floor(value 2^places) for an exact dyadic value."""
    mantissa, exponent = value.mid().man_exp()
    exponent = int(exponent) + places
    mantissa = int(mantissa)
    return mantissa << exponent if exponent >= 0 else mantissa >> -exponent


def save_rule(path, order, site_bits, places, nodes, weights):
    """Store the nodes and, for each weight, an enclosing interval of dyadics."""
    width = (places + 7) // 8
    widest = 0
    partial = path.with_suffix(".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"order": order, "ratio_bits": PANEL_RATIO_BITS, "site_bits": site_bits, "weight_bits": places}
    with gzip.open(partial, "wb", compresslevel=1) as stream:
        stream.write((json.dumps(header) + "\n").encode())
        for node, weight in zip(nodes, weights):
            low = integer_floor(weight.lower(), places)
            high = -integer_floor(-weight.upper(), places)
            gap = high - low
            widest = max(widest, gap)
            gap_bytes = max(1, (gap.bit_length() + 7) // 8)
            stream.write(struct.pack("<QI", node, gap_bytes))
            stream.write(low.to_bytes(width, "little"))
            stream.write(gap.to_bytes(gap_bytes, "little"))
    partial.replace(path)
    print("widest weight interval, in units of the stored precision:", widest, flush=True)


def rule_header(path):
    with gzip.open(path, "rb") as stream:
        return json.loads(stream.readline())


def load_rule(path, order, site_bits, digits):
    """Read a stored rule and check that it is what the caller expects."""
    with gzip.open(path, "rb") as stream:
        header = json.loads(stream.readline())
        assert (header["order"], header["ratio_bits"], header["site_bits"]) == (order, PANEL_RATIO_BITS, site_bits)
        bits = header["weight_bits"]
        assert bits >= math.ceil((digits + 20) * math.log2(10))
        width = (bits + 7) // 8
        nodes = []
        weights = []
        for _ in range(order):
            node, gap_bytes = struct.unpack("<QI", stream.read(12))
            low = int.from_bytes(stream.read(width), "little")
            gap = int.from_bytes(stream.read(gap_bytes), "little")
            nodes.append(node)
            weights.append(arb((2 * low + gap, -bits - 1), (gap, -bits - 1)))
        assert (1 << site_bits) < nodes[0] and nodes[-1] < (1 << (site_bits + PANEL_RATIO_BITS))
        assert all(a < b for a, b in zip(nodes, nodes[1:]))
        assert not stream.read(1)
        assert all(v > 0 for v in weights) and sum(weights, arb(0)).contains(1)
    return nodes, weights


def retained_mesh(stage, rule_path):
    """Nodes, weights (as balls) and the cutoff J of the head and the bridge.

    A panel node x carries the weight x log(R) v, where v is its rule weight:
    dx = x d(log x).  Nodes are returned in increasing order.
    """
    b = arb(stage.junction) + arb(1) / 2
    head_nodes, head_weights = junction_weights(stage.junction, stage.corrections, enclose=True)
    cutoff = b * 2 ** (PANEL_RATIO_BITS * stage.panels)
    log_ratio = arb(2 ** PANEL_RATIO_BITS).log()
    order = stage.panel_order
    with ctx.workprec(max(ctx.prec, math.ceil((stage.digits + 55) * math.log2(10)) + 6 * order + 130)):
        nodes, rule_weights = load_rule(rule_path, order, SITE_BITS, stage.digits)
    mesh = list(zip(head_nodes, head_weights))
    for k in range(stage.panels):
        left = b * 2 ** (PANEL_RATIO_BITS * k)
        for m, v in zip(nodes, rule_weights):
            x = left * arb((m, -SITE_BITS))
            mesh.append((x, x * log_ratio * v))
    mesh.sort(key=lambda pair: float(pair[0]))
    return [x for x, w in mesh], [w for x, w in mesh], cutoff


def main():
    parser = argparse.ArgumentParser(description="Compute and store the panel rule of a stage.")
    parser.add_argument("stage", type=Path)
    stage_dir = parser.parse_args().stage
    stage = Stage.load(stage_dir)
    order = stage.panel_order
    ctx.prec = math.ceil((stage.digits + 75) * math.log2(10) + 6.0 * order + 160)
    start = time.monotonic()
    print("panel order", order, "arithmetic bits", ctx.prec, flush=True)
    nodes, weights = panel_rule(order, SITE_BITS)
    places = math.ceil((stage.digits + 55) * math.log2(10))
    path = Files(stage_dir).panel_rule
    save_rule(path, order, SITE_BITS, places, nodes, weights)
    load_rule(path, order, SITE_BITS, stage.digits)
    print("stored and reread", order, "weights in", round(time.monotonic() - start, 2), "seconds", flush=True)


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    main()
