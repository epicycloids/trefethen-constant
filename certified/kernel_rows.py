"""Kernel rows: polynomials that stand for the expansion of the kernel in powers of 1/t.

For a tail point t and a mesh point x = xi t with 0 <= xi <= 1,

    t^2 a(t, x) = 2 / ((1+xi)^2 - (1+3xi)/t + 2/t^2) = sum_m (J/t)^m rho_m(xi),
    (1+xi)^2 rho_m = (1+3xi) rho_{m-1}/J - 2 rho_{m-2}/J^2,   rho_0 = 2/(1+xi)^2,

and t^2 a(x, t) expands the same way with 3+xi in place of 1+3xi.  Row m holds,
for each of the two, the polynomial of degree P that interpolates rho_m at the
zeros of q(xi) = T_{P+1}(1 - 2xi), normalized by q(-1) = 1.  Interpolation at
the zeros of q is arithmetic modulo q, and dividing by 1+xi modulo q costs one
evaluation at -1 and one synthetic division.

The rows are computed in floating point and stored as fixed-point integers.
`RecurrenceAudit` then bounds, in ball arithmetic and from the stored integers
alone, how far they are from satisfying the recurrence.  Run as a program this
module computes, audits and stores the rows of a stage.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import zlib

from flint import arb, ctx

from fixedpoint import pack, to_fixed
from plan import Files, Stage

# Mesh points lie below the cutoff, so the ratio xi = x/t stays in [0, 1].
# The bounds below are written for a ratio interval [0, RATIO_WIDTH].
RATIO_WIDTH = arb(1)


def kernel_rows(degree, order, cutoff, half_width):
    """Yield rows 0..order as pairs of lists of degree+1 monomial coefficients.

    The generator is resumed once per row, at whatever precision the caller
    has set; later rows are smaller and need fewer bits.
    """
    n = degree + 1
    # T_n(1 - 2xi/width) = sum_k (-1)^k b[k] xi^k with b[0] = 1, and q divides it by its value at xi = -1.
    b = [arb(1)]
    width = half_width * 2
    for k in range(n):
        b.append((b[-1] * (4 * (n + k) * (n - k)) / ((2 * k + 2) * (2 * k + 1) * width)).mid())
    norm = sum(b, arb(0))
    q = [((1 if i % 2 == 0 else -1) * v / norm).mid() for i, v in enumerate(b)]

    def divide(v):
        """v/(1+xi) modulo q: subtract v(-1) q, then divide exactly."""
        value = sum(v[::2], arb(0)) - sum(v[1::2], arb(0))
        prev = arb(0)
        quotient = [arb(0)] * n
        for i in range(n, 0, -1):
            prev = (v[i] - (value * q[i]) - prev).mid()
            quotient[i - 1] = prev
        return quotient + [arb(0)]

    zero = [arb(0)] * (n + 1)
    last = [zero, zero]
    older = last
    inverse = 1 / cutoff
    inverse_square = -2 / cutoff ** 2
    for m in range(order + 1):
        row = []
        for side in range(2):
            if m == 0:
                t = [arb(2)] + [arb(0)] * n
            else:
                A, B = (1, 3) if side == 0 else (3, 1)
                p = last[side]
                pp = older[side]
                t = [(inverse * (A * p[i] + (B * p[i - 1] if i else 0)) + inverse_square * pp[i]).mid()
                     for i in range(n + 1)]
            row.append(divide(divide(t)))
        older, last = last, row
        yield [x[:n] for x in row]


def modulus(degree, width):
    """Coefficients of q(xi) = T_{P+1}(1 - 2xi/width)/T_{P+1}(1 + 2/width), as balls."""
    n = degree + 1
    coefficients = [arb(1)]
    for j in range(n):
        coefficients.append(coefficients[-1] * (4 * (n + j) * (n - j)) / ((2 * j + 2) * (2 * j + 1) * width))
    norm = sum(coefficients, arb(0))
    return [((-1) ** j * c / norm) for j, c in enumerate(coefficients)]


class RecurrenceAudit:
    """Bound the defect of supplied rows in the recurrence that defines them.

    For row m and each of the two kernels, the polynomial
        d = (1+xi)^2 p_m - (A + B xi) p_{m-1}/J + 2 p_{m-2}/J^2,   less 2 when m = 0,
    where A + B xi is 1 + 3xi or 3 + xi, has degree P+2.  It would be an exact
    multiple (c_0 + c_1 (1+xi)) q of the modulus if p_m were the exact
    interpolant.  The audit removes that multiple, bounds
    what is left over the ratio interval, and adds a bound for the multiple
    itself, using |q| <= q(0) there.  `error` accumulates the larger of the two
    bounds over the rows.
    """

    def __init__(self, degree, width, cutoff):
        self.degree = degree
        self.width = width
        self.cutoff = cutoff
        self.q = modulus(degree, width)
        self.q_slope = sum(((-1) ** (i - 1) * i * v for i, v in enumerate(self.q) if i), arb(0))
        self.powers = [width ** k for k in range(degree + 3)]
        self.last = [[arb(0)] * (degree + 1) for _ in range(2)]
        self.older = self.last
        self.error = arb(0)

    def check(self, m, row):
        P, U, J = self.degree, self.width, self.cutoff
        errors = []
        for side, poly in enumerate(row):
            A, B = (1, 3) if side == 0 else (3, 1)
            cur = [arb(0), arb(0)] + poly + [arb(0), arb(0)]
            prev = [arb(0)] + self.last[side] + [arb(0), arb(0)]
            old = self.older[side] + [arb(0), arb(0)]
            d = [cur[i + 2] + 2 * cur[i + 1] + cur[i] - (A * prev[i + 1] + B * prev[i]) / J + 2 * old[i] / J ** 2
                 for i in range(P + 3)]
            if m == 0:
                d[0] -= 2
            at_minus_one = sum(d[::2], arb(0)) - sum(d[1::2], arb(0))
            derivative = sum(((-1) ** (i - 1) * i * v for i, v in enumerate(d) if i), arb(0))
            slope = derivative - at_minus_one * self.q_slope
            intercept = at_minus_one + slope
            q = [arb(0)] + self.q + [arb(0)]
            remainder = sum(((v - intercept * q[i + 1] - slope * q[i]).abs_upper() * self.powers[i]
                             for i, v in enumerate(d)), arb(0))
            errors.append(((intercept.abs_upper() + U * slope.abs_upper()) * self.q[0] + remainder).upper())
        self.error += max(errors)
        self.older, self.last = self.last, row


def working_bits(digits, audited):
    """Fixed-point fraction bits of kernel rows and tail factors for `digits` digits."""
    bits = math.ceil(math.log2(10) * (digits + 24) + 90)
    return bits + 180 if audited else bits


def stride_bytes(bits, degree):
    """Bytes per fixed-point integer exchanged with the tail library."""
    return (bits + 2 * degree + 128 + 7) // 8 + 1


def precision_gain(cutoff, degree):
    """Bits by which each successive row may be computed less precisely."""
    return max(0, math.floor(math.log2(float(cutoff) / (16 * (degree + 2) ** 2))) - 1)


def geometry(degree, order, bits, cutoff, width):
    """What identifies a set of stored rows."""
    def dyadic(v):
        mantissa, exponent = v.mid().man_exp()
        return [str(mantissa), int(exponent)]
    return {"degree": degree, "order": order, "bits": bits, "cutoff": dyadic(cutoff), "width": dyadic(width)}


def write_atomically(path, data):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_bytes(data)
    os.replace(partial, path)


def read_rows(folder, degree, order, bits, cutoff, width):
    """The audited defect bound and an iterator over the stored rows, or None."""
    folder = Path(folder)
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text())
    if data["geometry"] != geometry(degree, order, bits, cutoff, width):
        return None

    def rows():
        for m, expected in enumerate(data["sha256"]):
            packed = (folder / f"{m:04d}.z").read_bytes()
            if hashlib.sha256(packed).hexdigest() != expected:
                raise ValueError(f"kernel row {m} does not match its checksum")
            yield zlib.decompress(packed)

    mantissa, exponent = data["defect_upper"]
    return SimpleNamespace(error=arb((int(mantissa), exponent))), rows()


def prepare(digits, cutoff, degree, order, folder):
    """Compute, audit and store the kernel rows for audited factors at `digits` digits."""
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    width = RATIO_WIDTH
    bits = working_bits(digits, audited=True)
    stride = stride_bytes(bits, degree)
    ctx.prec = bits + 2 * degree + 150
    expected = geometry(degree, order, bits, cutoff, width)
    if read_rows(folder, degree, order, bits, cutoff, width) is not None:
        print("stored rows already match", expected, flush=True)
        return
    print("kernel rows", expected, "stride", stride, flush=True)
    audit = RecurrenceAudit(degree, width, cutoff)
    stream = kernel_rows(degree, order, cutoff, arb(1) / 2)
    gain = precision_gain(cutoff, degree)
    hashes = []
    for m in range(order + 1):
        with ctx.workprec(max(192, bits + 225 - m * gain)):
            row = next(stream)
            integers = [[to_fixed(v, bits) for v in line] for line in row]
            audit.check(m, [[arb((v, -bits)) for v in line] for line in integers])
            block = b"".join(pack(v, stride) for line in integers for v in line)
        packed = zlib.compress(block, 1)
        digest = hashlib.sha256(packed).hexdigest()
        path = folder / f"{m:04d}.z"
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            write_atomically(path, packed)
        hashes.append(digest)
        if m % max(5, (order + 1) // 16) == 0:
            print("audited row", m, "of", order, "seconds", round(time.monotonic() - start, 1), flush=True)
    mantissa, exponent = audit.error.upper().man_exp()
    manifest = {"geometry": expected, "stride": stride, "defect_upper": [str(mantissa), int(exponent)],
                "sha256": hashes}
    write_atomically(folder / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    print("defect", audit.error.str(8), "seconds", round(time.monotonic() - start, 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compute, audit and store the kernel rows of a stage.")
    parser.add_argument("stage", type=Path)
    parser.add_argument("--slope", action="store_true", help="rows for the differentiated factors")
    args = parser.parse_args()
    stage = Stage.load(args.stage)
    files = Files(args.stage)
    if args.slope:
        degree, order = stage.slope_tail
        prepare(stage.slope_digits, stage.cutoff, degree, order, files.slope_kernel_rows)
    else:
        degree, order = stage.value_tail
        prepare(stage.digits, stage.cutoff, degree, order, files.kernel_rows)


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    main()
