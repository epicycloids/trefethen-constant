"""The trial vector: an approximate solution of the equations that define g.

With the first coordinate pinned to 1, the remaining coordinates y of the
solution satisfy  (lambda - S W) y = (S W) e_0  in the rows other than the
pinned one.  The value of g has an error quadratic in the residual of whatever
vector is used, so the trial vector is needed to only half the digits of the
stage, and nothing about how it is found enters the enclosure.

It is found by a two-grid iteration, applied recursively on a hierarchy of
coarser meshes.  Each level has its own junction and its own panels, sized
for its own working digits, a quarter of those of the level above.  The operator is  lambda - (compact), so
its inverse is 1/lambda plus a smooth part, and the smooth part is transferred
between meshes by the kernel itself (Nystrom interpolation): the coarse
solution is carried to finer nodes by one application of the operator.  The
coarsest level is solved by conjugate gradients in the weighted bilinear form.

Run as a program this module computes and stores the trial vector of a stage.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import time

from flint import arb, ctx

from fixedpoint import pack_vector, unpack_vector
from head import HeadProduct
from mesh import junction_weights, load_rule, panel_rule, retained_mesh, rule_header
from plan import PANEL_RATIO_BITS, SITE_BITS, Files, Stage
from tail import TailFactors


def dot(x, y, w):
    """The weighted bilinear form sum_i w_i x_i y_i, rounded to a point."""
    return sum((a * b * c for a, b, c in zip(x, y, w)), arb(0)).mid()


def conjugate_gradients(operator, rhs, weights, shift, digits, pinned=0):
    """Solve (shift - operator) z = rhs, without the pinned row, to about `digits` digits.

    The iteration is the conjugate gradient method in the bilinear form with
    the given (signed) weights; convergence is judged with their absolute values.
    """
    n = len(rhs)
    z = [arb(0)] * n
    residual = rhs.copy()
    direction = residual.copy()
    absolute = [w.abs_upper() for w in weights]
    rho = dot(residual, residual, weights)
    tolerance = arb(10) ** (-2 * digits)
    for iteration in range(2 * digits + 70):
        image = operator(direction)
        image[pinned] = arb(0)
        step = [(shift * x - y).mid() for x, y in zip(direction, image)]
        alpha = (rho / dot(direction, step, weights)).mid()
        if not alpha.is_finite():
            raise ArithmeticError("conjugate gradient breakdown")
        z = [(x + alpha * y).mid() for x, y in zip(z, direction)]
        residual = [(x - alpha * y).mid() for x, y in zip(residual, step)]
        if dot(residual, residual, absolute) < tolerance:
            return z, iteration + 1
        next_rho = dot(residual, residual, weights)
        beta = next_rho / rho
        direction = [(x + beta * y).mid() for x, y in zip(residual, direction)]
        rho = next_rho
    raise ArithmeticError("conjugate gradient iteration limit")


def trial_mesh(digits, cutoff, stored_rules=()):
    """A mesh for `digits` working digits: junction, corrections, nodes, weights.

    Full panels of ratio 2^6 start at the junction; the last panel is cut to
    end at the cutoff.  A stored panel rule of adequate order is reused for the
    full panels when one is offered.
    """
    junction = math.ceil(1.70 * digits) + 55
    corrections = math.ceil(.80 * digits) + 12
    b = arb(junction) + arb(1) / 2
    nodes, weights = junction_weights(junction, corrections, enclose=False)
    ratio = 2 ** PANEL_RATIO_BITS
    full = []
    left = b
    while left * ratio < cutoff:
        full.append(left)
        left *= ratio
    if len(full) > 0 and cutoff / left < arb("1.5"):
        left = full.pop()

    def add_panels(lefts, panel_ratio, ordinary):
        if not lefts:
            return
        length = arb(panel_ratio).log()
        order = math.ceil((digits + 32) * math.log(10) / math.asinh(4.6 / float(length))) + 3
        with ctx.workprec(math.ceil((digits + 70) * math.log2(10)) + 6 * order + 130):
            candidates = []
            if ordinary:
                for path in stored_rules:
                    if not Path(path).is_file():
                        continue
                    header = rule_header(path)
                    if (header["ratio_bits"] == PANEL_RATIO_BITS and header["site_bits"] == SITE_BITS
                            and order <= header["order"] <= 1.3 * order
                            and header["weight_bits"] >= (digits + 25) * math.log2(10)):
                        candidates.append((header["order"], path))
            if candidates:
                stored_order, path = min(candidates)
                sites, rule_weights = load_rule(path, stored_order, SITE_BITS, digits)
            else:
                sites, rule_weights = panel_rule(order, SITE_BITS, None if ordinary else cutoff / lefts[0])
        for a in lefts:
            for m, v in zip(sites, rule_weights):
                x = a * arb((m, -SITE_BITS))
                nodes.append(x)
                weights.append((x * length * v).mid())

    add_panels(full, ratio, True)
    if left < cutoff:
        add_panels([left], cutoff / left, False)
    order = sorted(range(len(nodes)), key=lambda i: float(nodes[i]))
    return junction, corrections, [nodes[i] for i in order], [weights[i] for i in order]


class Level:
    """The mesh operator on one mesh of the hierarchy, and a solver for it."""

    def __init__(self, digits, cutoff, shift, threads, stored_rules):
        self.digits = digits
        self.cutoff = cutoff
        self.shift = shift
        self.junction, self.corrections, self.nodes, self.weights = trial_mesh(digits, cutoff, stored_rules)
        self.n = len(self.nodes)
        self.degree = math.ceil(1.39 * digits) + 20
        order = math.ceil((digits + 16) / math.log10(.16 * float(cutoff))) + 6
        self.tail = TailFactors.unaudited(digits, self.degree, order, shift, cutoff, threads)
        self.head = HeadProduct(self.nodes, cutoff, self.degree, digits, threads)
        self.coarser = None
        if digits >= 145:
            child_digits = max(55, math.ceil(digits / 4) + 12)
            with ctx.workdps(child_digits + 100):
                child = Level(child_digits, cutoff, shift, threads, stored_rules)
                self.coarser = Transfer(self.nodes, self.weights, child, threads)

    def operator(self, z):
        source = [(a * b).mid() for a, b in zip(z, self.weights * 2)]
        return self.head.apply(source[:self.n], source[self.n:], self.tail)

    def solve(self, rhs, digits):
        """Solve the equations on this mesh, without the pinned row, to about `digits` digits."""
        if self.coarser is None:
            return conjugate_gradients(self.operator, rhs, self.weights * 2, self.shift, digits)
        absolute = [w.abs_upper() for w in self.weights] * 2
        y = [arb(0)] * len(rhs)
        residual = rhs.copy()
        target = arb(10) ** (-2 * digits)
        steps = 0
        for _ in range(3 * digits // max(10, self.coarser.child.digits - 20) + 12):
            correction, count = self.coarser.correct(residual)
            steps += count
            y = [(a + b).mid() for a, b in zip(y, correction)]
            image = self.operator(y)
            image[0] = arb(0)
            residual = [(b - self.shift * v + h).mid() for b, v, h in zip(rhs, y, image)]
            if dot(residual, residual, absolute) < target:
                return y, steps
        raise ArithmeticError("the mesh hierarchy did not reach the requested residual")

    def close(self):
        if self.coarser:
            self.coarser.close()
        self.head.close()
        self.tail.close()


class Transfer:
    """Carry residuals from a fine mesh to a coarser level and corrections back.

    Both directions apply the kernel on the union of the two node sets, with
    the coarser level's tail factors.
    """

    def __init__(self, fine_nodes, fine_weights, child, threads):
        self.child = child
        self.weights = fine_weights
        self.n = len(fine_nodes)
        self.c = child.n

        def key(x):
            mantissa, exponent = x.mid().man_exp()
            return int(mantissa), int(exponent)

        fine_keys = [key(x) for x in fine_nodes]
        coarse_keys = [key(x) for x in child.nodes]
        values = {key(x): x for x in fine_nodes + child.nodes}
        keys = sorted(values, key=lambda k: float(values[k]))
        indices = {v: i for i, v in enumerate(keys)}
        self.union = [values[k] for k in keys]
        self.size = len(keys)
        self.fine_index = [indices[x] for x in fine_keys]
        self.coarse_index = [indices[x] for x in coarse_keys]
        assert self.fine_index[0] == 0 and self.coarse_index[0] == 0
        self.head = HeadProduct(self.union, child.cutoff, child.degree, child.digits, threads)

    def operate(self, z, weights, indices):
        """Apply the operator to a vector living on a subset of the union."""
        m = self.size
        n = len(indices)
        source = [arb(0)] * (2 * m)
        for side in range(2):
            for j, i in enumerate(indices):
                source[side * m + i] = (z[side * n + j] * weights[j]).mid()
        out = self.head.apply(source[:m], source[m:], self.child.tail)
        out[0] = arb(0)
        return out

    def correct(self, residual):
        """An approximate solution of the fine equations for the given residual.

        With Q the operator and r the residual, (lambda - Q)^-1 r is
        r/lambda + (Q r + Q z)/lambda^2, where z solves the coarse equations
        with right-hand side Q r.
        """
        mantissa, exponent = max(v.abs_upper() for v in residual).man_exp()
        scale = arb((1, -int(exponent) - int(mantissa).bit_length()))
        digits = self.child.digits
        with ctx.workdps(digits + 85):
            scaled = [(x * scale).mid() for x in residual]
            image = self.operate(scaled, self.weights, self.fine_index)
            m = self.size
            rhs = [image[s * m + i] for s in range(2) for i in self.coarse_index]
            norm = max(v.abs_upper() for v in rhs)
            if norm > 0:
                mantissa2, exponent2 = norm.man_exp()
                scale2 = arb((1, -int(exponent2) - int(mantissa2).bit_length()))
                rhs = [(x * scale2).mid() for x in rhs]
                z, steps = self.child.solve(rhs, max(20, digits - 14))
                z = [(v / scale2).mid() for v in z]
                second = self.operate(z, self.child.weights, self.coarse_index)
            else:
                steps = 0
                second = [arb(0)] * (2 * m)
            smooth = [((image[s * m + i] + second[s * m + i]) / (scale * self.child.shift ** 2)).mid()
                      for s in range(2) for i in self.fine_index]
        out = [(v / self.child.shift + w).mid() for v, w in zip(residual, smooth)]
        out[0] = arb(0)
        return out, steps

    def close(self):
        self.head.close()
        self.child.close()


def propose(digits, trial_digits, nodes, weights, cutoff, shift, threads, stored_rules):
    """A trial vector on the stage's mesh, from a hierarchy topped at `trial_digits`."""
    start = time.monotonic()
    top = Level(trial_digits, cutoff, shift, threads, stored_rules)
    n = top.n
    print("trial hierarchy:", n, "nodes at", trial_digits, "digits, seconds",
          round(time.monotonic() - start, 2), flush=True)
    e0 = [arb(0)] * (2 * n)
    e0[0] = arb(1)
    rhs = top.operator(e0)
    rhs[0] = arb(0)
    z, steps = top.solve(rhs, min(trial_digits - 13, digits // 2 + 20))
    z[0] = arb(1)
    transfer = Transfer(nodes, weights, top, threads)
    values = transfer.operate(z, top.weights, transfer.coarse_index)
    result = [(values[s * transfer.size + i] / shift).mid() for s in range(2) for i in transfer.fine_index]
    result[0] = arb(0)
    transfer.close()
    print("trial vector after", steps, "conjugate gradient steps and", round(time.monotonic() - start, 2),
          "seconds", flush=True)
    return result


def trial_storage(digits):
    """(fraction bits, bytes per entry) of a stored trial vector."""
    bits = math.ceil((digits / 2 + 60) * math.log2(10))
    return bits, (bits + 256) // 8 + 1


def save_trial(path, z, stage, nodes):
    """Store the vector in fixed point; return it as stored."""
    bits, stride = trial_storage(stage.digits)
    header = {"entries": 2 * nodes, "junction": stage.junction, "corrections": stage.corrections,
              "panels": stage.panels, "panel_order": stage.panel_order, "bits": bits, "stride": stride}
    path = Path(path)
    partial = path.with_suffix(".partial")
    with gzip.open(partial, "wb", compresslevel=2) as stream:
        stream.write((json.dumps(header) + "\n").encode())
        encoded = pack_vector(z, bits, stride)
        stream.write(encoded)
    partial.replace(path)
    return unpack_vector(encoded, 2 * nodes, bits, stride)


def load_trial(path, stage, nodes):
    """Read a stored trial vector, checking that it was made for this mesh."""
    with gzip.open(path, "rb") as stream:
        header = json.loads(stream.readline())
        expected = (2 * nodes, stage.junction, stage.corrections, stage.panels, stage.panel_order)
        found = (header["entries"], header["junction"], header["corrections"], header["panels"],
                 header["panel_order"])
        assert found == expected, "the trial vector was computed for a different mesh"
        z = unpack_vector(stream.read(), 2 * nodes, header["bits"], header["stride"])
    return z, header["bits"]


def main():
    parser = argparse.ArgumentParser(description="Compute and store the trial vector of a stage.")
    parser.add_argument("stage", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stored-rule", action="append", type=Path, default=[],
                        help="a panel rule from another stage that the hierarchy may reuse")
    args = parser.parse_args()
    stage = Stage.load(args.stage)
    files = Files(args.stage)
    digits = stage.digits
    ctx.dps = 3 * digits + 70
    nodes, weights, cutoff = retained_mesh(stage, files.panel_rule)
    with ctx.workdps(digits + 140 + math.ceil(math.log10(float(cutoff)))):
        weights = [w + arb(0) for w in weights]
    ctx.dps = stage.shift_digits
    shift = arb(stage.seed).mid()
    trial_digits = stage.trial_digits
    ctx.dps = trial_digits + 100 + math.ceil(math.log10(float(cutoff)))
    z = propose(digits, trial_digits, nodes, weights, cutoff, shift, args.threads, args.stored_rule)
    save_trial(files.trial, z, stage, len(nodes))
    print("stored the trial vector", flush=True)


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    main()
