"""How many digits each truncation parameter buys.

    python minimal/experiments.py

The method has five truncation parameters: the junction C, the number L of
corrections at the junction, the order M of the tail expansion, the degree P of
the polynomials in the ratio xi, and the number of nodes per panel of the bridge.
Each experiment below varies one of them and holds the others at values large
enough not to matter.  The error of a configuration is measured without
Newton's method: g is evaluated at the known norm, and |g|/g' is the error that
the configuration would make in the norm.

The results are written as plain tables to `note/data/`, where Figures 2 and 3
of the note read them.
"""
from pathlib import Path

from flint import arb, ctx

from minimal import Sizes, scalar

ROOT = Path(__file__).resolve().parent.parent
SLOPE = arb("2.408364849651")  # g'(norm), from the certified computation


def correct_digits(sizes, norm):
    """The number of digits of the norm that the truncations in `sizes` leave correct."""
    error = abs(scalar(norm, sizes)) / SLOPE
    return float(-error.log() / arb(10).log())


def sweep(name, header, configurations, norm):
    rows = [f"{header} digits"]
    for value, sizes in configurations:
        digits = correct_digits(sizes, norm)
        rows.append(f"{value} {digits:.2f}")
        print(name, value, f"{digits:.2f}", flush=True)
    (ROOT / "note" / "data" / f"{name}.dat").write_text("\n".join(rows) + "\n")


def main():
    ctx.dps = 240
    norm = arb((ROOT / "digits" / "decimal.txt").read_text().strip()[:230])
    (ROOT / "note" / "data").mkdir(parents=True, exist_ok=True)

    # No bridge: head 1..C+L, tail from J = C + 1/2.
    sweep("junction", "C", [(C, Sizes(C, C // 2, 120, 46)) for C in range(10, 81, 10)], norm)
    sweep("corrections", "L", [(L, Sizes(70, L, 120, 46)) for L in (0, 1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64)], norm)
    sweep("order-0", "M", [(M, Sizes(70, 45, 120, M)) for M in range(0, 37, 4)], norm)
    sweep("degree-0", "P", [(P, Sizes(70, 45, P, 46)) for P in range(10, 101, 10)], norm)

    # One panel of ratio 64: bridge [J/64, J), tail from J = 64 (C + 1/2).
    sweep("order-1", "M", [(M, Sizes(70, 45, 90, M, 1, 60)) for M in range(0, 17, 2)], norm)
    sweep("nodes", "n", [(n, Sizes(70, 45, 90, 20, 1, n)) for n in range(5, 46, 5)], norm)

    # Two panels: tail from J = 4096 (C + 1/2).
    sweep("order-2", "M", [(M, Sizes(70, 45, 90, M, 2, 60)) for M in range(0, 11, 2)], norm)


if __name__ == "__main__":
    main()
