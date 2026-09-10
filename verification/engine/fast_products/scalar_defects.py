"""Gaussian scalar defects evaluated through a Jacobi resolvent.

A formal power series of the finite Jacobi continued fraction gives the
requested even inverse moments without computing quadrature nodes.
Every coefficient is computed in outward Arb arithmetic.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from flint import arb, arb_series, ctx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gaussian_base'))
from certify import q


def cell_defects(a, order, powers=(2, 4)):
    assert a > order >= 1
    assert powers and all(isinstance(s, int) and s >= 2 and s % 2 == 0 for s in powers)
    length = max(powers)
    old_cap = ctx.cap
    try:
        ctx.cap = length
        # The scaled variable is u=(t-1/2)/a for t=a,...,2*a-1.
        diagonal = arb_series([q(3*a-2, 2*a), q(1)], prec=length)
        fraction = 1 / diagonal
        for k in range(order-1, 0, -1):
            squared_offdiagonal = q(k*k*(a*a-k*k), 4*a*a*(4*k*k-1))
            fraction = 1 / (diagonal - squared_offdiagonal * fraction)
        values = []
        for power in powers:
            integer = (q(power).zeta(q(2*a-1, 2)) -
                       q(power).zeta(q(4*a-1, 2))) * q(a)**(power-1)
            # [z^(s-1)] F(z) = (-1)^(s-1) sum (w/a)/u^s.
            defect = integer + fraction[power-1]
            assert defect.is_finite() and defect.upper() > 0
            values.append(defect)
        return values
    finally:
        ctx.cap = old_cap


def compute(source, bits, powers=(2, 4)):
    started = time.monotonic()
    ctx.prec = bits
    ctx.threads = 1
    data = json.loads(source.read_text())
    assert all(a == b or b == 2*a-1 for a, b, p in data['quadrature_records'])
    active = [(a, p) for a, b, p in data['quadrature_records'] if a != b]
    assert all(a >= 3 and p < a for a, p in active)
    cells = []
    for a, p in active:
        values = cell_defects(a, p, powers)
        cells.append({'a': a, 'order': p,
                      **{'scaled_e'+str(s): v.str(bits//3) for s, v in zip(powers, values)}})
    return {'source_file': source.name,
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'quadrature_sha256': hashlib.sha256(json.dumps(
                data['quadrature_records'], separators=(',', ':')).encode()).hexdigest(),
            'bits': bits, 'workers': 1, 'powers': list(powers), 'method': 'jacobi-resolvent-series',
            'cells': cells, 'wall_seconds': time.monotonic()-started,
            'sources_sha256': {str(path.relative_to(ROOT)):
                hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(__file__), ROOT/'gaussian_base'/'certify.py')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bits', type=int, default=4096)
    parser.add_argument('--powers', type=int, nargs='+', default=[2, 4])
    args = parser.parse_args()
    result = compute(args.source, args.bits, tuple(args.powers))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'cells': len(result['cells']),
                      'wall_seconds': result['wall_seconds']}))


if __name__ == '__main__':
    main()
