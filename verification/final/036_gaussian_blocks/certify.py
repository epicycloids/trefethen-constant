"""Certified discrete Gaussian block approximation of Trefethen's operator.

See README.md for the finite-rank isometry and analytic error theorem.
Only python-flint is needed. All final bounds use outward Arb arithmetic.
"""

import argparse
import json
import os
import resource
import time
from fractions import Fraction
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'

from flint import arb, arb_mat, ctx, fmpq


def q(a, b=1):
    return arb(fmpq(a, b))


def polynomial_and_derivative(x,beta):
    previous,current=q(1),x
    dprevious,dcurrent=q(0),q(1)
    for b in beta:
        following=x*current-b*previous
        dfollowing=current+x*dcurrent-b*dprevious
        previous,current=current,following
        dprevious,dcurrent=dcurrent,dfollowing
    return current,dcurrent


def certified_nodes(beta,order,solver):
    if solver == 'rump':
        jacobi = arb_mat(order, order)
        for i,b in enumerate(beta):
            jacobi[i,i+1]=jacobi[i+1,i]=b.sqrt()
        roots=jacobi.eig(algorithm='rump')
        assert all(z.imag.contains(0) for z in roots)
        return sorted([z.real for z in roots],key=lambda z:float(z.mid()))
    assert solver == 'bracket'
    import numpy as np
    # Float64 supplies starting points only. Proof comes from disjoint
    # sign-changing rational brackets for a degree-order polynomial.
    bs=np.sqrt(np.array([float(b.mid()) for b in beta]))
    guesses=np.linalg.eigvalsh(np.diag(bs,1)+np.diag(bs,-1)) if order>1 else [0.0]
    nodes=[]
    for guess in guesses:
        x=arb(float(guess))
        for _ in range(12):
            p,dp=polynomial_and_derivative(x,beta)
            assert not dp.contains(0)
            following=(x-p/dp).mid()
            if following == x:
                break
            x=following
        radius=q(2)**(-ctx.prec+2*order+32)
        for attempt in range(32):
            left,right=x-radius,x+radius
            pl,_=polynomial_and_derivative(left,beta)
            pr,_=polynomial_and_derivative(right,beta)
            if (pl>0 and pr<0) or (pl<0 and pr>0):
                nodes.append(left.union(right))
                break
            radius *= 2
        else:
            raise ArithmeticError('could not certify a Gaussian root bracket')
    return nodes


def gaussian_rule(n, order, solver='bracket'):
    """Gaussian rule for counting measure on {0,...,n-1}, mapped to [-1,1]."""
    assert n > order >= 1
    beta = [q(k*k*(n*n-k*k), (4*k*k-1)*(n-1)**2) for k in range(1, order)]
    roots = certified_nodes(beta,order,solver)
    nodes, weights = [], []
    for x in roots:
        assert x > -1 and x < 1
        previous, current, norm = q(0), q(1), q(1)
        for k in range(1, order):
            following = (x*current - (beta[k-2].sqrt()*previous if k > 1 else 0))/beta[k-1].sqrt()
            norm += following*following
            previous, current = current, following
        w = q(n)/norm
        assert w > 0
        nodes.append(x)
        weights.append(w)
    for a, b in zip(nodes, nodes[1:]):
        assert a.upper() < b.lower()
    assert sum(weights, q(0)).contains(n)
    return nodes, weights


def partition(last_exponent, head):
    """Singleton prefix followed by exact doubling blocks through 2**last_exponent-1."""
    assert head >= 16 and head & (head-1) == 0
    assert 2**last_exponent > head
    blocks = [(i, i) for i in range(1, head)]
    a = head
    while a < 2**last_exponent:
        blocks.append((a, 2*a-1))
        a *= 2
    return blocks


def build_rules(blocks, order, solver='bracket', adaptive=False,head=128):
    nodes, weights, records = [], [], []
    for a, b in blocks:
        n = b-a+1
        local_order=max(1,order-(2*max(0,a.bit_length()-head.bit_length()))//5) if adaptive else order
        if n <= local_order:
            # Splitting makes the analytic approximation exactly constant here.
            for j in range(a, b+1):
                nodes.append(q(j)); weights.append(q(1)); records.append((j,j,1))
        else:
            xs, ws = gaussian_rule(n, local_order,solver)
            nodes.extend(q(a+b,2) + q(b-a,2)*x for x in xs)
            weights.extend(ws)
            records.append((a,b,local_order))
    return nodes, weights, records


def approximation_error(blocks, order, rho, method='ellipse'):
    """HS error for each of the two polynomial comparisons in the proof."""
    ratio = q(rho.numerator, rho.denominator)
    inverse = 1/ratio
    assert method in ('ellipse','disk')
    radius_factor = (ratio+inverse)/2 if method == 'ellipse' else ratio
    error2 = q(0)
    records=[(cell if len(cell)==3 else (*cell,order)) for cell in blocks]
    for a,b,p in records:
        c, h = q(a+b,2), q(b-a,2)
        for d,e,rp in records:
            f, k = q(d+e,2), q(e-d,2)
            active = int(b>a)+int(e>d)
            if not active:
                continue
            radius = radius_factor*(h+k)
            real_floor = c+f-radius-1
            assert real_floor > 0
            denominator = real_floor**2-(abs(c-f)+radius+1)
            assert denominator > 0, (a,b,d,e,denominator)
            supremum = 2/denominator
            if active==1:
                tail=inverse**(p if b>a else rp)/(1-inverse)*(2 if method=='ellipse' else 1)
            else:
                tail=(inverse**p+inverse**rp-inverse**(p+rp))/(1-inverse)**2*(4 if method=='ellipse' else 1)
            error2 += (b-a+1)*(e-d+1)*(supremum*tail)**2
    return error2.sqrt()


def kernel_matrix(nodes, weights):
    n = len(nodes)
    rootweights = [w.sqrt() for w in weights]
    matrix = arb_mat(n,n)
    frobenius2 = q(0)
    for i, x in enumerate(nodes):
        for j, y in enumerate(nodes):
            entry = 2*rootweights[i]*rootweights[j]/((x+y-1)**2+x-y+1)
            assert entry > 0
            matrix[i,j] = entry
            frobenius2 += entry**2
        if i % 200 == 0:
            print(f"matrix row {i}/{n}", flush=True)
    return matrix, frobenius2


def midpoint_vector(v):
    scale = v[0,0].mid()
    return arb_mat([[v[i,0].mid()/scale] for i in range(v.nrows())])


def spectral_bounds(matrix, steps, frobenius2=None):
    n = matrix.nrows()
    transpose = matrix.transpose()
    y = arb_mat([[q(1)] for _ in range(n)])
    for step in range(steps):
        x = midpoint_vector(matrix*y)
        y = midpoint_vector(transpose*x)
        if step % 10 == 0:
            print(f"power step {step}/{steps}", flush=True)
    # Freeze exact dyadic midpoint coordinates; proposals need not be accurate.
    x = arb_mat([[x[i,0].mid()] for i in range(n)])
    y = arb_mat([[y[i,0].mid()] for i in range(n)])
    assert all(x[i,0]>0 and y[i,0]>0 for i in range(n)), 'Schur weights must be positive'
    by, btx = matrix*y, transpose*x
    left_ratios = [(by[i,0]/x[i,0]).upper() for i in range(n)]
    right_ratios = [(btx[i,0]/y[i,0]).upper() for i in range(n)]
    # max of exact Arb endpoint numbers; every coordinate is covered.
    alpha = max(left_ratios)
    beta = max(right_ratios)
    upper = (alpha*beta).sqrt()
    xx = sum((x[i,0]**2 for i in range(n)),q(0))
    yy = sum((y[i,0]**2 for i in range(n)),q(0))
    xy = sum((x[i,0]*by[i,0] for i in range(n)),q(0))
    lower = xy/(xx*yy).sqrt()
    if frobenius2 is not None:
        # Temple applied to the finite dilation. The Hilbert--Schmidt mass
        # bounds every singular value other than the first below beta.
        beta_gap=q(1,5)
        assert lower>beta_gap
        assert frobenius2-lower*lower < beta_gap*beta_gap
        sx,sy=xx.sqrt(),yy.sqrt()
        residual2=q(0)
        for i in range(n):
            a=by[i,0]/sy-lower*x[i,0]/sx
            b=btx[i,0]/sx-lower*y[i,0]/sy
            residual2 += (a*a+b*b)/2
        residual_ceiling=residual2.upper()
        assert residual_ceiling >= 0
        temple_upper=(lower+residual_ceiling/(lower-beta_gap)).upper()
        upper=min(upper.upper(),temple_upper)
    return lower, upper


def run(order, exponent, head, bits, steps, rho, output=None, method='ellipse',solver='bracket',adaptive=False,threads=1,closure='temple'):
    ctx.prec = bits
    ctx.threads = threads
    started = time.monotonic()
    blocks = partition(exponent,head)
    nodes, weights, blocks = build_rules(blocks,order,solver,adaptive,head)
    print(f"rules done: {len(nodes)} nodes in {time.monotonic()-started:.2f}s",flush=True)
    error = approximation_error(blocks,order,rho,method)
    print(f"polynomial comparison HS error: {error.str(15)}",flush=True)
    matrix, frobenius2 = kernel_matrix(nodes, weights)
    lower, upper = spectral_bounds(matrix,steps,frobenius2)
    delta = 2*error
    full_lower = lower-delta
    finite_hs_lower = frobenius2.sqrt()-delta
    assert finite_hs_lower > 0
    missing_mass_upper = (arb.pi()**2/6 - finite_hs_lower**2).upper()
    assert missing_mass_upper > 0
    trace_upper = ((upper+delta)**2 + missing_mass_upper).sqrt()
    # A universal finite-section theorem proved in README.md. This is an
    # infinite-tail bound, not an estimate inferred from the reference digits.
    finite_tail = q(648,(2**exponent-2)**3)
    temple_upper = upper+delta+finite_tail
    assert closure in ('temple','trace')
    full_upper = temple_upper if closure=='temple' else trace_upper
    decimal_places=max(1,int(float(-(full_upper.upper()-full_lower.lower()).log()/arb(10).log()))+3)
    decimal_scale=10**decimal_places
    lower_integer=int((full_lower.lower()*decimal_scale).floor().fmpz())
    upper_integer=int((-(-full_upper.upper()*decimal_scale).floor()).fmpz())
    assert q(lower_integer,decimal_scale) <= full_lower.lower()
    assert q(upper_integer,decimal_scale) >= full_upper.upper()
    def decimal(integer):
        s=str(integer).zfill(decimal_places+1)
        return s[:-decimal_places]+'.'+s[-decimal_places:]
    result = {
        "order":order,"exponent":exponent,"head":head,"bits":bits,"steps":steps,
        "rho":str(rho),"method":method,"solver":solver,"adaptive":adaptive,"threads":threads,"closure":closure,
        "nodes":len(nodes),"last_integer":2**exponent-1,
        "polynomial_hs_error":error.str(bits//3),
        "sampled_sigma_lower":lower.str(bits//3),"sampled_sigma_upper":upper.str(bits//3),
        "sampled_hs_squared":frobenius2.str(bits//3),
        "missing_mass_upper":missing_mass_upper.str(bits//3),
        "universal_finite_section_error":finite_tail.str(bits//3),
        "trace_complement_upper":trace_upper.str(bits//3),
        "norm_lower":full_lower.lower().str(bits//3),
        "norm_upper":full_upper.upper().str(bits//3),
        "width":(full_upper.upper()-full_lower.lower()).str(15),
        "decimal_lower":decimal(lower_integer),"decimal_upper":decimal(upper_integer),
        "decimal_denominator":str(decimal_scale),
        "decimal_lower_numerator":str(lower_integer),"decimal_upper_numerator":str(upper_integer),
        "wall_seconds":time.monotonic()-started,
        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    print(json.dumps(result,indent=2),flush=True)
    if output:
        Path(output).write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--order',type=int,default=24)
    parser.add_argument('--exponent',type=int,default=20)
    parser.add_argument('--head',type=int,default=64)
    parser.add_argument('--bits',type=int,default=256)
    parser.add_argument('--steps',type=int,default=24)
    parser.add_argument('--rho',type=Fraction,default=Fraction(2))
    parser.add_argument('--output')
    parser.add_argument('--method',choices=['ellipse','disk'],default='ellipse')
    parser.add_argument('--solver',choices=['bracket','rump'],default='bracket')
    parser.add_argument('--adaptive',action='store_true')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--closure',choices=['temple','trace'],default='temple')
    run(**vars(parser.parse_args()))
