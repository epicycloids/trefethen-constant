"""Gaussian nodes and weights from the Hahn recurrence in Section 2 of the paper.

The bracket constructor uses NumPy proposals and Arb sign certification.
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
