"""Faster construction of the same certified discrete Gaussian rules.

Newton iterations are proposals at increasing precision. Root certification
still uses disjoint sign-changing brackets at the final precision.
"""
from certify import q,polynomial_and_derivative,gaussian_rule as original_rule
from flint import arb,ctx


def gaussian_rule(n,order,solver='staged'):
    if solver!='staged':
        return original_rule(n,order,solver)
    assert n>order>=1
    bits=ctx.prec
    beta=[q(k*k*(n*n-k*k),(4*k*k-1)*(n-1)**2) for k in range(1,order)]
    import numpy as np
    bs=np.sqrt(np.array([float(b.mid()) for b in beta]))
    guesses=np.linalg.eigvalsh(np.diag(bs,1)+np.diag(bs,-1)) if order>1 else [0.0]
    nodes=[]
    for guess in guesses:
        x=arb(float(guess))
        # The monic recurrence can lose precision before a Newton correction
        # is formed. Guard bits grow with degree, including at the first stage.
        precision=min(bits,max(128,2*order+64))
        try:
            while True:
                ctx.prec=precision
                for repeat in range(2):
                    p,dp=polynomial_and_derivative(x,beta)
                    assert not dp.contains(0)
                    x=(x-p/dp).mid()
                if precision==bits:
                    break
                precision=min(bits,2*precision)
        finally:
            ctx.prec=bits
        radius=q(2)**(-bits+2*order+32)
        for attempt in range(32):
            left,right=x-radius,x+radius
            pl,_=polynomial_and_derivative(left,beta)
            pr,_=polynomial_and_derivative(right,beta)
            if (pl>0 and pr<0) or (pl<0 and pr>0):
                nodes.append(left.union(right))
                break
            radius*=2
        else:
            raise ArithmeticError('could not certify a staged Gaussian root')
    root_beta=[b.sqrt() for b in beta]
    inverse_root_beta=[1/b for b in root_beta]
    weights=[]
    for x in nodes:
        assert x>-1 and x<1
        previous,current,norm=q(0),q(1),q(1)
        for k in range(1,order):
            following=(x*current-(root_beta[k-2]*previous if k>1 else 0))*inverse_root_beta[k-1]
            norm+=following*following
            previous,current=current,following
        weights.append(q(n)/norm)
    assert all(w>0 for w in weights)
    assert all(a.upper()<b.lower() for a,b in zip(nodes,nodes[1:]))
    assert sum(weights,q(0)).contains(n)
    return nodes,weights
