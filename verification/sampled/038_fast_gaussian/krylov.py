"""Untrusted Lanczos proposals; final certification is in certify_fast.py.

All iteration values are rounded to exact dyadic midpoints.  No Lanczos
convergence assertion, orthogonality assertion, or small-matrix eigensolver
output participates in the final proof.
"""
import time
from flint import acb_mat
from kernel import q


def dot(a,b):
    return sum((x*y for x,y in zip(a,b)),q(0))


def normalize(a):
    norm=dot(a,a).sqrt()
    assert norm>0
    return [(x/norm).mid() for x in a]


def propose(operator,steps,terms,initial=None):
    started=time.monotonic()
    basis=[]
    diagonal=[]
    offdiagonal=[]
    current=normalize([q(1)]*operator.size if initial is None else initial)
    for step in range(steps):
        basis.append(current)
        forward=[x.mid() for x in operator.product(current,terms=terms)]
        action=[x.mid() for x in operator.product(forward,transpose=True,terms=terms)]
        assert all(x.is_finite() for x in action)
        diagonal.append(dot(current,action).mid())
        # Full repeated orthogonalization protects the small spectral directions.
        for repeat in range(2):
            for previous in basis:
                coefficient=dot(previous,action).mid()
                action=[(x-coefficient*y).mid() for x,y in zip(action,previous)]
        beta=dot(action,action).sqrt().mid()
        assert beta>0
        offdiagonal.append(beta)
        current=[(x/beta).mid() for x in action]
        if step%3==0 or step+1==steps:
            print(f'Lanczos {step+1}/{steps}; beta {beta.str(8)}; elapsed {time.monotonic()-started:.2f}s',flush=True)
    projected=acb_mat(steps,steps)
    for i in range(steps):
        projected[i,i]=diagonal[i]
        if i+1<steps:
            projected[i,i+1]=offdiagonal[i]
            projected[i+1,i]=offdiagonal[i]
    eigenvalues,vectors=projected.eig(right=True,algorithm='approx')
    largest=max(range(steps),key=lambda i:float(eigenvalues[i].real))
    coefficients=[vectors[i,largest].real.mid() for i in range(steps)]
    candidate=[sum((coefficients[j]*basis[j][i] for j in range(steps)),q(0)).mid()
               for i in range(operator.size)]
    if candidate[0]<0:
        candidate=[-x for x in candidate]
    # Taking absolute values is allowed for an arbitrary proposal, and permits
    # a positive Schur enclosure even if a numerically insignificant tail flips.
    candidate=[abs(x) for x in candidate]
    candidate=[(x/candidate[0]).mid() for x in candidate]
    print('Lanczos projected eigenvalue',eigenvalues[largest].real.str(20),
          'estimated residual',(offdiagonal[-1]*abs(coefficients[-1])).str(8),flush=True)
    forward=operator.product(candidate,terms=terms)
    forward=[(x.mid()/forward[0].mid()).mid() for x in forward]
    return forward,candidate
