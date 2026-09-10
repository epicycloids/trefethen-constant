"""A finite compression that bounds trailing squared singular values."""
from fractions import Fraction
import sys

from flint import arb, arb_mat, ctx

from common import HERE, module, unpack, pack, rational

sys.path.insert(0,str(HERE/'engine/gaussian_base'))
rules = module('rules','engine/gaussian/rules.py')
defects = module('scalar_defects','engine/fast_products/scalar_defects.py')


def kernel(x,y):
    return 2/((x+y-1)**2+x-y+1)


def matrix(certificate, records, cells, check_rules=True):
    size = certificate['corner_size']
    assert records[:size]==[(j,j,1) for j in range(1,size+1)]
    starts = certificate['additional_row_blocks']
    assert starts==certificate['additional_column_blocks']
    assert starts==sorted(set(starts)) and starts[0]>size
    assert all(2*a<=b for a,b in zip(starts,starts[1:]))
    assert [row['a'] for row in certificate['auxiliary_rules']]==starts
    lookup = {c['a']:c for c in cells}
    auxiliary = []
    for record in certificate['auxiliary_rules']:
        a = record['a']
        block = [row for row in records if row[0]<=2*a-1 and row[1]>=a]
        if block==[(j,j,1) for j in range(a,2*a)]:
            live = arb(0)
        else:
            assert block==[(a,2*a-1,lookup[a]['order'])]
            live = (arb(lookup[a]['scaled_e2'])/a).upper()
        cap = arb(record['live_e2_upper'])
        assert 0<=live<=cap.lower()
        nodes = [arb(v) for v in record['nodes']]
        weights = [arb(v) for v in record['weights']]
        order = record['auxiliary_order']
        assert len(nodes)==len(weights)==order and 1<=order<a
        assert all(a<x<2*a-1 for x in nodes) and all(w>0 for w in weights)
        assert sum(weights,arb(0)).contains(a)
        aux_error = arb(record['auxiliary_e2_upper'])
        if check_rules:
            with ctx.workprec(max(ctx.prec,384)):
                exact_nodes, exact_weights = rules.gaussian_rule(a,order)
                center, scale = arb(3*a-1)/2,arb(a-1)/2
                for saved,value in zip(nodes,exact_nodes):
                    assert saved.contains(center+scale*value)
                for saved,value in zip(weights,exact_weights):
                    assert saved.contains(value)
                assert (defects.cell_defects(a,order,(2,))[0]/a).upper()<=aux_error.lower()
        auxiliary.append((a,nodes,weights,(cap.upper()+aux_error.upper()).upper()))
    def interval(value,error):
        return max(arb(0),(value.lower()-error).lower()).union((value.upper()+error).upper())
    def row(rule,j):
        a,x,w,e = rule
        value=sum((wi*kernel(xi,arb(j)) for xi,wi in zip(x,w)),arb(0))
        return interval(value,2*e)/arb(a).sqrt()
    def column(i,rule):
        a,y,w,e = rule
        value=sum((wi*kernel(arb(i),yi) for yi,wi in zip(y,w)),arb(0))
        return interval(value,2*e)/arb(a).sqrt()
    def double(left,right):
        a,x,wx,ex=left
        b,y,wy,ey=right
        value=sum((u*v*kernel(i,j) for i,u in zip(x,wx) for j,v in zip(y,wy)),arb(0))
        return interval(value,2*b*ex+2*a*ey)/arb(a*b).sqrt()
    entries=[[kernel(arb(i),arb(j)) for j in range(1,size+1)]
             +[column(i,rule) for rule in auxiliary] for i in range(1,size+1)]
    entries += [[row(rule,j) for j in range(1,size+1)]
                +[double(rule,other) for other in auxiliary] for rule in auxiliary]
    assert len(entries)==certificate['compressed_rows']==certificate['compressed_columns']
    assert all(value>0 for row in entries for value in row)
    return arb_mat(entries)


def propose_basis(matrix, rank):
    import numpy as np
    proposal=np.array([[float(matrix[i,j].mid()) for j in range(matrix.ncols())]
                       for i in range(matrix.nrows())])
    _,_,vt=np.linalg.svd(proposal,full_matrices=False)
    return [[list(map(str,float(vt[k,i]).as_integer_ratio())) for k in range(rank)]
            for i in range(matrix.ncols())]


def certify(certificate, records, cells, bits=256):
    with ctx.workprec(bits):
        matrix_value=matrix(certificate,records,cells)
        trial=certificate['trial_basis']
        rank=certificate['corner_trial_rank']
        assert len(trial)==matrix_value.ncols() and all(len(row)==rank for row in trial)
        assert 3<=rank<=matrix_value.ncols()
        basis=arb_mat([[arb(int(n))/int(d) for n,d in row] for row in trial])
        gram=basis.transpose()*basis
        norm=(1+sum(((gram[i,j]-int(i==j))**2
                      for i in range(rank) for j in range(rank)),arb(0)).sqrt()).upper()
        product=matrix_value*basis
        eigenvalues=(product.transpose()*product).eig()
        assert all(v.is_finite() and v.imag.contains(0) for v in eigenvalues)
        theta=sorted((v.real for v in eigenvalues),key=lambda v:v.lower(),reverse=True)
        assert all(theta[i].lower()>theta[i+1].upper() for i in range(rank-1)) and theta[-1]>0
        mass=(sum((v.lower() for v in theta[2:]),arb(0))/norm).lower()
        claimed=arb(certificate['mass_lower'])
        assert 0<claimed.lower() and claimed.upper()<=mass
        return claimed.lower(), {'mass_lower':pack(mass),'basis_norm_squared_upper':pack(norm),
                         'compressed_eigenvalues':[pack(v) for v in theta]}
