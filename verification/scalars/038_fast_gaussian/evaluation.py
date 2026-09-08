"""Reusable interval polynomial remainder trees for fixed evaluation points.

All divisions are by monic polynomials. Reverse-series inverses and point
product trees are cached; their Arb/Acb errors remain in every evaluation.
"""
from flint import arb_poly,acb_poly,arb_series,acb_series


class EvaluationTree:
    def __init__(self,nodes,max_degree,complex_values=False,leaf_size=16):
        assert nodes and max_degree>=0
        self.count=len(nodes)
        self.maximum=max_degree
        self.poly=acb_poly if complex_values else arb_poly
        self.series=acb_series if complex_values else arb_series
        if self.count<=leaf_size:
            self.nodes=nodes
            self.children=None
            self.modulus=self.poly.from_roots(nodes)
            return
        middle=self.count//2
        child_degree=min(max_degree,self.count-1)
        self.children=(EvaluationTree(nodes[:middle],child_degree,complex_values,leaf_size),
                       EvaluationTree(nodes[middle:],child_degree,complex_values,leaf_size))
        self.modulus=self.children[0].modulus*self.children[1].modulus
        length=max(0,max_degree-self.count+1)
        self.inverse=(1/self.series(list(reversed(self.modulus.coeffs())),prec=length)
                      if length else None)

    def evaluate(self,polynomial):
        assert polynomial.degree()<=self.maximum
        if self.children is None:
            return polynomial.evaluate(self.nodes,algorithm='iter')
        length=polynomial.degree()-self.count+1
        if length>0:
            assert self.inverse is not None
            reverse=self.series(list(reversed(polynomial.coeffs()))[:length],prec=length)
            quotient_reverse=reverse*self.inverse
            quotient=self.poly([quotient_reverse[length-1-k] for k in range(length)])
            polynomial=(polynomial-quotient*self.modulus).truncate(self.count)
        return self.children[0].evaluate(polynomial)+self.children[1].evaluate(polynomial)
