"""Matrix-free Arb products for the positive Gaussian sampled matrix.

Near blocks use exact rational Cauchy sums and fast polynomial evaluation.
The two far regions use power moments, with explicit geometric remainders.
"""

import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'gaussian_base'))
from certify import q
from rules import gaussian_rule
from flint import arb,acb,arb_poly,acb_poly,arb_series,ctx


class SumTree:
    def __init__(self,nodes):
        self.count=len(nodes)
        if self.count==1:
            self.denominator=arb_poly([nodes[0],q(1)])
            self.children=None
        else:
            middle=self.count//2
            self.children=(SumTree(nodes[:middle]),SumTree(nodes[middle:]))
            self.denominator=self.children[0].denominator*self.children[1].denominator

    def numerator(self,weights):
        if self.children is None:
            return arb_poly([weights[0]])
        left,right=self.children
        return (left.numerator(weights[:left.count])*right.denominator+
                right.numerator(weights[left.count:])*left.denominator)


def coefficients(series,count):
    return [series[k] for k in range(count)]


class TargetGroup:
    def __init__(self,a,nodes,weights):
        self.a=a
        self.nodes=nodes
        self.rootweights=[w.sqrt() for w in weights]
        self.count=len(nodes)
        self.forward=[acb((x-q(3,2))/a,(8*x-1).sqrt()/(2*a)) for x in nodes]
        self.minus=[(x-q(1,2)-(8*x-7).sqrt()/2)/a for x in nodes]
        self.plus=[(x-q(1,2)+(8*x-7).sqrt()/2)/a for x in nodes]


class Group(TargetGroup):
    def __init__(self,a,nodes,weights,terms):
        super().__init__(a,nodes,weights)
        self.scaled=[x/a for x in nodes]
        self.tree=SumTree(self.scaled)
        d=self.tree.denominator
        self.denominator=d
        self.complex_denominator=acb_poly(d.coeffs())
        self.prefix_inverse=1/arb_series([d[self.count-k]*q(-1,2)**k
                                         for k in range(self.count+1)],prec=terms)
        self.inverse_inverse=1/arb_series([d[k]*(-1)**k
                                          for k in range(self.count+1)],prec=terms+1)

    def moments(self,values,terms):
        weights=[w*v for w,v in zip(self.rootweights,values)]
        numerator=self.tree.numerator(weights)
        prefix=arb_series([numerator[self.count-1-k]*q(-1,2)**k
                           for k in range(self.count)],prec=terms)*self.prefix_inverse
        inverse=arb_series([numerator[k]*(-1)**k
                            for k in range(self.count)],prec=terms+1)*self.inverse_inverse
        variation=sum((abs(w) for w in weights),q(0))
        inverse_variation=sum((abs(w)/(x*x) for w,x in zip(weights,self.nodes)),q(0))
        return (numerator,coefficients(prefix,terms),
                [inverse[k+1]/(self.a*self.a) for k in range(terms)],variation,inverse_variation)


def scaled_coefficients(values,ratio):
    factor=q(1)
    result=[]
    for value in values:
        result.append(value*factor)
        factor*=ratio
    return result


class FastKernel:
    def __init__(self,order,exponent,head,terms,adaptive=True,solver='staged',
                 decay_numerator=2,decay_denominator=5,workers=1,evaluation='fast'):
        ctx.cap=terms+1
        self.terms=terms
        self.workers=workers
        self.evaluation=evaluation
        self.groups=[]
        self.records=[]
        self.last=2**exponent-1
        started=time.monotonic()
        specifications=[]
        for level in range(exponent):
            a=2**level
            p=max(1,order-(decay_numerator*max(0,a.bit_length()-head.bit_length()))//decay_denominator) if adaptive else order
            if a<head or a<=p:
                specifications.append((a,a,True))
                self.records.extend((i,i,1) for i in range(a,2*a))
            else:
                specifications.append((a,p,False))
                self.records.append((a,2*a-1,p))
        def solve_rules(chunk):
            values=[]
            for a,p,exact in chunk:
                if exact:
                    xs=[q(i) for i in range(a,2*a)]
                    ws=[q(1)]*a
                else:
                    roots,ws=gaussian_rule(a,p,solver)
                    xs=[q(3*a-1,2)+q(a-1,2)*x for x in roots]
                values.extend(xs)
                values.extend(ws)
            return values
        if workers>1:
            from parallel import fork_map
            total=sum(p if exact else p*p for a,p,exact in specifications)
            chunks=[[]]
            cumulative=0
            for spec in specifications:
                a,p,exact=spec
                chunks[-1].append(spec)
                cumulative+=p if exact else p*p
                if len(chunks)<workers and cumulative>=total*len(chunks)/workers:
                    chunks.append([])
            chunks=[chunk for chunk in chunks if chunk]
            packed=fork_map(solve_rules,chunks)
        else:
            chunks=[specifications]
            packed=[solve_rules(specifications)]
        rules_finished=time.monotonic()
        print(f'Gaussian rules ready in {rules_finished-started:.2f}s',flush=True)
        for chunk,values in zip(chunks,packed):
            offset=0
            for a,p,exact in chunk:
                xs=values[offset:offset+p]
                ws=values[offset+p:offset+2*p]
                offset+=2*p
                self.groups.append(Group(a,xs,ws,terms))
            assert offset==len(values)
        self.size=sum(g.count for g in self.groups)
        self.source_groups=self.groups
        groups_finished=time.monotonic()
        print(f'Polynomial groups ready in {groups_finished-rules_finished:.2f}s',flush=True)
        geometry=self.set_target_groups(self.groups)
        self.build_timings={'rules_seconds':rules_finished-started,
                            'groups_seconds':groups_finished-rules_finished,**geometry}

    def set_target_groups(self,groups):
        """Evaluate the same sources on another rule over the same dyadic cells.

        Both kernel orientations keep these output nodes. Thus transpose=True
        denotes A(source,target) when the two rules differ.
        """
        assert len(groups)==len(self.source_groups)
        assert all(a.a==b.a for a,b in zip(groups,self.source_groups))
        started=time.monotonic()
        self.groups=groups
        self.output_size=sum(g.count for g in groups)
        # Geometry and denominators do not change between products.  Evaluating
        # them once saves about half of the near-field polynomial evaluations.
        self.near=[]
        self.near_evaluators=[]
        if self.workers>1:
            from parallel import fork_map,ranges_by_count
            ranges=ranges_by_count(self.groups,self.workers)
            parts=fork_map(self.near_coefficients,ranges)
        else:
            ranges=[range(len(self.groups))]
            parts=[self.near_coefficients(ranges[0])]
        for levels,values in zip(ranges,parts):
            offset=0
            for level in levels:
                n=self.groups[level].count
                blocks=[]
                for source_level,forward,real_arguments in self.near_arguments(level):
                    real_coefficients=values[offset:offset+2*n]
                    offset+=2*n
                    complex_coefficients=[acb(values[offset+2*i],values[offset+2*i+1])
                                          for i in range(n)]
                    offset+=2*n
                    blocks.append((source_level,forward,complex_coefficients,
                                   real_arguments,real_coefficients))
                self.near.append(blocks)
            assert offset==len(values)
        near_finished=time.monotonic()
        if self.evaluation=='cached':
            from evaluation import EvaluationTree
            maximum=max(g.count for g in self.source_groups)-1
            for group in self.groups:
                self.near_evaluators.append((
                    EvaluationTree(group.forward,maximum,complex_values=True),
                    EvaluationTree(group.minus+group.plus,maximum)))
        return {'near_cache_seconds':near_finished-started,
                'evaluation_cache_seconds':time.monotonic()-near_finished}

    def near_arguments(self,level):
        target=self.groups[level]
        for source_level in range(max(0,level-3),min(len(self.source_groups),level+4)):
            source=self.source_groups[source_level]
            ratio=q(target.a,source.a)
            forward=[x*ratio for x in target.forward]
            real_arguments=([x*ratio for x in target.minus]+
                            [x*ratio for x in target.plus])
            yield source_level,forward,real_arguments

    def near_coefficients(self,levels):
        values=[]
        for level in levels:
            n=self.groups[level].count
            for source_level,forward,real_arguments in self.near_arguments(level):
                source=self.source_groups[source_level]
                low,high=real_arguments[:n],real_arguments[n:]
                algorithm='fast' if self.evaluation=='cached' else self.evaluation
                real_denominators=source.denominator.evaluate(real_arguments,algorithm=algorithm)
                complex_denominators=source.complex_denominator.evaluate(forward,algorithm=algorithm)
                factor=q(2,source.a*source.a)
                real_coefficients=([factor/((h-l)*d) for l,h,d in zip(low,high,real_denominators[:n])]+
                                   [-factor/((h-l)*d) for l,h,d in zip(low,high,real_denominators[n:])])
                complex_coefficients=[-factor/(d*z.imag) for d,z in zip(complex_denominators,forward)]
                assert all(v.is_finite() for v in real_coefficients+complex_coefficients)
                values.extend(real_coefficients)
                for coefficient in complex_coefficients:
                    values.extend([coefficient.real,coefficient.imag])
        return values

    def product(self,values,transpose=False,fast=None,terms=None):
        assert len(values)==self.size
        terms=self.terms if terms is None else terms
        assert 1<=terms<=self.terms
        ctx.cap=terms+1
        algorithm=self.evaluation if fast is None else ('fast' if fast else 'iter')
        numerators,prefixes,suffixes=[],[],[]
        variations,inverse_variations=[],[]
        offset=0
        for group in self.source_groups:
            n,p,s,v,iv=group.moments(values[offset:offset+group.count],terms)
            offset+=group.count
            numerators.append(n); prefixes.append(p); suffixes.append(s)
            variations.append(v); inverse_variations.append(iv)
        for level in range(1,len(self.source_groups)):
            previous=scaled_coefficients(prefixes[level-1],q(1,2))
            prefixes[level]=[a+b for a,b in zip(prefixes[level],previous)]
            variations[level]+=variations[level-1]
        for level in range(len(self.source_groups)-2,-1,-1):
            following=scaled_coefficients(suffixes[level+1],q(1,2))
            suffixes[level]=[a+b for a,b in zip(suffixes[level],following)]
            inverse_variations[level]+=inverse_variations[level+1]
        if self.workers>1:
            from parallel import fork_map,ranges_by_count
            parts=fork_map(lambda levels:self.accumulate(levels,numerators,prefixes,suffixes,
                            variations,inverse_variations,terms,algorithm,transpose),
                           ranges_by_count(self.groups,self.workers))
            return [x for part in parts for x in part]
        return self.accumulate(range(len(self.groups)),numerators,prefixes,suffixes,
                               variations,inverse_variations,terms,algorithm,transpose)

    def accumulate(self,levels,numerators,prefixes,suffixes,variations,inverse_variations,
                   terms,algorithm,transpose):
        result=[]
        remainder=q(4)**(-terms)*(terms+1)
        native_algorithm='fast' if algorithm=='cached' else algorithm
        for level in levels:
            target=self.groups[level]
            a=target.a
            answer=[q(0) for _ in target.nodes]
            # Exact interactions with the seven nearby source scales.
            for source_level,forward,complex_coefficients,real_arguments,real_coefficients in self.near[level]:
                n=numerators[source_level]
                if algorithm=='cached':
                    ratio=q(a,self.source_groups[source_level].a)
                    scaled=scaled_coefficients(n.coeffs(),ratio)
                if transpose:
                    nv=(self.near_evaluators[level][1].evaluate(arb_poly(scaled))
                        if algorithm=='cached' else n.evaluate(real_arguments,algorithm=algorithm))
                    for i in range(target.count):
                        answer[i]+=nv[i]*real_coefficients[i]+nv[i+target.count]*real_coefficients[i+target.count]
                else:
                    nv=(self.near_evaluators[level][0].evaluate(acb_poly(scaled))
                        if algorithm=='cached' else acb_poly(n.coeffs()).evaluate(forward,algorithm=algorithm))
                    for i,(value,factor) in enumerate(zip(nv,complex_coefficients)):
                        answer[i]+=(value*factor).imag
            # All source scales b<=a/16, hence y<a/8.
            if level>=4:
                moments=scaled_coefficients(prefixes[level-4],q(1,8))
                polynomial=arb_poly(moments)
                if transpose:
                    low=[-1/x for x in target.minus]
                    high=[-1/x for x in target.plus]
                    f=polynomial.evaluate(low+high,algorithm=native_algorithm)
                    for i in range(target.count):
                        answer[i]+=q(2,a*a)*(f[i]/target.minus[i]-f[i+target.count]/target.plus[i])/(target.plus[i]-target.minus[i])
                else:
                    arguments=[-1/x for x in target.forward]
                    f=acb_poly(moments).evaluate(arguments,algorithm=native_algorithm)
                    for i,(value,z) in enumerate(zip(f,target.forward)):
                        answer[i]+=-q(2,a*a)*(value/z).imag/z.imag
                error=(q(128,9*a*a)*remainder*variations[level-4]).upper()
                for i in range(target.count):
                    answer[i]+=arb(0,error)
            # All source scales b>=16a, hence y>=16a.
            if level+4<len(self.source_groups):
                moments=scaled_coefficients(suffixes[level+4],q(1,16))
                polynomial=arb_poly(moments)
                if transpose:
                    low=[-x for x in target.minus]
                    high=[-x for x in target.plus]
                    f=polynomial.evaluate(low+high,algorithm=native_algorithm)
                    for i in range(target.count):
                        answer[i]+=2*(target.plus[i]*f[i+target.count]-target.minus[i]*f[i])/(target.plus[i]-target.minus[i])
                else:
                    f=acb_poly(moments).evaluate([-x for x in target.forward],algorithm=native_algorithm)
                    for i,(value,z) in enumerate(zip(f,target.forward)):
                        answer[i]+=2*(z*value).imag/z.imag
                error=(q(32,9)*remainder*inverse_variations[level+4]).upper()
                for i in range(target.count):
                    answer[i]+=arb(0,error)
            result.extend(w*v for w,v in zip(target.rootweights,answer))
        return result

    def flat_nodes_weights(self):
        nodes=[x for g in self.groups for x in g.nodes]
        weights=[w*w for g in self.groups for w in g.rootweights]
        return nodes,weights
