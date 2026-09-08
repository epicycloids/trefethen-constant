"""Untrusted interpolation of a previous candidate onto a finer rule.

This is only a starting vector. No interpolation error estimate participates
in a certificate; final residuals are recomputed using the new operator.
"""
import gzip
import json
import time
from pathlib import Path
from flint import arb,arb_poly
from kernel import q
from rules import gaussian_rule


def interpolate(operator,source_file,witness_file):
    started=time.monotonic()
    source=json.loads(Path(source_file).read_text())
    with gzip.open(witness_file,'rt') as handle:
        witness=json.load(handle)
    assert witness['format']=='exact-dyadic-v1'
    old_y=[arb((int(m),int(e))).mid() for m,e in witness['y']]
    del witness
    norm=sum((v*v for v in old_y),q(0)).sqrt()
    assert norm>0
    levels=[]
    offset=0
    for level in range(source['exponent']):
        a=2**level
        p=source['order']
        if source['adaptive']:
            p=max(1,p-source['decay_numerator']*max(0,a.bit_length()-source['head'].bit_length())//source['decay_denominator'])
        exact=a<source['head'] or a<=p
        count=a if exact else p
        levels.append((a,count,exact,old_y[offset:offset+count]))
        offset+=count
    assert offset==len(old_y)
    tail_coefficient=2*arb(source['weighted_l1_left'])/arb(source['sampled_sigma_lower'])
    assert tail_coefficient>0
    def work(indices):
        result=[]
        for level in indices:
            group=operator.groups[level]
            fallback=[(tail_coefficient*w/(x*x)).mid()
                      for x,w in zip(group.nodes,group.rootweights)]
            if level>=len(levels):
                result.extend(fallback)
                continue
            a,count,exact,values=levels[level]
            if exact and group.count==count:
                result.extend((v/norm).mid() for v in values)
                continue
            if exact:
                roots=[q(2*i-a+1,a-1) for i in range(a)]
                weights=[q(1)]*a
            else:
                roots,weights=gaussian_rule(a,count)
            values=[v/(norm*w.sqrt()) for v,w in zip(values,weights)]
            polynomial=arb_poly.interpolate(roots,values,algorithm='fast')
            targets=[(2*x-3*a+1)/(a-1) for x in group.nodes]
            interpolated=polynomial.evaluate(targets,algorithm='fast')
            for value,weight,backup in zip(interpolated,group.rootweights,fallback):
                value=abs((value*weight).mid())
                result.append(value if value.is_finite() and value>0 else backup)
        return result
    if operator.workers>1:
        from parallel import fork_map,ranges_by_count
        parts=fork_map(work,ranges_by_count(operator.groups,operator.workers))
        candidate=[value.mid() for part in parts for value in part]
    else:
        candidate=work(range(len(operator.groups)))
    assert len(candidate)==operator.size and all(value>0 for value in candidate)
    print(f'Warm starting vector ready in {time.monotonic()-started:.2f}s',flush=True)
    return candidate
