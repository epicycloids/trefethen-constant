"""Exercise the complete recomputation path on a 158-node exact trial."""
import gzip
import json
import os
from fractions import Fraction
from pathlib import Path
import resource
import tempfile
import time

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'

from flint import arb,ctx
from common import HERE,CERTIFICATE,read,module,write,rational
import replay
import computation
import spectral_compression


def dense_check(raw,witness):
    ctx.prec,ctx.threads=2048,1
    with gzip.open(witness,'rt') as handle:
        candidate=json.load(handle)
    x,y=([arb((int(m),int(e))) for m,e in candidate[side]] for side in ('x','y'))
    nodes=[]
    roots=[]
    for a,b,p in raw['quadrature_records']:
        if a==b:
            nodes.append(arb(a));roots.append(arb(1))
        else:
            z,w=spectral_compression.rules.gaussian_rule(a,p)
            nodes.extend(arb(3*a-1)/2+arb(a-1)*v/2 for v in z)
            roots.extend(v.sqrt() for v in w)
    assert len(nodes)==len(x)==len(y)==raw['nodes']
    by=[sum((ri*rj*spectral_compression.kernel(i,j)*v
              for j,rj,v in zip(nodes,roots,y)),arb(0)) for i,ri in zip(nodes,roots)]
    btx=[sum((ri*rj*spectral_compression.kernel(i,j)*v
               for i,ri,v in zip(nodes,roots,x)),arb(0)) for j,rj in zip(nodes,roots)]
    sx=sum((v*v for v in x),arb(0)).sqrt()
    sy=sum((v*v for v in y),arb(0)).sqrt()
    mu=sum((v*w for v,w in zip(x,by)),arb(0))/(sx*sy)
    left=sum(((a/sy-mu*v/sx)**2 for a,v in zip(by,x)),arb(0))
    right=sum(((a/sx-mu*v/sy)**2 for a,v in zip(btx,y)),arb(0))
    assert arb(raw['sampled_sigma_lower']).contains(mu)
    assert arb(raw['directional_left_residual_squared']).contains(left)
    assert arb(raw['directional_right_residual_squared']).contains(right)
    assert arb(raw['finite_dilation_residual_squared']).contains((left+right)/2)


def main():
    started=time.monotonic()
    fixture=HERE/'fixtures'
    with tempfile.TemporaryDirectory(prefix='trefethen-verification-') as temporary:
        work=Path(temporary)
        raw_path=work/'sampled.json'
        raw=replay.replay(fixture/'sampled.json',fixture/'witness.json.gz',raw_path,1536,1)
        dense_check(raw,fixture/'witness.json.gz')
        defects=module('scalar_defects','engine/fast_products/scalar_defects.py')
        scalar=defects.compute(raw_path,2048,(2,4,6))
        records=[tuple(row) for row in raw['quadrature_records']]
        comp,parameters=read(fixture/'compression.json'),read(fixture/'proxy.json')
        spectral_compression.certify(comp,records,scalar['cells'])
        context,small=computation.prepare(raw,scalar,comp['mass_lower'],parameters,2048)
        batches=[computation.gram_batch(raw,scalar,context,start,bits=512)
                 for start in range(0,len(scalar['cells']),32)]
        gram={'context':context,'context_sha256':computation.context_hash(context),'batches':batches}
        result=computation.finish(raw,scalar,context,gram,10**20,2048)
        current=read(CERTIFICATE/'endpoints.json')
        lo=Fraction(int(result['decimal_lower_numerator']),10**20)
        hi=Fraction(int(result['decimal_upper_numerator']),10**20)
        assert lo<Fraction(current['decimal_lower'])<=Fraction(current['decimal_upper'])<hi
        assert small['resolvent']['status']=='certified_directional_resolvent_enclosure'
    print(json.dumps({'status':'passed','nodes':158,'dense_products_checked':True,
        'feature_capture_and_normalized_head_recomputed':True,
        'scalar_defects_compression_gram_lift_and_tail_recomputed':True,
        'seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))


if __name__=='__main__':
    main()
