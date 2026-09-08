"""Enclose two scalar Gaussian defects on each nontrivial counting cell."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'036_gaussian_blocks'))
sys.path.insert(0,str(ROOT/'038_fast_gaussian'))
from certify import q
from rules import gaussian_rule
from parallel import fork_map,ranges_by_count
from flint import arb,ctx


def cell_defects(a,p):
    roots,weights=gaussian_rule(a,p)
    nodes=[q(3*a-1,2)+q(a-1,2)*t for t in roots]
    out=[]
    for power in [2,4]:
        integer=(q(power).zeta(q(2*a-1,2))-q(power).zeta(q(4*a-1,2)))*q(a)**(power-1)
        gaussian=sum((w/a*(q(a)/(x-q(1,2)))**power for x,w in zip(nodes,weights)),q(0))
        defect=integer-gaussian
        assert defect.is_finite() and defect.upper()>0
        out.append(defect)
    return out


def compute(source,bits,workers):
    started=time.monotonic()
    ctx.prec=bits
    ctx.threads=1
    d=json.loads(source.read_text())
    active=[(a,p) for a,b,p in d['quadrature_records'] if a!=b]
    assert all(a>=3 and p<a for a,p in active)
    def work(indices):
        return [v for i in indices for v in cell_defects(*active[i])]
    if workers>1:
        groups=[SimpleNamespace(count=p**3) for a,p in active]
        parts=fork_map(work,ranges_by_count(groups,workers))
        values=[v for part in parts for v in part]
    else:
        values=work(range(len(active)))
    assert len(values)==2*len(active)
    cells=[{'a':a,'order':p,'scaled_e2':values[2*i].str(bits//3),
            'scaled_e4':values[2*i+1].str(bits//3)} for i,(a,p) in enumerate(active)]
    sources=[Path(__file__),ROOT/'038_fast_gaussian'/'rules.py',
             ROOT/'038_fast_gaussian'/'parallel.py',ROOT/'036_gaussian_blocks'/'certify.py']
    return {'source_file':source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'quadrature_sha256':hashlib.sha256(json.dumps(d['quadrature_records'],separators=(',',':')).encode()).hexdigest(),
            'bits':bits,'workers':workers,'cells':cells,'wall_seconds':time.monotonic()-started,
            'sources_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--bits',type=int,default=2656)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    result=compute(args.source,args.bits,args.workers)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'cells':len(result['cells']),'wall_seconds':result['wall_seconds']}),flush=True)
