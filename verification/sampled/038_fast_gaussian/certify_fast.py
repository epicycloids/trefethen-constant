"""Certified matrix-free Gaussian computation using route 037's theorem."""
import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from kernel import FastKernel,q
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'037_quadrature_intertwining'))
from bounds import error_bounds,transfer
from flint import arb,ctx


def midpoint(values):
    scale=values[0].mid()
    assert scale>0
    return [(x.mid()/scale).mid() for x in values]


def run(order=24,exponent=30,head=128,terms=70,bits=1024,steps=16,threads=4,adaptive=True,
        proposal_bits=0,proposal_terms=0,method='power',comparison='intertwining',
        rho_numerator=57,rho_denominator=10,decay_numerator=2,decay_denominator=5,
        workers=1,evaluation='fast',candidate_file=None,return_witness=True,
        seed_source=None,seed_witness=None):
    ctx.prec=bits
    ctx.threads=threads
    assert workers==1 or threads==1
    started=time.monotonic()
    operator=FastKernel(order,exponent,head,terms,adaptive,
                        decay_numerator=decay_numerator,decay_denominator=decay_denominator,
                        workers=workers,evaluation=evaluation)
    built=time.monotonic()
    print(f'Kernel ready: {operator.size} nodes in {built-started:.2f}s',flush=True)
    bound_function=transfer
    if comparison=='localized':
        import importlib.util
        path=Path(__file__).resolve().parent.parent/'039_localized_lifting'/'bounds.py'
        spec=importlib.util.spec_from_file_location('localized_bounds',path)
        localized=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(localized)
        rho=q(rho_numerator,rho_denominator)
        delta,gram,hs=localized.error_bounds(operator.records,rho)
        bound_function=lambda lower,upper,last,records: localized.transfer(lower,upper,last,records,rho)
    else:
        assert comparison=='intertwining'
        delta,gram,hs=error_bounds(operator.records)
    proposal_bits=proposal_bits or min(bits,max(512,bits//2+order))
    proposal_terms=proposal_terms or min(terms,terms//2+16)
    assert proposal_bits<=bits and proposal_terms<=terms
    candidate_hash=None
    if candidate_file is not None:
        import gzip
        with gzip.open(candidate_file,'rt') as handle:
            candidate=json.load(handle)
        assert candidate['format']=='exact-dyadic-v1'
        assert len(candidate['x'])==len(candidate['y'])==operator.size
        def decode(value):
            mantissa,exponent=value
            point=arb((int(mantissa),int(exponent)))
            assert point.is_exact() and point>0
            return point
        x=[decode(value) for value in candidate['x']]
        y=[decode(value) for value in candidate['y']]
        candidate_hash=hashlib.sha256(Path(candidate_file).read_bytes()).hexdigest()
        del candidate
        method='witness'
    elif method=='lanczos':
        ctx.prec=proposal_bits
        from krylov import propose
        initial=None
        if seed_source is not None:
            from warm_start import interpolate
            initial=interpolate(operator,seed_source,seed_witness)
        x,y=propose(operator,steps,proposal_terms,initial)
    else:
        ctx.prec=proposal_bits
        assert method=='power'
        y=[q(1)]*operator.size
        for step in range(steps):
            x=midpoint(operator.product(y,terms=proposal_terms))
            y=midpoint(operator.product(x,transpose=True,terms=proposal_terms))
            if step%5==0:
                print(f'Iteration {step}/{steps}; elapsed {time.monotonic()-started:.2f}s',flush=True)
    ctx.prec=bits
    assert all(v>0 for v in x+y)
    by=operator.product(y)
    btx=operator.product(x,transpose=True)
    xx=sum((v*v for v in x),q(0)); yy=sum((v*v for v in y),q(0))
    xy=sum((v*w for v,w in zip(x,by)),q(0))
    mu=xy/(xx*yy).sqrt()
    alpha=max((a/b).upper() for a,b in zip(by,x))
    beta=max((a/b).upper() for a,b in zip(btx,y))
    schur=(alpha*beta).sqrt().upper()
    beta_gap=q(1,5)
    assert hs-mu*mu<beta_gap*beta_gap and mu>beta_gap
    sx,sy=xx.sqrt(),yy.sqrt()
    rootweights=[w for group in operator.groups for w in group.rootweights]
    weighted_l1_left=sum((w*v/sx for w,v in zip(rootweights,x)),q(0))
    weighted_l1_right=sum((w*v/sy for w,v in zip(rootweights,y)),q(0))
    nodes=[node for group in operator.groups for node in group.nodes]
    weighted_first_moment_left=sum((node*w*v/sx for node,w,v in zip(nodes,rootweights,x)),q(0))
    weighted_first_moment_right=sum((node*w*v/sy for node,w,v in zip(nodes,rootweights,y)),q(0))
    residual=q(0)
    for xi,yi,ai,bi in zip(x,y,by,btx):
        r=ai/sy-mu*xi/sx
        s=bi/sx-mu*yi/sy
        residual+=(r*r+s*s)/2
    assert residual.upper()>=0
    temple=(mu+residual.upper()/(mu-beta_gap)).upper()
    sampled_upper=min(schur,temple)
    lower,upper,errors=bound_function(mu.lower(),sampled_upper,operator.last,operator.records)
    width=upper-lower
    digits=max(1,int(float(-width.log()/arb(10).log()))+3)
    scale=10**digits
    lower_integer=int((lower*scale).floor().fmpz())
    upper_integer=int((-(-upper*scale).floor()).fmpz())
    assert q(lower_integer,scale)<=lower and q(upper_integer,scale)>=upper
    def decimal(integer):
        s=str(integer).zfill(digits+1)
        return s[:-digits]+'.'+s[-digits:]
    here=Path(__file__).resolve().parent
    sources=[here/'certify_fast.py',here/'kernel.py',here/'rules.py',here.parent/'037_quadrature_intertwining'/'bounds.py',here.parent/'036_gaussian_blocks'/'certify.py']
    if comparison=='localized':
        sources.append(here.parent/'039_localized_lifting'/'bounds.py')
    if method=='lanczos':
        sources.append(here/'krylov.py')
    if workers>1:
        sources.append(here/'parallel.py')
    if evaluation=='cached':
        sources.append(here/'evaluation.py')
    if seed_source is not None:
        sources.append(here/'warm_start.py')
    try:
        cgroup_peak=int(Path('/sys/fs/cgroup/memory.peak').read_text())
    except (OSError,ValueError):
        cgroup_peak=None
    result={
        'order':order,'exponent':exponent,'head':head,'terms':terms,'bits':bits,
        'steps':steps,'threads':threads,'adaptive':adaptive,'nodes':operator.size,'method':method,
        'workers':workers,'evaluation':evaluation,'cgroup_memory_peak_bytes':cgroup_peak,
        'comparison':comparison,'rho_numerator':rho_numerator,'rho_denominator':rho_denominator,
        'decay_numerator':decay_numerator,'decay_denominator':decay_denominator,
        'quadrature_records':operator.records,
        'proposal_bits':proposal_bits,'proposal_terms':proposal_terms,
        'candidate_sha256':candidate_hash,
        'seed_source_sha256':hashlib.sha256(Path(seed_source).read_bytes()).hexdigest() if seed_source else None,
        'seed_witness_sha256':hashlib.sha256(Path(seed_witness).read_bytes()).hexdigest() if seed_witness else None,
        'sampled_sigma_lower':mu.str(bits//3),'sampled_sigma_upper':sampled_upper.str(bits//3),
        'sampled_schur_upper':schur.str(bits//3),'sampled_temple_upper':temple.str(bits//3),
        'finite_dilation_residual_squared':residual.str(bits//3),
        'weighted_l1_left':weighted_l1_left.str(bits//3),
        'weighted_l1_right':weighted_l1_right.str(bits//3),
        'weighted_first_moment_left':weighted_first_moment_left.str(bits//3),
        'weighted_first_moment_right':weighted_first_moment_right.str(bits//3),
        **{name:value.str(bits//3) for name,value in errors.items()},
        'norm_lower':lower.str(bits//3),'norm_upper':upper.str(bits//3),'width':width.str(20),
        'decimal_lower':decimal(lower_integer),'decimal_upper':decimal(upper_integer),
        'decimal_denominator':str(scale),'decimal_lower_numerator':str(lower_integer),
        'decimal_upper_numerator':str(upper_integer),
        'build_seconds':built-started,'wall_seconds':time.monotonic()-started,
        'build_timings':operator.build_timings,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'peak_child_rss_kib':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        'cpu_seconds':sum(getattr(resource.getrusage(who),field)
                          for who in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]
                          for field in ['ru_utime','ru_stime']),
        'sources_sha256':{str(p.relative_to(here.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    del operator
    def dyadic(value):
        mantissa,exponent=value.man_exp()
        return [str(mantissa),int(exponent)]
    witness=({'format':'exact-dyadic-v1','x':[dyadic(v) for v in x],
              'y':[dyadic(v) for v in y]} if return_witness else None)
    print(json.dumps({key:result[key] for key in ['decimal_lower','decimal_upper','width','wall_seconds','peak_rss_kib']},indent=2),flush=True)
    return result,witness


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name,value in [('order',24),('exponent',30),('head',128),('terms',70),('bits',1024),('steps',16),('threads',1)]:
        parser.add_argument('--'+name,type=int,default=value)
    run(**vars(parser.parse_args()))
