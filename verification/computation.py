"""Sampled resolvent, Peano sum, monotone lift, and infinite tail."""
from fractions import Fraction
import hashlib
import json

from flint import arb, ctx

from common import geometry, module, pack, unpack, text, rational
import directional
import proxy_error

sampled = module('sampled_bounds','engine/sampled_bounds/refine.py')
precise = module('peano_moments','engine/peano_moments/bounds.py')
monotone = module('monotone','engine/monotone_transfer/bounds.py')


def context_hash(context):
    return hashlib.sha256(json.dumps(context,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def gram_inputs_hash(raw, scalar):
    return context_hash({'geometry':geometry(raw,scalar), 'cells':scalar['cells'],
        'weighted_l1_left':raw['weighted_l1_left'],
        'weighted_l1_right':raw['weighted_l1_right']})


def prepare(raw, scalar, mass, parameters, bits=8192, solve_bits=512):
    ctx.prec,ctx.threads=bits,1
    assert bits>=raw['bits']
    records=geometry(raw,scalar)
    capture=raw['residual_resolvent_capture']
    assert capture['format']=='sampled-resolvent-projections-exact-balls-v1'
    assert capture['status']=='captured_proof_inputs_no_endpoint_applied'
    assert capture['grid_size']==raw['nodes'] and capture['last_integer']==records[-1][1]
    assert capture['verification_bits']==raw['bits']
    mu=arb(raw['sampled_sigma_lower'])
    residual=arb(raw['finite_dilation_residual_squared'])
    assert mu.contains(unpack(capture['rayleigh'])) and residual.contains(unpack(capture['residual_squared']))
    left,right=(arb(raw['directional_'+side+'_residual_squared']) for side in ('left','right'))
    assert residual>=0 and ((left+right)/2-residual).contains(0)
    rho=arb(raw['rho_numerator'])/raw['rho_denominator']
    hs=sampled.localized.error_bounds(records,rho)[2]
    assert hs-mu.lower()**2<arb(1)/25 and mu>arb(1)/5
    mass=arb(mass).lower()
    assert mass>0 and hs-mass-mu.lower()**2>0
    beta=(hs-mass-mu.lower()**2).upper().sqrt().upper()
    norm_upper=arb(raw['sampled_sigma_upper']).upper()
    assert mu>beta and norm_upper>=mu.upper()
    kappa=(beta+(norm_upper-beta)*residual.upper()/(mu.lower()-beta)**2).upper()
    error=proxy_error.enclose(capture,records,parameters)
    delta=unpack(parameters['proxy_error_upper']).upper()
    assert unpack(error['proxy_error_upper']).upper()<=delta
    helper=directional.enclose(capture,delta,left,right,kappa,solve_bits)
    lower=max(mu.lower(),unpack(helper['lower']).lower())
    upper=min(norm_upper,unpack(helper['upper']).upper())
    assert lower<=upper
    proposal_error=(2*arb(records[-1][1]).sqrt()*residual.upper().sqrt()/(mu.lower()-arb(1)/5)).upper()
    snapshot=capture['normalized_singleton_head']
    assert snapshot['normalization']=='left=x/sx; right=y/sy; no dilation sqrt(2)'
    coordinates=snapshot['coordinates']
    h=len(coordinates)
    assert h==snapshot['count'] and records[:h]==[(j,j,1) for j in range(1,h+1)]
    assert all(row['coordinate']==i and row['weight']==1 for i,row in enumerate(coordinates,1))
    x=[unpack(row['left']) for row in coordinates]
    y=[unpack(row['right']) for row in coordinates]
    assert all(v>0 for v in x+y)
    distance=(2*residual.upper().sqrt()/(mu.lower()-beta)).upper()
    assert 0<=distance<1
    head={'corner_size':h,'corner_trial_left':[text(v,bits) for v in x],
        'corner_trial_right':[text(v,bits) for v in y],
        'corner_trial_half_distance_upper':text(distance,bits),
        'corner_head_half_distance_upper':text(distance,bits)}
    context={'bits':bits,'sampled_lower':text(lower,bits),'sampled_upper':text(upper,bits),
        'sampled_beta':text(beta,bits),'proposal_l1_error':text(proposal_error,bits),'head':head,
        'gram_inputs_sha256':gram_inputs_hash(raw,scalar)}
    return context, {'proxy_error':error,'resolvent':helper,'compression_ceiling_upper':pack(kappa),
                     'sampled_hilbert_schmidt_squared_upper':pack(hs.upper())}


def vector_totals(raw,context):
    error=arb(context['proposal_l1_error']).upper()
    return tuple(arb(raw['weighted_l1_'+side])+arb(0,error) for side in ('left','right'))


def gram_batch(raw,scalar,context,start,count=32,bits=1024):
    ctx.prec,ctx.threads=context['bits'],1
    records=geometry(raw,scalar)
    cells=scalar['cells'][start:start+count]
    assert cells and 0<=start<len(scalar['cells'])
    sx,sy=vector_totals(raw,context)
    gram,details=precise.gram_bounds(arb(context['sampled_lower']).lower(),records,cells,
        sx,sy,context['head'],arb(context['sampled_beta']).upper(),bits)
    rows=[]
    for index,cell,row in zip(range(start,start+len(cells)),cells,details['moment_cell_bounds']):
        assert (cell['a'],cell['order'])==(row['a'],row['order'])
        lo,hi=arb(row['gram_lower']).lower(),arb(row['gram_upper']).upper()
        rows.append({'index':index,'a':cell['a'],'order':cell['order'],
                     'gram_lower':text(lo,bits),'gram_upper':text(hi,bits)})
    lower=max(gram.lower(),sum((arb(row['gram_lower']).lower() for row in rows),arb(0)).lower())
    upper=min(gram.upper(),sum((arb(row['gram_upper']).upper() for row in rows),arb(0)).upper())
    assert lower<=upper
    return {'start':start,'stop':start+len(cells),'gram_lower':text(lower,bits),
            'gram_upper':text(upper,bits),'cells':rows,'context_sha256':context_hash(context)}


def aggregate(raw,scalar,context,gram):
    records=geometry(raw,scalar)
    assert gram['context']==context and gram['context_sha256']==context_hash(context)
    seen=[]
    lo,hi=arb(0),arb(0)
    for batch in gram['batches']:
        assert batch['context_sha256']==gram['context_sha256']
        assert [r['index'] for r in batch['cells']]==list(range(batch['start'],batch['stop']))
        for row in batch['cells']:
            i=row['index'];cell=scalar['cells'][i]
            assert (row['a'],row['order'])==(cell['a'],cell['order'])
            assert arb(row['gram_lower']).lower()<=arb(row['gram_upper']).upper()
            seen.append(i)
        bl,bu=arb(batch['gram_lower']).lower(),arb(batch['gram_upper']).upper()
        cell_lower=sum((arb(row['gram_lower']).lower() for row in batch['cells']),arb(0)).lower()
        cell_upper=sum((arb(row['gram_upper']).upper() for row in batch['cells']),arb(0)).upper()
        bl,bu=max(bl,cell_lower),min(bu,cell_upper)
        assert bl<=bu
        lo+=bl;hi+=bu
    assert seen==list(range(len(scalar['cells'])))
    return lo.lower().union(hi.upper())


def finish(raw,scalar,context,gram,denominator,bits=8192):
    ctx.prec,ctx.threads=bits,1
    records=geometry(raw,scalar)
    enclosed=aggregate(raw,scalar,context,gram)
    sl,su=arb(context['sampled_lower']).lower(),arb(context['sampled_upper']).upper()
    gl,gu=enclosed.lower(),enclosed.upper()
    sx,sy=vector_totals(raw,context)
    sxu,syu=sx.upper(),sy.upper()
    mixed=precise.base.previous.base.mixed_error(records,sxu,syu)
    p=(sxu**2+syu**2)/2
    assert all(arb(cell['scaled_e4']).upper()>0 for cell in scalar['cells'])
    root4=sum((arb(cell['a']).sqrt()*arb(cell['scaled_e4']).upper()/arb(cell['a'])**3
               for cell in scalar['cells']),arb(0))
    residual=(arb(256)/3*p*root4**2).upper()
    fl,fu,details=monotone.transfer(sl,su,gl,gu,mixed,residual,arb.pi()**2/6)
    last=records[-1][1]
    mu=arb(raw['sampled_sigma_lower']).lower()
    raw_residual=arb(raw['finite_dilation_residual_squared'])
    rho=arb(raw['rho_numerator'])/raw['rho_denominator']
    fsx,fsy,sum_details=sampled.tail.tail040.finite_sums(mu,fl,raw_residual,
        arb(raw['weighted_l1_left']),arb(raw['weighted_l1_right']),last,records,rho)
    fmx,fmy,moment_details=sampled.tail.finite_moments(mu,fl,raw_residual,
        arb(raw['weighted_first_moment_left']),arb(raw['weighted_first_moment_right']),last,records,rho)
    low,high,tail=sampled.tail.correct_tail(fl,fu,fsx,fsy,fmx,fmy,last)
    assert 0<low<=high
    scale=int(denominator)
    assert scale==10**(len(str(scale))-1)
    l,u=rational(low.lower())*scale,rational(high.upper())*scale
    li,ui=l.numerator//l.denominator,-((-u.numerator)//u.denominator)
    assert li<ui
    places=len(str(scale))-1
    def decimal(n):
        s=str(n).zfill(places+1)
        return s[:-places]+'.'+s[-places:]
    return {'decimal_lower_numerator':str(li),'decimal_upper_numerator':str(ui),
        'decimal_denominator':str(scale),'decimal_lower':decimal(li),'decimal_upper':decimal(ui),
        'gram_lower':text(gl,bits),'gram_upper':text(gu,bits),
        'mixed_error_upper':text(mixed,bits),'lift_residual_squared_upper':text(residual,bits),
        'finite_lower':text(fl,bits),'finite_upper':text(fu,bits),
        'details':{k:text(v,bits) for k,v in {**details,**sum_details,**moment_details,**tail}.items()}}
