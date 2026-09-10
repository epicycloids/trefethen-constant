"""Use certified sampled l1 norms in localized lifting and correct the tail."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from flint import arb,ctx

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('renormalized_tail',ROOT/'tail_moments'/'bounds.py')
tail=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tail)
localized=tail.localized
q=localized.q


def sampled_norm_bounds(mu,residual,old_upper,hs):
    """Use ||H*q|| and the equal norms of the two real dilation halves."""
    lower=max(mu.lower(),(mu*mu+residual).sqrt().lower())
    beta=(hs-lower*lower).upper().sqrt().upper()
    assert mu>beta
    eta=(residual.upper()/(mu.lower()-beta)**2).upper()
    assert 0<=eta<1
    negative_weight=(eta*eta/(4*(1-eta))).upper()
    balanced=(mu+(residual-2*old_upper*old_upper*negative_weight)/(mu+beta)).lower()
    lower=max(lower,balanced)
    upper=min(old_upper,(mu+residual.upper()/(mu-beta)).upper())
    assert upper>=lower
    return lower,upper,beta


def directional_sampled_bounds(mu,left,right,lower,upper,hs):
    """Enclose the normal-equation residual using separate dilation halves."""
    assert left.upper()>=0 and right.upper()>=0
    lower=max(lower,(mu*mu+left).sqrt().lower(),(mu*mu+right).sqrt().lower())
    beta2=(hs-lower*lower).upper()
    assert beta2>=0
    details={'sampled_squared_other_singular_values_upper':beta2}
    for name,rx,ry in [('right',left,right),('left',right,left)]:
        nu=mu*mu+rx
        assert nu>beta2
        error=(upper*max(q(0),rx.upper()).sqrt()+max(q(0),rx.upper())).upper()
        length_lo=max(q(0),(mu.lower()*max(q(0),ry.lower()).sqrt()-error).lower())
        length_hi=(mu.upper()*max(q(0),ry.upper()).sqrt()+error).upper()
        residual_lo=(length_lo*length_lo).lower()
        residual_hi=(length_hi*length_hi).upper()
        lower=max(lower,(nu+residual_lo/nu).sqrt().lower())
        upper=min(upper,(nu+residual_hi/(nu-beta2)).sqrt().upper())
        assert upper>=lower
        details['normal_'+name+'_rayleigh']=nu
        details['normal_'+name+'_residual_squared']=residual_lo.union(residual_hi)
    details.update(sampled_directional_lower=lower,sampled_directional_upper=upper)
    return lower,upper,details
