"""Enclose the leading Gram defect from scalar errors and singular-vector decay."""
import bisect
import importlib.util
from pathlib import Path
from flint import arb

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('asymptotic_gram_base',ROOT/'gram_transfer'/'bounds.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
q=base.q


def capped_sum(gamma_numerator,gamma_denominator,envelope,total,boundaries,cache,heads=(0,),trial=None,distance=None):
    """Upper bound sum sqrt(w_i)*v_i*min(gamma*c_i,1)."""
    gamma=q(gamma_numerator,gamma_denominator)
    threshold=gamma_denominator//gamma_numerator
    index=bisect.bisect_left(boundaries,threshold)
    choices={boundaries[min(index,len(boundaries)-1)],boundaries[max(0,index-1)]}
    values=[total]
    for m in heads:
        k=min(m,threshold)
        head=(gamma*gamma*q(k*(k+1)*(2*k+1),6)+m-k).sqrt()
        if trial is not None:
            assert m<=len(trial) and distance>=0
            observed=sum((min(gamma*j,q(1))*trial[j-1] for j in range(1,m+1)),q(0))
            head=min(head.upper(),(observed+distance*head).upper())
        for original_h in choices:
            h=max(m,original_h)
            for n in [m,h]:
                if n not in cache:
                    cache[n]=(q(n+1).digamma()+arb.const_euler(),q(2).zeta(q(n+1)))
            harmonic,tail=cache[h]
            values.append((head+envelope*(gamma*(harmonic-cache[m][0])+tail)).upper())
    return min(values)


def gram_bounds(lower,records,cells,sx_interval,sy_interval,corner_details=None):
    full = [(a,p) for a,b,p in records if a!=b]
    indices = [full.index((c['a'],c['order'])) for c in cells]
    assert indices == sorted(set(indices))
    assert all(a>=1 and b>=a for a,b,p in records)
    assert all(a==b or b==2*a-1 for a,b,p in records)
    assert records[0][0]==1 and all(records[i][0]==records[i-1][1]+1 for i in range(1,len(records)))
    assert sx_interval>0 and sy_interval>0 and lower>1
    sx,sy=sx_interval.upper(),sy_interval.upper()
    kx=(2*sy/lower).upper()
    ky=(q(16,7)*sx/lower).upper()
    boundaries=[0]+[b for a,b,p in records]
    assert boundaries==sorted(set(boundaries))
    prefix=0
    for a,b,p in records:
        if a!=b:break
        prefix=b
    heads=[m for m in [0,1,2,4,8,16,32,64,128] if m<=prefix]
    tx_trial=ty_trial=distance=None
    if corner_details is not None:
        assert corner_details['corner_size']>=max(heads)
        tx_trial=[arb(v) for v in corner_details['corner_trial_left']]
        ty_trial=[arb(v) for v in corner_details['corner_trial_right']]
        distance=arb(corner_details['corner_trial_half_distance_upper']).upper()
    cache={}
    gl=q(0);gu=q(0);absolute=q(0);leading=q(0);downward=q(0)
    for cell in cells:
        a,p=cell['a'],cell['order']
        assert a>=64
        e4=arb(cell['scaled_e4'])/q(a)**3
        assert e4.upper()>0
        # The exact Gaussian error is positive even when subtraction only
        # resolves an interval containing zero (nearly exact early cells).
        e4=max(q(0),e4.lower()).union(e4.upper())
        # gamma_U=2*E5/E4; gamma_V=(4/3)*E5/E4.
        ty=capped_sum(2*p+4,2*a-1,ky,sy,boundaries,cache,heads,ty_trial,distance)
        tx=capped_sum(2*(2*p+4),3*(2*a-1),kx,sx,boundaries,cache,heads,tx_trial,distance)
        center=2*(sx_interval*sx_interval+sy_interval*sy_interval)*e4
        error=((4*sy*ty+8*sx*tx)*e4.upper()).upper()
        signed_lower=(-2*sx*sx*e4.upper()).lower()
        gl+=max((center-error).lower(),signed_lower)
        # Every real U shift from t-1/2 is at least 1/2. Compare the
        # positive Peano integrand with t^-4 on [a,2*a-1].
        theta=(1-q(1,2*(2*a-1)))**(2*p+4)
        gu+=(2*(sx_interval*sx_interval+theta*sy_interval*sy_interval)*e4).upper()
        absolute+=2*(sx*sx+sy*sy)*e4.upper()
        leading+=center
        downward+=error
    gram=gl.lower().union(gu.upper())
    return gram,{'gram_exact_enclosure':gram,'gram_leading_model':leading,
                 'gram_model_downward_error':downward,
                 'previous_absolute_gram_bound':absolute,
                 'pointwise_left_envelope':kx,'pointwise_right_envelope':ky}


def transfer(lower,upper,last,records,cells,sx_interval,sy_interval,corner_details=None):
    sx,sy=sx_interval.upper(),sy_interval.upper()
    _,_,old=base.rational.transfer(lower,upper,last,records,cells,sx,sy)
    gram,details=gram_bounds(lower,records,cells,sx_interval,sy_interval,corner_details)
    sigma=lower.union(upper)
    d=sigma*sigma+gram
    assert d>0
    mixed=base.mixed_error(records,sx,sy)
    rayleigh=sigma+sigma*gram/d+arb(0,(mixed/d.lower()).upper())
    finite_lower=rayleigh.lower();assert finite_lower>1
    beta=(arb.pi()**2/6-finite_lower*finite_lower).sqrt().upper()
    assert finite_lower>beta
    temple=(old['lift_residual_squared']/(d.lower()*(finite_lower-beta))).upper()
    finite_upper=(rayleigh.upper()+temple).upper()
    tail=(q(108)/(finite_lower*finite_lower*(finite_lower-beta)*(last-1)**3)).upper()
    return finite_lower,(finite_upper+tail).upper(),{
        **details,'double_quadrature_error':mixed,'lift_norm_squared':d,
        'lift_rayleigh_enclosure':rayleigh,'lift_temple_correction':temple,
        'lift_residual_squared':old['lift_residual_squared'],
        'finite_sigma_lower':finite_lower,'finite_sigma_upper':finite_upper,
        'finite_section_error':tail}
