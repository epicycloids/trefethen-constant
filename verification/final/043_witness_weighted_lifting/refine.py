"""Use certified sampled l1 norms in localized lifting and correct the tail."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from flint import arb,ctx

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('renormalized_tail',ROOT/'041_renormalized_tail'/'bounds.py')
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


def refine(source,bits=2048,rho_numerator=None,rho_denominator=None,defects_source=None,
           asymptotic_gram=False,norm_residual=False,corner_gap=False,endpoint_guard_digits=3):
    ctx.prec=bits
    assert 3<=endpoint_guard_digits<=32
    d=json.loads(source.read_text())
    records=[tuple(row) for row in d['quadrature_records']]
    last=2**d['exponent']-1
    numerator=rho_numerator or d['rho_numerator']
    denominator=rho_denominator or d['rho_denominator']
    rho=q(numerator,denominator)
    lower=arb(d['sampled_sigma_lower']).lower()
    upper=arb(d['sampled_sigma_upper']).upper()
    residual=arb(d['finite_dilation_residual_squared'])
    hs=localized.error_bounds(records,rho)[2]
    assert hs-lower*lower<q(1,25)
    assert lower>q(1,5)
    proposal_error=(2*q(last).sqrt()*residual.upper().sqrt()/(lower-q(1,5))).upper()
    sx=(arb(d['weighted_l1_left'])+proposal_error).upper()
    sy=(arb(d['weighted_l1_right'])+proposal_error).upper()
    assert not asymptotic_gram or defects_source is not None
    lift_lower,lift_upper=lower,upper
    sampled_details={}
    extra_sources=[]
    gap_ceiling=hs
    gap_details=None
    if corner_gap:
        assert norm_residual
        gap_path=ROOT/'043_witness_weighted_lifting'/'corner_gap.py'
        spec=importlib.util.spec_from_file_location('corner_gap',gap_path)
        gap=importlib.util.module_from_spec(spec);spec.loader.exec_module(gap)
        mass,gap_details=gap.trailing_mass(records)
        gap_ceiling=hs-mass
        sampled_details.update(gap_details)
        extra_sources.append(gap_path)
    if norm_residual:
        lift_lower,lift_upper,beta=sampled_norm_bounds(
            arb(d['sampled_sigma_lower']),residual,upper,gap_ceiling)
        sampled_details.update({'sampled_norm_lower':lift_lower,
                         'sampled_refined_upper':lift_upper,
                         'sampled_remaining_spectrum_upper':beta})
        if 'directional_left_residual_squared' in d:
            left=arb(d['directional_left_residual_squared'])
            right=arb(d['directional_right_residual_squared'])
            assert ((left+right)/2-residual).contains(0)
            lift_lower,lift_upper,details=directional_sampled_bounds(
                arb(d['sampled_sigma_lower']),left,right,lift_lower,lift_upper,gap_ceiling)
            sampled_details.update(details)
    extra={}
    if defects_source is None:
        finite_lower,unrefined_upper,errors=localized.transfer(
            lift_lower,lift_upper,last,records,rho,sampled_l1_bounds=(sx,sy))
    else:
        defects=json.loads(defects_source.read_text())
        if 'quadrature_sha256' in defects:
            assert defects['quadrature_sha256']==hashlib.sha256(json.dumps(d['quadrature_records'],separators=(',',':')).encode()).hexdigest()
        else:
            assert defects['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
        path=ROOT/'044_rational_quadrature_defects'/'bounds.py'
        spec=importlib.util.spec_from_file_location('rational_defect_bounds',path)
        rational=importlib.util.module_from_spec(spec);spec.loader.exec_module(rational)
        if asymptotic_gram:
            gram_path=ROOT/'051_asymptotic_gram'/'bounds.py'
            spec=importlib.util.spec_from_file_location('asymptotic_gram_bounds',gram_path)
            gram=importlib.util.module_from_spec(spec);spec.loader.exec_module(gram)
            sxi=arb(d['weighted_l1_left'])+arb(0,proposal_error)
            syi=arb(d['weighted_l1_right'])+arb(0,proposal_error)
            finite_lower,unrefined_upper,errors=gram.transfer(lift_lower,lift_upper,last,records,defects['cells'],sxi,syi,gap_details)
            extra_sources.extend([gram_path,ROOT/'045_gram_correction'/'bounds.py'])
        else:
            finite_lower,unrefined_upper,errors=rational.transfer(lift_lower,lift_upper,last,records,defects['cells'],sx,sy)
        extra={'scalar_defects_file':defects_source.name,
               'scalar_defects_sha256':hashlib.sha256(defects_source.read_bytes()).hexdigest()}
        extra_sources.append(path)
    finite_upper=errors['finite_sigma_upper']
    fsx,fsy,sum_errors=tail.tail040.finite_sums(
        lower,finite_lower,residual,arb(d['weighted_l1_left']),
        arb(d['weighted_l1_right']),last,records,rho)
    fmx,fmy,moment_errors=tail.finite_moments(
        lower,finite_lower,residual,arb(d['weighted_first_moment_left']),
        arb(d['weighted_first_moment_right']),last,records,rho)
    lower,upper,tail_errors=tail.correct_tail(finite_lower,finite_upper,fsx,fsy,fmx,fmy,last)
    width=upper-lower
    digits=max(1,int(float(-width.log()/arb(10).log()))+endpoint_guard_digits)
    scale=10**digits
    li=int((lower*scale).floor().fmpz())
    ui=int((-(-upper*scale).floor()).fmpz())
    assert q(li,scale)<=lower and q(ui,scale)>=upper
    def decimal(integer):
        value=str(integer).zfill(digits+1)
        return value[:-digits]+'.'+value[-digits:]
    return {'source_file':source.name,
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'bits':bits,'rho_numerator':numerator,'rho_denominator':denominator,
            'norm_residual_refinement':norm_residual,
            'corner_gap_refinement':corner_gap,
            'endpoint_guard_digits':endpoint_guard_digits,
            'quadrature_bound':('asymptotic_gram' if asymptotic_gram else
                                'rational_defects' if defects_source else 'ellipse'),**extra,
            'decimal_lower':decimal(li),'decimal_upper':decimal(ui),
            'decimal_lower_numerator':str(li),'decimal_upper_numerator':str(ui),
            'decimal_denominator':str(scale),'width':width.str(20),
            **{key:value.str(bits//3) if isinstance(value,arb) else value for key,value in
               {**errors,**sampled_details,**sum_errors,**moment_errors,**tail_errors,
                'sampled_l1_proposal_error':proposal_error,
                'sampled_l1_left_upper':sx,'sampled_l1_right_upper':sy}.items()},
            'sources_sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in [Path(__file__),ROOT/'039_localized_lifting'/'bounds.py',
                                           ROOT/'040_corrected_tail'/'bounds.py',ROOT/'041_renormalized_tail'/'bounds.py',*extra_sources]}}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--bits',type=int,default=2048)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rho-numerator',type=int)
    parser.add_argument('--rho-denominator',type=int)
    parser.add_argument('--scalar-defects',type=Path)
    parser.add_argument('--asymptotic-gram',action='store_true')
    parser.add_argument('--norm-residual',action='store_true')
    parser.add_argument('--corner-gap',action='store_true')
    parser.add_argument('--endpoint-guard-digits',type=int,default=3)
    args=parser.parse_args()
    result=refine(args.source,args.bits,args.rho_numerator,args.rho_denominator,args.scalar_defects,
                  args.asymptotic_gram,args.norm_residual,args.corner_gap,args.endpoint_guard_digits)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['decimal_lower','decimal_upper','width']},indent=2))
