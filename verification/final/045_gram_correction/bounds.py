"""Second-order Gaussian correction from an enclosed Gram difference."""
import importlib.util
from pathlib import Path
from flint import arb

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('rational_gram_base',ROOT/'044_rational_quadrature_defects'/'bounds.py')
rational=importlib.util.module_from_spec(spec);spec.loader.exec_module(rational)
q=rational.q


def mixed_error(records,sx,sy):
    active=[(a,p) for a,b,p in records if a!=b]
    assert active and all(a>=64 for a,p in active)
    s2=sum((q(5)**(-2*p)/(a*a) for a,p in active),q(0))
    return (q(1562500)*sx*sy*s2*s2).upper()


def correct(lower,upper,residual,gram_proposal,gram_quadrature_error,
            last,records,cells,sx,sy):
    _,_,old=rational.transfer(lower,upper,last,records,cells,sx,sy)
    delta=(q(64,3)*sum((arb(c['scaled_e4']).upper()/q(c['a'])**2 for c in cells),q(0))).upper()
    proposal_error=(4*delta*residual.upper().sqrt()/(lower-q(1,5))).upper()
    gram=gram_proposal+arb(0,(proposal_error+gram_quadrature_error).upper())
    sigma=lower.union(upper)
    d=sigma*sigma+gram
    assert d>0
    mixed=mixed_error(records,sx,sy)
    rayleigh=sigma+sigma*gram/d+arb(0,(mixed/d.lower()).upper())
    finite_lower=rayleigh.lower()
    assert finite_lower>1
    beta=(arb.pi()**2/6-finite_lower*finite_lower).sqrt().upper()
    assert finite_lower>beta
    temple=(old['lift_residual_squared']/(d.lower()*(finite_lower-beta))).upper()
    finite_upper=(rayleigh.upper()+temple).upper()
    return finite_lower,finite_upper,{
        'gram_proposal':gram_proposal,'gram_quadrature_error':gram_quadrature_error,
        'gram_candidate_transport_error':proposal_error,'gram_exact_enclosure':gram,
        'double_quadrature_error':mixed,'lift_norm_squared':d,
        'lift_rayleigh_enclosure':rayleigh,'lift_temple_correction':temple,
        'finite_sigma_lower':finite_lower,'finite_sigma_upper':finite_upper,
        'source_gram_operator_error':delta}
