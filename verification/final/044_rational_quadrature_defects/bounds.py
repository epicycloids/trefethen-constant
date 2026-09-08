"""Transfer bounds from rigorously enclosed scalar rational Gaussian defects."""
import importlib.util
from pathlib import Path
from flint import arb

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('localized_defect_base',ROOT/'039_localized_lifting'/'bounds.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
q=base.q


def transfer(lower,upper,last,records,cells,sx,sy):
    assert [(a,p) for a,b,p in records if a!=b]==[(c['a'],c['order']) for c in cells]
    assert records[-1][1]==last
    assert lower>1 and upper>=lower and sx>0 and sy>0
    e2=[];e4=[]
    for cell in cells:
        a=cell['a'];assert a>=3
        e2.append(arb(cell['scaled_e2']).upper()/a)
        e4.append(arb(cell['scaled_e4']).upper()/q(a)**3)
    assert all(v>0 for v in e2+e4)
    sum2=sum(e2,q(0));sum4=sum(e4,q(0))
    root4=sum((q(cell['a']).sqrt()*error for cell,error in zip(cells,e4)),q(0))
    p=(sx*sx+sy*sy)/2
    gram=(4*p*sum4).upper()
    d=(lower*lower-gram).lower();assert d>0
    energy=(4*sum4*(upper*p+2*sx*sy*sum2)).upper()
    shift=(energy/d).upper()
    finite_lower=(lower-shift).lower();assert finite_lower>1
    beta=(arb.pi()**2/6-finite_lower*finite_lower).sqrt().upper()
    assert finite_lower>beta
    residual=(q(256,3)*p*root4*root4).upper()
    temple=(residual/(d*(finite_lower-beta))).upper()
    finite_upper=(upper+shift+temple).upper()
    tail=(q(108)/(finite_lower*finite_lower*(finite_lower-beta)*(last-1)**3)).upper()
    return finite_lower,(finite_upper+tail).upper(),{
        'finite_sigma_lower':finite_lower,'finite_sigma_upper':finite_upper,
        'lift_gram_error':gram,'lift_energy_error':energy,'lift_rayleigh_shift':shift,
        'lift_residual_squared':residual,'lift_temple_correction':temple,'finite_section_error':tail,
        'sum_scalar_e2':sum2,'sum_scalar_e4':sum4,'root_weighted_scalar_e4':root4}
