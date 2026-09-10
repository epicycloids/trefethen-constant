"""Exact scalar transport and local module loading."""
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from flint import arb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CERTIFICATE = ROOT/'certificate'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def module(name, relative):
    key = '_certificate_'+name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE/relative)
        result = importlib.util.module_from_spec(spec)
        sys.modules[key] = result
        spec.loader.exec_module(result)
    return sys.modules[key]


def pack(value):
    assert value.is_finite()
    m,e = value.mid().man_exp()
    r,s = value.rad().man_exp()
    return [str(m), int(e), str(r), int(s)]


def unpack(value):
    m,e,r,s = value
    return arb((int(m),int(e)), (int(r),int(s)))


def rational(value):
    value = value.fmpq()
    return Fraction(int(value.p), int(value.q))


def text(value, bits):
    return value.str((bits*30103+99999)//100000+8)


def geometry(raw, scalar):
    records = [tuple(row) for row in raw['quadrature_records']]
    assert records and records[0] == (1,1,1)
    assert all(a==b and p==1 or b==2*a-1 and 1<=p<a for a,b,p in records)
    assert all(left[1]+1==right[0] for left,right in zip(records,records[1:]))
    assert records[-1][1] == 2**raw['exponent']-1
    assert sum(p for a,b,p in records) == raw['nodes']
    signature = hashlib.sha256(json.dumps(records,separators=(',',':')).encode()).hexdigest()
    assert signature == scalar['quadrature_sha256']
    assert [(a,p) for a,b,p in records if a!=b] == [(c['a'],c['order']) for c in scalar['cells']]
    return records
