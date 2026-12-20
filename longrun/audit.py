"""Standard-library audit of longrun/traces.csv.gz, without network or models."""
import csv, gzip, math
from collections import defaultdict
from pathlib import Path

here=Path(__file__).resolve().parent

def validate():
    groups=defaultdict(list)
    targets={}
    worst_tv=worst_budget=0.
    with gzip.open(here/'traces.csv.gz','rt') as f:
        for record in csv.DictReader(f):
            key=int(record.pop('K')), float(record.pop('rho')), record.pop('id')
            step=int(record['step'])
            digit=record.pop('digit')
            assert digit in ('True','False')
            ref=float(record['nll']),digit
            assert targets.setdefault((key[-1],step),ref)==ref
            record['is_digit']=float(digit=='True')
            groups[key].append(record)
    for (k,rho,id),records in groups.items():
        assert len(records)==1024
        glob=dig=0.
        for j,r in enumerate(records):
            assert int(r['step'])==j+1
            r={name:float(val) for name,val in r.items()}
            assert all(math.isfinite(x) for x in r.values())
            assert -1e-12<=r['share']<=1+1e-12
            assert -1e-12<=r['kl'] and 2*r['tv']**2<=r['kl']+1e-12
            assert r['share']+1e-12>=-math.expm1(-.5*min(.5-glob+rho,.1-dig))
            worst_tv=max(worst_tv,abs(r['tv']-r['raw_tv']*r['share']))
            glob=max(0.,glob+r['guard']-rho)
            dig=max(0.,dig+r['guard']*r['is_digit'])
            worst_budget=max(worst_budget,abs(glob-r['D']),abs(dig-r['D_digit']))
            assert glob<=.5+1e-10 and dig<=.1+1e-10
    assert worst_tv<1e-10 and worst_budget<1e-10
    assert len(set(t for t,s in targets))==8
    for k,rho in {(k,rho) for k,rho,id in groups}:
        assert sum((a,b)==(k,rho) for a,b,i in groups)==8
    print('Checked', len(groups)*1024, 'predictions and',len(targets),'distinct article positions.')
    print('Maximum absolute errors in variation and debt',worst_tv,worst_budget)
if __name__=='__main__':validate()
