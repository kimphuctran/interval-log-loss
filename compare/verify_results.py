"""Audit saved comparisons without model downloads. Uses Python's standard library."""
from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path
from statistics import fmean

def rows(path):
    with open(path,encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))

def close(a,b,tol=2e-12):
    if not math.isclose(float(a),float(b),rel_tol=0,abs_tol=tol):
        raise AssertionError((a,b))

def run(root,key):
    audit=json.loads((root/(key+'_audit.json')).read_text())
    tokens=rows(root/(key+'_tokens.csv'))
    summary=rows(root/(key+'_summary.csv'))
    tuning=rows(root/(key+'_validation.csv'))
    assert len(tokens)==3840 and len(summary)==8 and len(tuning)==110
    assert len({r['id'] for r in tokens})==120
    assert len({r['id'].split(':')[0] for r in tokens})==int(summary[0]['articles'])
    for k in ('linear','geometric','share'):
        block=[r for r in tuning if r['method']==k]
        best=min(block,key=lambda r:float(r['delta']))
        assert [r for r in block if r['chosen']=='True']==[best]
        w,s=audit['chosen'][k][0]
        close(best['w'],w)
        close(best['switch'] or 0,s)
    for k in ('kl','joint'):
        flip=sum(int(r[k+'_flipped'])>0 for r in tokens)
        rev=audit['direction_reversals'][k]
        assert flip==rev['positions']
        close(flip/len(tokens),rev['fraction'])
        close(max(float(r[k+'_worst_flip']) for r in tokens),rev['max_coordinate_departure'])
        close(fmean(float(r[k+'_flip_mass']) for r in tokens),rev['mean_mass'])
        assert max(float(r[k+'_norm_error']) for r in tokens)<1e-11
        if k=='joint': assert flip==0
        counts=[sum(float(t[k+'_worst_flip'])>cut for t in tokens)
                for cut in (1e-12,1e-6,1e-5,1e-4,1e-3)]
        print(key,k,'strict reversal positions above departure thresholds',
              '[1e-12, 1e-6, 1e-5, 1e-4, 1e-3]',counts)
    for j in range(0,len(tokens),32):
        block=tokens[j:j+32]
        assert [int(r['pos']) for r in block]==list(range(17,49))
        assert len({r['id'] for r in block})==1
        w,s=audit['chosen']['share'][0]
        a=audit['chosen']['linear'][0][0]
        for r in block:
            ratio=math.exp(-float(r['volume']))
            close(-math.log((1-a)+a*ratio),r['linear'])
            norm=(1-w)+w*ratio
            close(-math.log(norm),r['share'])
            w=s+(1-2*s)*w*ratio/norm
    for r in summary:
        k=r['method']
        x=[float(t[k]) for t in tokens]
        close(fmean(x),r['delta'])
        close(fmean(float(t['joint']) for t in tokens)-fmean(x),r['joint_minus_method'])
        breaches=set()
        for digit,cap in (('',.5),('d',.1)):
            vals=[v*(int(t['digit']) if digit else 1) for t,v in zip(tokens,x)]
            peaks=[]
            for j in range(0,len(tokens),32):
                peak=0.
                for left in range(j,j+32):
                    total=0.
                    for right in range(left,j+32):
                        total+=vals[right]
                        peak=max(peak,total)
                peaks.append(peak)
            bad={i for i,p in enumerate(peaks) if p>cap+1e-9}
            close(max(peaks),r[digit+'mx'])
            assert len(bad)==int(r[digit+'bad'])
            breaches|=bad
        assert len(breaches)==int(r['either'])
        if k in ('kl','joint','reference'): assert not breaches
    print(key,'passed. Checked selection among 110 validation settings, 3840 targets,',
          '8 method summaries, and all 528 contiguous intervals per passage and budget.')

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).parent/'results')
    ap.add_argument('--keys',nargs='+',default=['pythia','smol','qwen'])
    args=ap.parse_args()
    for key in args.keys:
        run(args.root,key)
