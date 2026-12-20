"""Enumerate the complete paired empirical article bootstrap for the long run."""
import csv,math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent

def counts(total,slots):
    if slots==1:
        yield (total,)
        return
    for x in range(total+1):
        for v in counts(total-x,slots-1):
            yield (x,*v)

def resamples(n):
    return [(v,math.factorial(n)//math.prod(map(math.factorial,v))) for v in counts(n,n)]

def bootstrap(z,draws):
    n=len(z)
    scaled=sorted((math.fsum(x*y for x,y in zip(z,w))/n,m) for w,m in draws)
    assert sum(m for _,m in scaled)==n**n
    def quantile(pct):
        cumulative=0
        for y,m in scaled:
            cumulative+=m
            if cumulative*1000>=pct*n**n:return y
    return mean(z),quantile(25),quantile(975)

def run():
    data=defaultdict(dict)
    with (ROOT/'by_doc.csv').open() as f:
        for r in csv.DictReader(f):
            data[int(r['K']),float(r['rho'])][r['id']]=r
    ref=data[16,0.]
    assert len(ref)==8
    draws=resamples(8)
    with (ROOT/'paired.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['K','rho','metric','baseline','mean','q025','q975','n_negative'])
        for (K,rho),docs in sorted(data.items()):
            assert set(docs)==set(ref)
            for col in ['raw','guard']:
                zs=[1000*float(x[col]) for x in docs.values()]
                out.writerow([K,rho,col,'reference',*bootstrap(zs,draws),sum(x<0 for x in zs)])
            for label,metric,base in [('proposal','raw',docs),('fixed_16','guard',ref)]:
                if label=='fixed_16' and K==16 and rho==0:continue
                zs=[1000*(float(x['guard'])-float(base[i][metric])) for i,x in docs.items()]
                out.writerow([K,rho,'guard',label,*bootstrap(zs,draws),sum(x<0 for x in zs)])

if __name__=='__main__':run()
