"""Rebuild paired contrasts, interval maxima and digit summaries from token records."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('recorded')
dest=Path(sys.argv[2]) if len(sys.argv)>2 else Path('audit_output')
dest.mkdir(parents=True,exist_ok=True)
metrics=pd.read_csv(src/'summary/metrics.csv')
original=pd.read_csv(src/'summary/bootstrap.csv')
mn={'pythia':'Pythia','smol':'SmolLM2','qwen':'Qwen2.5'}
dn={'wiki':'WikiText','gsm8k':'GSM8K','lambada':'LAMBADA'}
rows=[]; caps=[]; digits=[]; csv=[]
def box(lo,hi):return '$[%.2f,%.2f]$'%(lo*1000,hi*1000)
for i,t in original.iterrows():
    m,d=t.model,t.data
    df=pd.read_csv(src/f'{m}_{d}.csv')
    refs=['volume','bayes','ray']
    g=df.groupby(df.id.str.split(':').str[0],sort=True)
    s=g[['joint']+refs].sum().values
    counts=g.size().values;n=len(s)
    w=np.random.default_rng(17981).multinomial(n,np.ones(n)/n,size=20000)
    bs=(w@s)/(w@counts)[:,None]
    pref=(mn[m] if d=='wiki' else '')+'&'+dn[d]
    if i and d=='wiki':
        for lst in [rows,caps,digits]:lst.append(r'\midrule')
    low,high=np.quantile(bs[:,0],[.025/9,1-.025/9])
    assert np.allclose([low,high],[t.base_low9,t.base_high9])
    rr=[pref,box(low,high)]
    rec={'model':m,'data':d,'clusters':n,'base_low9':low,'base_high9':high}
    for j,k in enumerate(refs):
        v=bs[:,0]-bs[:,j+1]
        l,h=np.quantile(v,[.025,.975])
        rec.update({k+'_lo':l,k+'_hi':h,k+'_mean':(df.joint-df[k]).mean()})
        rr.append(box(l,h))
    rows.append('&'.join(rr)+r'\\');csv.append(rec)
    o=metrics.query('model==@m and data==@d').set_index('method')
    assert np.allclose(df.fixed,df.volume) and np.allclose(df.fixedguard,df.joint)
    caps.append('&'.join([pref]+[f'{o.loc[k,"mx"]:.3f}' for k in refs+['joint']]+[str(o.loc[k,'dbad']) for k in refs+['joint']])+r'\\')
    if d!='lambada':
        digits.append('&'.join([pref,str(o.loc['joint','digitpassages'])]+['$%.2f$'%(1000*o.loc[k,'digitdelta']) for k in refs+['joint']]+[f'{o.loc[k,"dmx"]:.3f}' for k in ['bayes','ray']])+r'\\')
for name,data in [('contrasts',rows),('extremes',caps),('digits',digits)]:
    (dest/(name+'.tex')).write_text('\n'.join(data)+'\n')
c=pd.DataFrame(csv);c.to_csv(dest/'paired_all.csv',index=False)
print(c.to_string(index=False))

