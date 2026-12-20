"""Rebuild all primary statistics from recorded probabilities and losses."""
import os,sys,shutil
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from analysis_tables import analyze,empirical_figure,theory_figure,route_figure,path_figure,worst
source=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/'recorded'
dest=root/'audit_output'
dest.mkdir(exist_ok=True)
for p in source.glob('*.csv'):shutil.copy2(p,dest/p.name)
stats,ci=analyze(dest)
assert len(stats)==63 and len(ci)==9
if source==root/'recorded':
    saved=pd.read_csv(source/'summary'/'metrics.csv')
    pd.testing.assert_frame_equal(stats,saved,check_exact=False,atol=1e-10,rtol=1e-10)
    stored=pd.read_csv(source/'summary'/'bootstrap.csv')
    pd.testing.assert_frame_equal(ci,stored,check_exact=False,atol=1e-9,rtol=1e-8)
    assert stats[stats.method=='volume'].bad.sum()==485
    assert stats[stats.method=='bayes'].bad.sum()==81
    assert stats[stats.method=='volume'].dbad.sum()==156
    assert stats[stats.method=='volume'].digitpassages.sum()==502
    assert (stats[stats.method=='joint'].delta<0).sum()==7
    assert (ci.base_high9<0).sum()==5
print(stats[stats.method=='joint'][['model','data','ppl_pct','mx','dmx','share']].to_string(index=False))
for k in ['ce','penalty']:
    frame=pd.read_csv(dest/f'learn_{k}_eval.csv')
    assert frame.debt.max()<=.5+1e-9 and frame.digit_debt.max()<=.1+1e-9
    print(k,frame[['raw','guarded','retention','gain_shallow','gain_deep']].mean().to_dict())
print(pd.read_csv(dest/'sensors.csv').groupby('setting').mean(numeric_only=True))
print(pd.read_csv(dest/'timing.csv').groupby('setting').time_ms.quantile([.25,.5,.75]).unstack())
g=pd.read_csv(dest/'generation.csv')
print(g.groupby('id')[['conditional_kl','h2']].sum().mean())
assert g.D.max()<=.5+1e-9 and g.D_digit.max()<=.1+1e-9
v=pd.read_csv(dest/'qwen_domain_test.csv').set_index('id')
y=pd.read_csv(dest/'qwen_gsm8k.csv').groupby('id').joint.mean()
assert y.index.symmetric_difference(v.index).empty
z=(y-v.delta).to_numpy()
w=np.random.default_rng(17981).multinomial(120,np.ones(120)/120,size=20000)/120
print('Qwen post-hoc delta and paired interval',z.mean(),np.quantile(w@z,[.025,.975]))
print('Improved Qwen questions, median, five best removed',(y<0).sum(),y.median(),y.nlargest(115).mean())
theory_figure(dest);route_figure(dest,dest);empirical_figure(stats,ci,dest);path_figure(dest,dest)
print('Numeric audit complete, including 570,240 intervals per method.')

