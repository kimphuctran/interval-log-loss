"""Reconcile ledger IDs, summarize the diagnostic and check all contiguous intervals.
Run from replication root with python thermal/audit.py. No model or network required.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import pandas as pd

D=Path('thermal')
R=Path('recorded') if Path('recorded/qwen_gsm8k.csv').exists() else Path('out')
def extrema(v):
    seq=v.to_numpy().reshape(-1,32).cumsum(axis=1)
    seq=np.column_stack([np.zeros(len(seq)),seq])
    i,j=np.triu_indices(33,1)
    return np.maximum(0,(seq[:,j]-seq[:,i]).max(1))

def bootstrap(df,names):
    values=df.groupby('id',sort=True)[names].mean()
    n=len(values)
    w=np.random.default_rng(17981).multinomial(n,np.ones(n)/n,size=20000)/n
    draws=w @ values.values
    out=[]
    for i,k in enumerate(names):
        z=values[k].to_numpy()
        lo,hi=np.quantile(draws[:,i],[.025,.975])
        d=np.sort(z)
        out.append(dict(metric=k,mean=z.mean(),lo=lo,hi=hi,below0=int((z<0).sum()),median=np.median(z),
                   minimum=d[0],maximum=d[-1],mean_excluding_low5=d[5:].mean(),mean_excluding_high5=d[:-5].mean(),
                   loo_min=d[:-1].mean(),loo_max=d[1:].mean()))
    return out

def main():
    report=[]; checks=[]; intervals=[]
    for split,n in [('valid',48),('test',120)]:
        df=pd.read_csv(D/(split+'.csv'))
        assert df.id.nunique()==n and df.groupby('id').size().eq(32).all()
        assert np.array_equal(df.id,np.repeat(df.id.unique(),32))
        assert np.array_equal(df.pos,np.tile(np.arange(17,49),n))
        assert np.isfinite(df.select_dtypes('number')).all().all()
        assert df['T1.00'].abs().max()<1e-10
        old=pd.read_csv(R/('qwen_domain_'+split+'.csv'))
        assert set(df.id)==set(old.id)
        for t,part in old.groupby('temperature'):
            errors=df.groupby('id')['T%.2f'%t].mean()-part.set_index('id').delta
            assert len(part)==len(errors)==n and errors.notna().all()
            checks.append(dict(split=split,field='temperature %.2f'%t,n=n,
                               maxabs=errors.abs().max(),meanabs=errors.abs().mean()))
        df['T1.00']=0.
        df['slope']=df.entropy-df.base
        df['conf_minus_acc']=df.confidence-df.base_acc
        df['surprisal_gt5']=(df.base>5).astype(float)
        names=['base','entropy','confidence','base_acc','slope','conf_minus_acc','surprisal_gt5']
        ts=[k for k in df.columns if k.startswith('T')]
        methods=ts.copy()
        if split=='test':
            main_df=pd.read_csv(R/'qwen_gsm8k.csv')
            aligned=df[['id','pos']].merge(main_df,on=['id','pos'],how='left',validate='one_to_one')
            assert len(aligned)==len(df)==len(main_df) and aligned.notna().all().all()
            for a,b in [('base','base'),('T1.05','temp'),('base_acc','base_acc'),('digit','digit')]:
                errors=df[a]-aligned[b]
                checks.append(dict(split=split,field=b,n=len(df),maxabs=errors.abs().max(),meanabs=errors.abs().mean()))
            df['joint']=aligned.joint
            filtered=[k for k in df if k.endswith('_delta')]
            assert set(filtered)=={'filter1.05_delta','filter0.90_delta','filter0.65_delta'}
            methods+=filtered+['joint']
            for k in methods:
                w=extrema(df[k]); d=extrema(df[k]*df.digit)
                if k in filtered+['joint']:
                    assert w.max()<=.5+1e-9 and d.max()<=.1+1e-9
                if k in filtered:
                    for debt,exact in [('debt',w),('digits',d)]:
                        recorded=df[k[:-5]+debt].to_numpy().reshape(-1,32).max(axis=1)
                        assert np.allclose(exact,recorded,atol=1e-10,rtol=0.)
                intervals.append(dict(method=k,max_all=w.max(),max_digit=d.max(),
                                      bad_all=int((w>.5+1e-9).sum()),bad_digit=int((d>.1+1e-9).sum())))
            for k in methods[:-1]:
                col='joint_minus_'+k
                df[col]=df.joint-df[k]
                names.append(col)
            for k in filtered:
                raw='T'+k[6:10]
                col=k+'_minus_raw'
                df[col]=df[k]-df[raw]
                names.append(col)
                names.extend([k[:-5]+'fraction',k[:-5]+'hit'])
            names+=['joint']
        cols=list(dict.fromkeys(names+methods))
        df.groupby('id')[cols].mean().to_csv(D/(split+'_by_id.csv'))
        report.extend(dict(split=split,**r) for r in bootstrap(df,cols))
    for file,rows in [('summary',report),('comparison',checks),('intervals',intervals)]:
        table=pd.DataFrame(rows)
        if file=='comparison':
            assert table.loc[table.field.isin(['digit','base_acc']),'maxabs'].max()==0.
            assert table.loc[table.field.str.startswith('temperature '),'maxabs'].max()<1.e-4
        table.to_csv(D/(file+'.csv'),index=False)
        print(table.to_string(index=False))
if __name__=='__main__': main()
