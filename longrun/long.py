"""Matched long WikiText-2 replay experiment. Run from repository root.

python longrun/long.py
First run data/prepare_data.py to fetch public inputs. No test tuning.
"""
import os,sys,re,time,resource
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch,numpy as np,pandas as pd,pyarrow.parquet as pq
sys.path.insert(0,str(Path('src').resolve()))
sys.path.insert(0,str(Path('data').resolve()))
from prepare_data import order
from recirc import load_model,recirculate,base
from guard import floors,stable,update,redistribute

torch.set_num_threads(1)
N=8
T=1024
W=64
DEST=Path('longrun')

def docs(tok):
    rows=[s.strip() for s in pq.read_table('data/wiki_test.raw')['text'].to_pylist()]
    articles={}
    for i,s in enumerate(rows):
        if (re.fullmatch(r'= (?![=]).+?(?<![=]) =', s) and not s.endswith(' = =')
            and not rows[i-1] and not rows[i+1]):
            name='wiki_test_%04d'%(len(articles)+1)
            articles[name]=[]
        if s: articles[name].append(s)
    assert len(articles)==60
    result=[]
    for name in sorted(articles,key=order):
        ids=tok.encode('\n'.join(articles[name]),add_special_tokens=False,verbose=False)
        if len(ids)<W+T+1:continue
        result.append((name,torch.tensor(ids[:W+T+1]).view(1,-1)))
        if len(result)==N:break
    assert len(result)==N
    return result

def metrics(head,p_state,r_state,targets,digit,rate=0.):
    # Replenish the global budget by rate per position. Digit budget stays fixed.
    B=torch.tensor([[.5,.1]],dtype=torch.float64)
    rho=B.new_tensor([[rate,0.]])
    D=torch.zeros_like(B)
    logs=[]
    for t in range(T):
        # Apply the vocabulary projection in small chunks to bound peak RAM.
        if t%16==0:
            p_block=stable(head(p_state[:,t:t+16]))
            r_block=stable(head(r_state[:,t:t+16]))
        p=p_block[:,t%16]
        r=r_block[:,t%16]
        q,frac=redistribute(p,r,floors(p,digit,B-D+rho,.5))
        assert torch.isfinite(q.sum()) and abs(q.sum()-1)<1.e-10
        kl_terms=p.log()-q.log()
        y=targets[0,t]
        excess=kl_terms[0,y]
        D=(update(D,excess,digit[y])-rho).clamp_min(0)
        assert (D<=B+1.e-9).all()
        logs.append([digit[y].item(),-p[0,y].log().item(),(p[0,y].log()-r[0,y].log()).item(),
                     excess.item(),frac.item(),.5*(p-r).abs().sum().item(),.5*(p-q).abs().sum().item(),
                     (p*kl_terms).sum().item(),D[0,0].item(),D[0,1].item()])
    return pd.DataFrame(logs,columns=['digit','nll','raw','guard','share','raw_tv','tv','kl','D','D_digit'])

def worst(x):
    s=np.r_[0.,np.cumsum(x)]
    return (s-np.minimum.accumulate(s)).max()

def summary():
    z=pd.read_csv(DEST/'traces.csv.gz')
    z['bin']=(z.step-1)//128
    z['cum_kl']=z.groupby(['K','rho','id']).kl.cumsum()
    z['cum_guard']=z.groupby(['K','rho','id']).guard.cumsum()
    rows=[]
    for (K,rho,key),g in z.groupby(['K','rho','id']):
        glob=worst(g.guard-rho)
        dig=worst(g.guard*g.digit)
        assert np.isclose(glob,g.D.max(),atol=1.e-9) and np.isclose(dig,g.D_digit.max(),atol=1.e-9)
        rows.append(dict(K=K,rho=rho,id=key,nll=g.nll.mean(),raw=g.raw.mean(),guard=g.guard.mean(),
                         max_raw=worst(g.raw),max_guard=worst(g.guard),max_adj=glob,max_digit=dig,
                         share=g.share.mean(),sum_kl=g.kl.sum(),raw_tv=g.raw_tv.mean(),tv=g.tv.mean()))
    docs=pd.DataFrame(rows)
    docs.to_csv(DEST/'by_doc.csv',index=False)
    stats=docs.groupby(['K','rho']).agg(n=('id','count'),nll=('nll','mean'),raw=('raw','mean'),
                guard=('guard','mean'),max_raw=('max_raw','max'),max_guard=('max_guard','max'),
                raw_breach=('max_raw',lambda x:(x>.5+1.e-9).sum()),max_adj=('max_adj','max'),max_digit=('max_digit','max'),
                sum_kl=('sum_kl','mean'),share=('share','mean'),raw_tv=('raw_tv','mean'),tv=('tv','mean'))
    stats.to_csv(DEST/'summary.csv')
    b=z.groupby(['K','rho','bin']).agg(raw_tv=('raw_tv','mean'),tv=('tv','mean'),share=('share','mean'),
                nll=('nll','mean'),raw=('raw','mean'),guard=('guard','mean'),D=('D','mean'),D_digit=('D_digit','mean'))
    ends=z[z.step%128==0].groupby(['K','rho','bin'])[['cum_kl','cum_guard']].mean()
    b=b.join(ends)
    b.to_csv(DEST/'bins.csv')
    print(stats.to_string(),flush=True)
    print(b.loc[16].to_string(),flush=True)

@torch.inference_mode()
def run():
    t0=time.monotonic()
    model,tok,digit=load_model('pythia')
    # recirculate() returns current-block states when its output head is identity.
    head=model.get_output_embeddings()
    model.set_output_embeddings(torch.nn.Identity())
    articles=docs(tok)
    cache=DEST/'cache'
    cache.mkdir(exist_ok=True)
    results=[]
    for K in (16,8,32,64):
        for name,x in articles:
            checkpoint=cache/f'{K}_{name}.csv.gz'
            if '--resume' in sys.argv and checkpoint.exists():
                results.append(pd.read_csv(checkpoint))
                continue
            frames=[]
            p=base(model,x[:,:-1],warmup=W)
            r,_=recirculate(model,x[:,:-1],(2,4),.15,'fixed',K=K)
            r=r[:,W-K:]
            assert p.shape==r.shape and p.shape[1]==T
            for rate in ([0.,.001] if K==16 else [0.]):
                df=metrics(head,p,r,x[:,W+1:],digit,rate)
                df.insert(0,'step',np.arange(1,T+1))
                df.insert(0,'id',name)
                df.insert(0,'rho',rate)
                df.insert(0,'K',K)
                frames.append(df)
                print(K,name,rate,df.guard.mean(),df.share.mean(),round(time.monotonic()-t0,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
            result=pd.concat(frames)
            result.to_csv(checkpoint,index=False)
            results.append(result)
            del p,r
        pd.concat(results).to_csv(DEST/'traces.csv.gz',index=False)
        summary()
if __name__=='__main__':
    if '--summary' in sys.argv: summary()
    else: run()
