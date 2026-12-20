"""Frozen WikiText baselines. From project root: python compare/baselines.py pythia smol qwen"""
import argparse
import os
import sys
import json
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
from guard import stable, select, update, floors, redistribute, bayes_excess
from recirc import load_model, cases, base, recirculate

CONFIG={'pythia':((2,4),.15), 'smol':((9,17),.05), 'qwen':((7,14),.15)}
W=tuple(i/10 for i in range(11))
S=(0.,.001,.01,.05,.1,.25,.5,1.)
GRID={'linear':[(w,0.) for w in W], 'geometric':[(w,0.) for w in W],
      'share':[(w,s) for w in W for s in S]}
BUDGET=(.5,.1)
METHODS=['reference','volume','linear','geometric','share','bayes','kl','joint']

def waterfill(r, lower):
    """Solve sum_i max(lower_i,c*r_i)=1 by descending piecewise-linear Newton steps."""
    target=1.-lower.sum(-1,keepdim=True)
    if torch.any(target < -1e-12):
        raise ValueError('infeasible floor')
    c=torch.ones_like(target)
    for it in range(r.shape[-1]+1):
        cand=c*r
        q=torch.maximum(cand,lower)
        gap=q.sum(-1,keepdim=True)-1.
        if gap.abs().max().item() < 5e-14:
            return q,it+1
        free=cand>lower
        # Directly sum the free proposal mass to avoid catastrophic cancellation.
        den=torch.where(free,r,0.).sum(-1,keepdim=True)
        num=1.-torch.where(free,0.,lower).sum(-1,keepdim=True)
        c=torch.where(gap.abs()<5e-14,c,
                      torch.where(den>0,num/den,0.).clamp(0,1))
    raise ArithmeticError('water filling failed')

def mix_losses(raw, grid, switch):
    """Input shape (passage,step), output (passage,step,configuration).
    The fixed-share state is reset at every passage. s is switch-to-other probability.
    """
    w,s=np.array(grid,dtype=np.float64).T
    with np.errstate(divide='ignore'):
        la,lb=np.log1p(-w),np.log(w)  # mass on reference and proposal
        stay,flip=np.log1p(-s),np.log(s)
    vals=[]
    for z in raw.T:
        a,b=la,lb-z[:,None]
        norm=np.logaddexp(a,b)
        vals.append(-norm)
        if switch:
            la,lb=np.logaddexp(stay+a,flip+b)-norm,np.logaddexp(stay+b,flip+a)-norm
    return np.stack(vals,axis=1)

@torch.inference_mode()
def measure(P,R,y,digit,grid,test=True):
    """Evaluate every method from the same unedited and replayed batch."""
    m,T=y.shape
    B=torch.tensor(BUDGET,dtype=torch.float64)[None,:]
    D={k:torch.zeros(m,2,dtype=torch.float64) for k in ('kl','joint')}
    data={k:[] for k in ('base','volume','kl','joint','kl_iter','kl_norm_error',
                         'joint_norm_error','kl_dist','joint_dist')}
    for k in D:
        for name in ('_flipped','_flip_mass','_worst_flip'):
            data[k+name]=[]
    geom=[]
    for t in range(T):
        p,r=stable(P[:,t]),stable(R[:,t])
        lp,lr=p.log(),r.log()
        yt=y[:,t]
        a=select(lp,yt)
        z=a-select(lr,yt)
        data['base'].append(-a)
        data['volume'].append(z)
        cand=[]
        for w,_ in grid['geometric']:
            if w==0: cand.append(torch.zeros_like(z))
            elif w==1: cand.append(z)
            else:
                log_z=torch.logsumexp((1-w)*lp+w*lr,dim=-1)
                cand.append(w*z+log_z)
        geom.append(torch.stack(cand,1))
        if not test: continue  # only pool weights require tuning
        for k in D:
            cap=floors(p,digit,B-D[k],.5)
            lower=p*torch.exp(-cap)
            if k=='kl':
                q,its=waterfill(r,lower)
                data['kl_iter'].append(torch.full_like(z,its))
            else:
                q,_=redistribute(p,r,cap)
            err=(q.sum(-1)-1.).abs()
            if err.max()>1e-11 or not (q>=lower*(1.-2e-12)).all() or not (q>0.).all():
                raise ArithmeticError('invalid conditional law')
            data[k+'_norm_error'].append(err)
            data[k+'_dist'].append((q*(q.log()-lr)).sum(-1))
            d1,d2=r-p,q-p
            flip=((d1>1e-12)&(d2 < -1e-12)) | ((d1 < -1e-12)&(d2>1e-12))
            departure=torch.where(flip,d2.abs(),0.)
            data[k+'_flipped'].append(flip.sum(1))
            data[k+'_flip_mass'].append(departure.sum(1))
            data[k+'_worst_flip'].append(departure.amax(1))
            x=a-select(q,yt).log()
            D[k]=update(D[k],x,digit[yt])
            if not (D[k]<=B+1e-9).all(): raise ArithmeticError('debt above cap')
            data[k].append(x)
    data={k:torch.stack(v,1).numpy() for k,v in data.items() if v}
    raw=data['volume']
    data['digit']=digit[y].int().numpy()
    data['reference']=np.zeros_like(raw)
    data['bayes']=bayes_excess(torch.from_numpy(raw)).numpy()
    pool={'geometric':torch.stack(geom,1).numpy(),
          'share':mix_losses(raw,grid['share'],True),
          'linear':mix_losses(raw,grid['linear'],False)}
    return data,pool

@torch.inference_mode()
def evaluate(model,tok,digit,key,split,grid,batch=8):
    n={'valid':48,'test':120}[split]
    xx,ids=cases(tok,'wiki',split,n)
    pair,gain=CONFIG[key]
    scores={k:np.zeros(len(grid[k])) for k in grid}
    frames=[]
    for j in range(0,n,batch):
        x=xx[j:j+batch]
        y=x[:,17:]
        P=base(model,x[:,:-1])
        R,st=recirculate(model,x[:,:-1],pair,gain,'volume')
        data,pool=measure(P,R,y,digit,grid,test=split=='test')
        del P,R
        data['gain']=st[:,:,0].repeat_interleave(16,1).numpy()
        for k,v in pool.items():
            scores[k]+=v.sum(axis=(0,1))/(n*y.shape[1])
            if split=='test':
                assert v.shape[-1]==1
                data[k]=v[:,:,0]
            else:
                zero=grid[k].index((0.,0.))
                one=grid[k].index((1.,0.))
                np.testing.assert_allclose(v[:,:,zero],0.,atol=2e-13)
                np.testing.assert_allclose(v[:,:,one],data['volume'],atol=2e-13)
        df=pd.DataFrame({k:v.ravel() for k,v in data.items()})
        df.insert(0,'id',np.repeat(ids[j:j+len(y)],32))
        df.insert(1,'pos',np.tile(np.arange(17,49),len(y)))
        frames.append(df)
        print(key,split,j+len(y),'/',n,flush=True)
    return pd.concat(frames,ignore_index=True),scores

def worst(x):
    a=x.reshape(-1,32).cumsum(axis=1)
    a=np.column_stack([np.zeros(len(a)),a])
    return np.max(a-np.minimum.accumulate(a,axis=1),axis=1)

def summarize(df):
    cl=df.groupby(df.id.str.split(':').str[0],sort=True)
    sums=cl[METHODS].sum().to_numpy()
    counts=cl.size().to_numpy()
    n=len(counts)
    weights=np.random.default_rng(17981).multinomial(n,np.ones(n)/n,size=20000)
    boot=weights@sums/(weights@counts)[:,None]
    mean=sums.sum(axis=0)/counts.sum()
    info=[]
    for j,k in enumerate(METHODS):
        a=df[k].to_numpy()
        d=df.digit.to_numpy()
        f=worst(a)
        g=worst(a*d)
        bad=f>.5+1e-9
        dbad=g>.1+1e-9
        lo,hi=np.quantile(boot[:,j],[.025,.975])
        contrast=boot[:,METHODS.index('joint')]-boot[:,j]
        jl,jh=np.quantile(contrast,[.025,.975])
        info.append(dict(method=k,delta=mean[j],lo=lo,hi=hi,
             joint_minus_method=mean[METHODS.index('joint')]-mean[j],joint_lo=jl,joint_hi=jh,
             bad=int(bad.sum()),mx=f.max(),dbad=int(dbad.sum()),dmx=g.max(),
             either=int((bad|dbad).sum()),ppl=np.exp(df.base.mean()+mean[j]),
             digit_delta=(a*d).sum()/max(1,d.sum()),passages=len(f),articles=n,
             digit_passages=int((d.reshape(-1,32).sum(1)>0).sum()),digit_tokens=int(d.sum())))
    return pd.DataFrame(info)

def run(key,dest,original,batch):
    model,tok,digit=load_model(key,'cpu')
    df,loss=evaluate(model,tok,digit,key,'valid',GRID,batch)
    chosen={}
    tuning=[]
    for k in GRID:
        j=int(np.argmin(loss[k]))
        chosen[k]=[GRID[k][j]]
        for i,(w,s) in enumerate(GRID[k]):
            tuning.append(dict(method=k,w=w,switch=s if k=='share' else None,
                                 delta=loss[k][i],chosen=i==j))
    valid=pd.DataFrame(tuning)
    valid.to_csv(dest/(key+'_validation.csv'),index=False)
    print(valid[valid.chosen].to_string(index=False),flush=True)
    print('validation gain counts',df.gain.value_counts().to_dict(),flush=True)
    valid_full=int((df.gain.to_numpy()==float(np.float32(CONFIG[key][1]))).sum())
    test,_=evaluate(model,tok,digit,key,'test',chosen,batch)
    test.to_csv(dest/(key+'_tokens.csv'),index=False)
    summ=summarize(test)
    summ.to_csv(dest/(key+'_summary.csv'),index=False)
    print(summ.iloc[:,:12].to_string(index=False),flush=True)
    audit={'chosen':chosen,'route':CONFIG[key],'validation_full_gain_tokens':valid_full,
        'test_full_gain_tokens':int((test.gain.to_numpy()==float(np.float32(CONFIG[key][1]))).sum()),
        'batch_size':batch,'threads':torch.get_num_threads(),
        'direction_reversals':{k:{
            'positions':int((test[k+'_flipped']>0).sum()),
            'fraction':float((test[k+'_flipped']>0).mean()),
            'mean_coordinates':float(test[k+'_flipped'].mean()),
            'mean_mass':float(test[k+'_flip_mass'].mean()),
            'max_coordinate_departure':float(test[k+'_worst_flip'].max())}
            for k in ('joint','kl')},
        'max_newton_checks_per_batch_step':int(test.kl_iter.max()),
        'max_normalization_error':{k:float(test[k+'_norm_error'].max()) for k in ('joint','kl')},
        'mean_conditional_KL_to_proposal':{k:float(test[k+'_dist'].mean()) for k in ('joint','kl')}}
    for k in ('joint','kl'):
        assert summ.loc[summ.method==k,'either'].item()==0
    f=original/(key+'_wiki.csv')
    if f.exists():
        orig=pd.read_csv(f)
        assert orig[['id','pos','digit']].equals(test[['id','pos','digit']].astype({'digit':'int64'}))
        diffs={k:float((orig[k]-test[k]).abs().max()) for k in ['base','gain','volume','joint','bayes']}
        audit['max_abs_difference_to_original']=diffs
        print('max absolute token differences',diffs,flush=True)
    else:
        audit['max_abs_difference_to_original']='original ledger unavailable'
    (dest/(key+'_audit.json')).write_text(json.dumps(audit,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='+',choices=list(CONFIG))
    parser.add_argument('--dest',type=Path,default=ROOT/'compare'/'results')
    parser.add_argument('--original',type=Path,default=ROOT/'out')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--batch',type=int,default=8)
    args=parser.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    os.chdir(ROOT)
    for key in args.keys:
        run(key,args.dest,args.original,args.batch)
