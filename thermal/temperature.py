"""Diagnostic temperature sweep. Run from replication root with python thermal/temperature.py."""
from pathlib import Path
import os,sys,time,resource
for name in 'OPENBLAS_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS'.split():
    os.environ[name]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path('src').resolve()))

from guard import protected
torch.set_num_threads(1)
GRID=(.65,.7,.75,.8,.85,.9,.95,1.,1.05,1.10,1.15,1.20,1.25,1.30,1.40,1.50,1.70,2.)
DEST=Path('thermal')
BATCH={"valid":4,"test":6}

@torch.inference_mode()
def measure(p,y,digit,chosen):
    """Use centered FP64 logits to compute log partition at each temperature."""
    chunks=[]
    for z,a in zip(p.flatten(0,1).split(8),y.flatten().split(8)):
        z=z.double()
        z-=z.amax(-1,keepdim=True)
        s=torch.log_softmax(z,-1)
        prob=s.exp()
        lp=s.gather(1,a[:,None]).flatten()
        lgt=z.gather(1,a[:,None]).flatten()
        info={'base':-lp,'entropy':-(s*prob).sum(1),'confidence':prob.amax(1),
              'base_acc':(z.argmax(1)==a).long(),'digit':digit[a].long()}
        for t in GRID:
            info['T%.2f'%t]=lp-lgt/t+(z/t).exp_().sum(1).log()
        chunks.append(pd.DataFrame({k:v.numpy() for k,v in info.items()}))
    results=pd.concat(chunks,ignore_index=True)
    for t in chosen:
        x=protected(p,p.double().div_(t),y,digit,budgets=(.5,.1),eta=.5,check=False)
        for k,what in enumerate(['delta','fraction','debt','digits','hit']):
            results['filter%.2f_'%t+what]=x[:,:,k].flatten().numpy()
    return results

@torch.inference_mode()
def main():
    from recirc import load_model, cases, base
    start=time.monotonic()
    m,tok,digit=load_model('qwen','cpu')
    chosen=()
    for split,n in [('valid',48),('test',120)]:
        xx,ids=cases(tok,'gsm8k',split,n)
        assert len(set(ids))==n
        rows=[]
        for j in range(0,n,BATCH[split]):
            x=xx[j:j+BATCH[split]]
            p=base(m,x[:,:-1])
            tab=measure(p,x[:,17:],digit,chosen)
            tab.insert(0,'pos',np.tile(np.arange(17,49),len(x)))
            tab.insert(0,'id',np.repeat(ids[j:j+len(x)],32))
            tab.to_csv(DEST/(split+'.partial'),mode='w' if j==0 else 'a',header=j==0,index=False)
            rows.append(tab)
            del p
            print(split,j+len(x),round(time.monotonic()-start,1),'sec, peak MiB',
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
        df=pd.concat(rows,ignore_index=True)
        df.to_csv(DEST/(split+'.csv'),index=False)
        (DEST/(split+'.partial')).unlink()
        means=df[['T%.2f'%t for t in GRID]].mean()
        print(means,flush=True)
        if split=='valid':
            chosen=selections(df)

def selections(df):
    means=df[['T%.2f'%t for t in GRID]].mean()
    historical=means[['T%.2f'%t for t in (.9,1,1.05,1.10,1.15,1.2,1.25,1.30,1.40,1.50)]]
    return tuple(dict.fromkeys([1.05,float(historical.idxmin()[1:]),float(means.idxmin()[1:])]))

if __name__=='__main__': main()
