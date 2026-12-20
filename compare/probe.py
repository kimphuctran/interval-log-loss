"""Reconcile Pythia's first WikiText batch with the supplied ledger and audit directions."""
import argparse
from baselines import (torch,np,pd,Path,os,ROOT,load_model,cases,base,recirculate,
                       CONFIG,stable,select,waterfill,redistribute,update,floors,BUDGET)

@torch.inference_mode()
def check(model,x,digit,original,folder,threads,mode):
    pair,gain=CONFIG['pythia']
    torch.set_num_threads(threads)
    y=x[:,17:]
    p0=base(model,x[:,:-1])
    r0,st=recirculate(model,x[:,:-1],pair,gain,mode)
    B=torch.tensor(BUDGET,dtype=torch.float64)[None,:]
    D={k:torch.zeros(len(y),2,dtype=torch.float64) for k in ('joint','kl')}
    data={k:[] for k in ['base','volume','joint','kl','kl_flip','joint_flip',
                          'kl_worst_flip','joint_worst_flip','kl_below','joint_below']}
    for t in range(y.shape[1]):
        p=stable(p0[:,t])
        r=stable(r0[:,t])
        a=select(p,y[:,t]).log()
        data['base'].append(-a)
        data['volume'].append(a-select(r,y[:,t]).log())
        for k in D:
            cap=floors(p,digit,B-D[k],.5)
            if k=='kl':
                q,_=waterfill(r,p*torch.exp(-cap))
            else:
                q,_=redistribute(p,r,cap)
            # Strict reversal by >1e-12 probability in BOTH coordinate differences.
            flip=((r-p)>1e-12)&((p-q)>1e-12) | ((p-r)>1e-12)&((q-p)>1e-12)
            data[k+'_flip'].append(flip.sum(1))
            data[k+'_worst_flip'].append(torch.where(flip,(q-p).abs(),0.).max(1).values)
            data[k+'_below'].append((q < torch.minimum(p,r)-1e-12).sum(1))
            y0=y[:,t]
            val=a-select(q,y0).log()
            D[k]=update(D[k],val,digit[y0])
            data[k].append(val)
    frame=pd.DataFrame({k:torch.stack(v,1).numpy().ravel() for k,v in data.items()})
    frame.insert(0,'id',original.id)
    frame.insert(1,'pos',original.pos)
    frame['gain']=st[:,:,0].repeat_interleave(16,1).numpy().ravel()
    frame['dH']=st[:,:,1].repeat_interleave(16,1).numpy().ravel()
    frame.to_csv(folder/f'probe_{threads}_{mode}.csv',index=False)
    print('threads',threads,'mode',mode,flush=True)
    for k in ['base','volume','joint','gain','dH']:
        if k=='dH' and mode=='fixed': continue
        print(k,'max abs gap',float((frame[k]-original[k]).abs().max()),flush=True)
    for k in ['kl','joint']:
        print(k,'# steps with reversals',int((frame[k+'_flip']>0).sum()),'of',len(frame),
               'max departure',float(frame[k+'_worst_flip'].max()),'mean coordinates',frame[k+'_flip'].mean(),flush=True)
    return frame

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--original',type=Path,default=ROOT/'out')
    ap.add_argument('--dest',type=Path,default=ROOT/'compare'/'probe')
    args=ap.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    os.chdir(ROOT)
    torch.set_num_interop_threads(1)
    model,tok,digit=load_model('pythia','cpu')
    x,ids=cases(tok,'wiki','test',8)
    original=pd.read_csv(args.original/'pythia_wiki.csv',nrows=256)
    assert ids==original.id.unique().tolist()
    a=check(model,x,digit,original,args.dest,1,'volume')
    b=check(model,x,digit,original,args.dest,2,'volume')
    c=check(model,x,digit,original,args.dest,2,'fixed')
    print('one/two thread volume max difference',float((a.volume-b.volume).abs().max()))
    print('two thread volume vs fixed max difference',float((b.volume-c.volume).abs().max()))
