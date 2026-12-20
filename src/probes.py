"""Secondary sensor comparison and CPU timing. No tuning on test text."""
from recirc import *
from guard import protected
import pandas as pd

@torch.inference_mode()
def probes(dest='out',device='cpu',n=48):
    m,tok,digit=load_model('pythia',device)
    x,_=cases(tok,'wiki','valid',48)
    V=[]
    for block in x.split(8):
        _,st=recirculate(m,block[:,:32].to(device),(2,4),.15)
        V.extend(st[:,0,1].cpu().tolist())
    thr=float(np.median(V))
    print('event threshold',thr,flush=True)
    rows=[]
    xx,ids=cases(tok,'wiki','test',n)
    for j in range(0,n,8):
        x=xx[j:j+8].to(device)
        y=x[:,17:]; x=x[:,:-1]
        p=base(m,x);lp=true_lp(p.double(),y)
        for setting in ('volume','shape','event','entropy'):
            if setting=='entropy':
                def H(z):
                    z=z.double().log_softmax(-1)
                    return -(z.exp()*z).sum(-1)
                r,_=recirculate(m,x,(2,4),.15,'fixed')
                keep=H(r)>=H(p)
                r=torch.where(keep[...,None],r,p)
                share=keep.float().mean(1)
            else:
                r,st=recirculate(m,x,(2,4),.15,'shape' if setting=='shape' else 'volume',
                              event_threshold=thr if setting=='event' else None)
                share=(st[:,:,0]>0).float().mean(1)
            raw=lp-true_lp(r.double(),y)
            z=protected(p,r,y,digit)
            for i,ident in enumerate(ids[j:j+len(x)]):
                rows.append(dict(id=ident,setting=setting,active=share[i].item(),threshold=thr,
                     raw=raw[i].mean().item(),filtered=z[i,:,0].mean().item(),
                     D=z[i,:,2].max().item(),D_digit=z[i,:,3].max().item()))
            del r
        print('sensors',j+len(x),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(Path(dest)/'sensors.csv',index=False)
    print(df.groupby('setting').mean(numeric_only=True),flush=True)
    # Diagnostic timings, single-sequence CPU or GPU with explicit synchronization.
    # Fixed routes for K=1,4,8,16 use the same target suffix, with earlier feedback at small K.
    # No output head or cache results are reused across independent calls.
    def stamp():
        if device.startswith('cuda'):torch.cuda.synchronize()
        return time.perf_counter()
    profile=[]
    for rep,block in enumerate(xx[:13]):
        x=block[None,:-1].to(device); y=block[None,17:].to(device)
        order=['base','K1','K4','K8','K16','volume','event','joint']
        np.random.default_rng(42+rep).shuffle(order)
        for name in order:
            K=int(name[1:]) if name.startswith('K') else 16
            active=0.
            t0=stamp()
            if name=='base': r=base(m,x)
            else:
                r,st=recirculate(m,x,(2,4),.15,'fixed' if name.startswith('K') else 'volume',K=K,
                                 event_threshold=thr if name=='event' else None)
                r=r[:,-32:]
                if name=='joint':
                    p=base(m,x); z=protected(p,r,y,digit)
            time_ms=1000*(stamp()-t0)
            if name!='base': active=(st[:,:,0]>0).float().mean().item()
            if rep:
                profile.append(dict(rep=rep,setting=name,K=K,active=active,time_ms=time_ms))
        print('timing',rep,flush=True)
    df=pd.DataFrame(profile)
    df.to_csv(Path(dest)/'timing.csv',index=False)
    print(df.groupby('setting').time_ms.quantile([.25,.5,.75]).unstack(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    probes()
