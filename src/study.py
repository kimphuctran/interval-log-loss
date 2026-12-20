"""Held-out comparison. The only tuning input is the WikiText validation CSV."""
import argparse,time,os
from recirc import *
from guard import protected,bayes_excess
import pandas as pd

def get_choice(key,dest='out'):
    df=pd.read_csv(Path(dest)/(key+'_valid.csv'))
    by=df.groupby('setting').delta.mean()
    temp=float(by.filter(like='temp').idxmin().split('_')[1])
    fixed=by.filter(like='fixed')
    def parse(z):
        name,d,s,a=z.split('_');return (int(d),int(s)),float(a)
    return temp,*parse(fixed.idxmin()),*parse(fixed.idxmax())

@torch.inference_mode()
def run(key,n=120,batch=8,device='cpu',dest='out',corpora=('wiki','gsm8k','lambada'),
        stress=False):
    m,tok,digit=load_model(key,device)
    T,pair,gain,bad,badgain=get_choice(key,dest)
    if stress: pair,gain=bad,badgain
    print(key,T,pair,gain,'stress',stress,'digit IDs',digit.sum().item(),flush=True)
    for corpus in corpora:
        xx,ids=cases(tok,corpus,'test',n)
        path=Path(dest)/(key+'_'+corpus+('_stress' if stress else '')+'.csv')
        start=0
        if path.exists():
            frame=pd.read_csv(path)
            start=len(frame)//32
            assert start*32==len(frame) and list(frame.id.unique())==ids[:start]
        for j in range(start,n,batch):
            t0=time.perf_counter()
            x=xx[j:j+batch].to(device); y=x[:,17:]; x=x[:,:-1]
            p=base(m,x); lp=p.double().log_softmax(-1).gather(2,y[:,:,None]).squeeze(2)
            records={'base':-lp,'digit':digit[y].int(),'base_acc':(p.argmax(-1)==y).int()}
            if not stress:
                records['temp']=lp-(p.double()/T).log_softmax(-1).gather(2,y[:,:,None]).squeeze(2)
            tb=time.perf_counter()
            # Run the volume policy first. If it always takes the full step, the
            # fixed trace (including its closed-loop cache) is exactly the same.
            for variant in ('volume','fixed'):
                if variant=='fixed' and full:
                    for col,new in [('volume','fixed'),('volume_acc','fixed_acc'),
                                    ('joint','fixedguard'),('joint_share','fixedguard_share'),
                                    ('joint_acc','fixedguard_acc')]:
                        records[new]=records[col]
                    continue
                r,st=recirculate(m,x,pair,gain,variant)
                records[variant]=lp-r.double().log_softmax(-1).gather(2,y[:,:,None]).squeeze(2)
                records[variant+'_acc']=(r.argmax(-1)==y).int()
                if variant=='volume':
                    full=bool((st[:,:,0].float()==gain).all())
                    records['gain']=st[:,:,0].repeat_interleave(16,1)
                    records['dH']=st[:,:,1].repeat_interleave(16,1)
                    records['bayes']=bayes_excess(records[variant])
                for name in (['fixedguard'] if variant=='fixed' else ['joint','ray']):
                    z=protected(p,r,y,digit,policy='ray' if name=='ray' else 'redistribute',
                                check=(j==0))
                    records[name]=z[:,:,0];records[name+'_share']=z[:,:,1]
                    records[name+'_acc']=z[:,:,4].int()
                del r
            del p,lp
            out=pd.DataFrame({k:v.cpu().numpy().reshape(-1) for k,v in records.items()})
            out.insert(0,'id',np.repeat(ids[j:j+len(y)],32))
            out.insert(1,'pos',np.tile(np.arange(17,49),len(y)))
            if j: out=out[pd.read_csv(path,nrows=0).columns]
            out.to_csv(path,mode='a' if j else 'w',index=False,header=(j==0))
            print(key,corpus,j+len(y),'base',round(tb-t0,2),'all',round(time.perf_counter()-t0,2),
                  out[['fixed','volume','joint','joint_share','ray_share','gain']].mean().round(5).values,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('keys',nargs='+',choices=list(MODELS));ap.add_argument('--n',type=int,default=120)
    ap.add_argument('--stress',action='store_true');ap.add_argument('--device',default='cpu')
    ap.add_argument('--batch',type=int,default=8);ap.add_argument('--corpora',nargs='+',default=['wiki','gsm8k','lambada'])
    args=ap.parse_args();torch.set_num_threads(2)
    for k in args.keys:
        run(k,args.n,args.batch,args.device,corpora=args.corpora,stress=args.stress)
