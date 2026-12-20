from recirc import *
import sys,time,pandas as pd
def tune(key,n=48,batch=8,device='cpu',dest='out'):
    model,tok,_=load_model(key,device); rows=[]
    xx,ids=cases(tok,'wiki','valid',n)
    for j in range(0,n,batch):
        x=xx[j:j+batch].to(device); y=x[:,17:]; x=x[:,:-1]
        p=base(model,x); b=true_lp(p,y)
        def record(name,l,gate=1.):
            for idx,a,v in zip(ids[j:j+batch],l.mean(1).tolist(),b.mean(1).tolist()):
                rows.append(dict(id=idx,setting=name,lp=a,delta=v-a,activation=gate))
        for t in (0.85,0.9,0.95,1.,1.05,1.10,1.15):
            record(f'temp_{t}',true_lp(p/t,y))
        del p
        for d,s in PAIRS[MODELS[key][2]]:
            for a in (0.05,0.15):
                r,z=recirculate(model,x,(d,s),a,'fixed')
                record(f'fixed_{d}_{s}_{a}',true_lp(r,y))
                del r
        frame=pd.DataFrame(rows)
        frame.to_csv(Path(dest)/(key+'_valid.csv'),index=False)
        print(key,j+len(x),frame.groupby('setting').delta.mean().sort_values().round(6),time.time(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for key in sys.argv[1:]: tune(key)
