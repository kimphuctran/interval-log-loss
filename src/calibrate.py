"""Post-hoc domain calibration diagnostic for Qwen, selected on GSM8K TRAIN questions."""
from recirc import *
import pandas as pd

@torch.inference_mode()
def calibration(dest='out',device='cpu',batch=8):
    m,tok,digit=load_model('qwen',device)
    ts=[.9,1.,1.05,1.10,1.15,1.20,1.25,1.30,1.40,1.50]
    for split,n in [('valid',48),('test',120)]:
        xx,ids=cases(tok,'gsm8k',split,n)
        rows=[]
        for j in range(0,n,batch):
            x=xx[j:j+batch].to(device)
            y=x[:,17:]
            p=base(m,x[:,:-1])
            b=true_lp(p.double(),y)
            for t in ts:
                v=b-true_lp(p.double()/t,y)
                for k,idx in enumerate(ids[j:j+len(x)]):
                    rows.append(dict(id=idx,temperature=t,delta=v[k].mean().item()))
            del p
        data=pd.DataFrame(rows)
        data.to_csv(Path(dest)/('qwen_domain_'+split+'.csv'),index=False)
        if split=='valid':
            best=data.groupby('temperature').delta.mean().idxmin()
            ts=[best]
        print(split,data.groupby('temperature').delta.mean(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    calibration()
