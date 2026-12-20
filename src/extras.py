"""Prespecified interfaces for the exploratory checks and a held-out learned gate."""
from recirc import *
from study import get_choice
from guard import protected
from adaptive import demo
import pandas as pd
import argparse

def fit(dest='out',device='cpu',n=120,n_train=96,batch=4):
    for w,label in [((0.,0.,0.),'ce'),((1.,1.,1.),'penalty')]:
        gate,log,frame=demo('pythia',device,n_train=n_train,n_test=n,batch=batch,epochs=1,weights=w)
        log.to_csv(Path(dest)/('learn_'+label+'_train.csv'),index=False)
        frame.to_csv(Path(dest)/('learn_'+label+'_eval.csv'),index=False)
        print(label, frame.mean(numeric_only=True),flush=True)

@torch.inference_mode()
def sweep(dest='out',device='cpu',n=48,batch=8):
    key='pythia'
    m,tok,digit=load_model(key,device)
    T,pair,gain,_,_=get_choice(key,dest)
    xx,ids=cases(tok,'wiki','test',n)
    blocks=[]
    for j in range(0,n,batch):
        x=xx[j:j+batch].to(device); y=x[:,17:]; x=x[:,:-1]
        p=base(m,x); lp=true_lp(p.double(),y)
        r,st=recirculate(m,x,pair,gain,'volume')
        for B,C,eta in [(.1,.02,.5),(.25,.05,.5),(.5,.1,.5),(1.,.2,.5),(2.,.4,.5),
                        (.5,.5,.5),(.5,.1,1.),(.5,.1,.25)]:
            z=protected(p,r,y,digit,(B,C),eta,check=False)
            frame=pd.DataFrame({'id':np.repeat(ids[j:j+len(y)],32),'pos':np.tile(np.arange(17,49),len(y)),
                                 'B':B,'C':C,'eta':eta,'digit':digit[y].int().cpu().numpy().ravel()})
            for i,k in enumerate(['x','share','D','D_digit','accuracy']):
                frame[k]=z[:,:,i].cpu().numpy().ravel()
            blocks.append(frame)
        print('sensitivity',j+len(y),flush=True)
    pd.concat(blocks).to_csv(Path(dest)/'sensitivity.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cpu')
    args=ap.parse_args();torch.set_num_threads(1)
    sweep(device=args.device)
    fit(device=args.device)
