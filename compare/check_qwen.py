"""Reproduce the first Qwen2.5 batch from a fresh model instance."""
from baselines import torch,np,pd,Path,os,ROOT,load_model,cases,base,recirculate,measure,CONFIG,summarize
import json
import argparse

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--original',type=Path,default=ROOT/'out')
    ap.add_argument('--results',type=Path,default=ROOT/'compare'/'results')
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    os.chdir(ROOT)
    model,tok,digit=load_model('qwen','cpu')
    xx,ids=cases(tok,'wiki','test',8)
    P=base(model,xx[:,:-1])
    y=xx[:,17:]
    orig=pd.read_csv(args.original/'qwen_wiki.csv')
    logs=-P.double().log_softmax(-1).gather(2,y[:,:,None]).squeeze(2).numpy().ravel()
    print('fresh instance vs original base NLL max gap',np.abs(orig.base.to_numpy()[:256]-logs).max())
    pair,gain=CONFIG['qwen']
    R,st=recirculate(model,xx[:,:-1],pair,gain,'volume')
    choices=json.loads((args.results/'qwen_audit.json').read_text())['chosen']
    data,pool=measure(P,R,y,digit,choices)
    data['gain']=st[:,:,0].repeat_interleave(16,1).numpy()
    for k,v in pool.items():
        data[k]=v[:,:,0]
    df=pd.DataFrame({k:v.ravel() for k,v in data.items()})
    df.insert(0,'id',np.repeat(ids,32))
    df.insert(1,'pos',np.tile(np.arange(17,49),len(y)))
    for k in ('base','volume','joint'):
        print(k,'fresh vs original max gap',np.abs(orig[k].to_numpy()[:256]-df[k].to_numpy()).max())
    recorded=pd.read_csv(args.results/'qwen_tokens.csv')
    assert df.id.tolist()==recorded.id.tolist()[:256]
    fresh=pd.concat([df,recorded.iloc[256:]],ignore_index=True)
    summ=summarize(fresh)
    print(summ.iloc[:,:12].to_string(index=False))
    print('strict reversals fresh',int((fresh.kl_flipped>0).sum()))
