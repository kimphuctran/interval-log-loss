"""Blockwise free generation with separate caches and full-support sampling.

Each prompt has b*K+1 tokens (b >= 1). The last token starts a block. Earlier
prompt blocks warm up the proposal. The loss budgets start at the first draw.
"""
import torch
import numpy as np
import pandas as pd
from transformers.cache_utils import DynamicCache
from recirc import get_layers, geometry, make_projection, load_model, cases
from guard import stable, floors, redistribute, update, select

@torch.inference_mode()
def generate(m, prompt, digits, pair=(2,4), gain=.15, steps=96, K=16, seed=17981,
             budgets=(.5,.1),eta=.5, rank=16):
    if prompt.shape[1]<K+1 or (prompt.shape[1]-1)%K:
        raise ValueError('Provide a whole number of prompt blocks plus one seed token.')
    if min(budgets)<0 or not 0<eta<=1: raise ValueError('invalid budgets or fraction')
    gen=torch.Generator(device=prompt.device).manual_seed(seed)
    P=make_projection(m.config.hidden_size,rank,prompt.device)
    D=torch.zeros((len(prompt),2),dtype=torch.float64,device=prompt.device)
    B=D.new_tensor(budgets)[None,:]
    d,s=pair
    clean=DynamicCache();edited=DynamicCache()
    tokens=prompt.clone()
    log=[]
    # Only attach hooks during proposal calls. Cache the unedited current block.
    fresh={d:[],s:[]};handles=[]; active=False;edit=None; replay=False
    def capture(i):
        def hook(layer,inputs,output):
            if not active:return
            z=output[0] if isinstance(output,tuple) else output
            fresh[i].append(z[:,K if replay else 0:].clone())
            if i==d and replay:
                z=torch.cat((z[:,:K]+edit,z[:,K:]),1)
                return (z,)+output[1:] if isinstance(output,tuple) else z
        return hook
    def compute_write():
        x=torch.cat(fresh[d],1)
        z=torch.cat(fresh[s],1)
        assert x.size(1)==K
        fresh[d].clear();fresh[s].clear()
        return geometry(x,z,P,gain)[0]-x
    try:
        for i in [d,s]:
            handles.append(get_layers(m)[i-1].register_forward_hook(capture(i)))
        active=True
        for start in range(0,prompt.size(1)-1,K):
            replay=start>0
            if replay: edited.crop(start-K)
            ids=tokens[:,max(0,start-K):start+K]
            edited=m.base_model(input_ids=ids,past_key_values=edited,use_cache=True).past_key_values
            edit=compute_write()
        for t in range(steps):
            active=False
            ref=m.base_model(input_ids=tokens if t==0 else tokens[:,-1:],past_key_values=clean,use_cache=True)
            clean=ref.past_key_values
            p=stable(m.get_output_embeddings()(ref.last_hidden_state[:,-1]))
            active=True
            replay=t%K==0
            if replay:
                if t: edit=compute_write()
                edited.crop(tokens.size(1)-1-K)
            ids=tokens[:,-K-1:] if replay else tokens[:,-1:]
            res=m.base_model(input_ids=ids,past_key_values=edited,use_cache=True)
            edited=res.past_key_values
            r=stable(m.get_output_embeddings()(res.last_hidden_state[:,-1]))
            q,share=redistribute(p,r,floors(p,digits,B-D,eta))
            assert (q.sum(1)-1).abs().max()<1.e-10
            y=torch.multinomial(q,1,generator=gen).squeeze(1)
            x=select(p,y).log()-select(q,y).log()
            D=update(D,x,digits[y])
            assert (D<=B+1e-10).all()
            kl=(p*(p.log()-q.log())).sum(1)
            h2=1.-(p*q).sqrt().sum(1)
            tv=(p-q).abs().sum(1)/2
            rawtv=(p-r).abs().sum(1)/2
            log.append(torch.stack([x,D[:,0],D[:,1],kl,h2,tv,rawtv,share,digits[y].double()],1))
            tokens=torch.cat((tokens,y[:,None]),1)
    finally:
        for hook in handles: hook.remove()
    df=pd.DataFrame(torch.stack(log,1).cpu().numpy().reshape(-1,9),
        columns=['x','D','D_digit','conditional_kl','h2','tv','rawtv','share','digit'])
    df.insert(0,'step',np.tile(np.arange(1,steps+1),len(prompt)))
    return tokens,df

def rollout(dest='out',device='cpu',n=24,steps=96):
    m,tok,digit=load_model('pythia',device)
    x,ids=cases(tok,'wiki','test',n)
    _,df=generate(m,x[:,:17].to(device),digit,steps=steps)
    df.insert(0,'id',np.repeat(ids,steps))
    df.to_csv(str(dest)+'/generation.csv',index=False)
    print(df.groupby('id')[['conditional_kl','h2']].sum().mean())
    print(df.groupby((df.step-1)//16)[['tv','rawtv','share']].mean())
    print(df[['D','D_digit']].max())
    return df
if __name__=='__main__':
    torch.set_num_threads(1)
    rollout()
