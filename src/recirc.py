"""Frozen block recirculation. A layer number denotes the output of a 1-based block."""
import json, os, re, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODELS = {
    'pythia': ('EleutherAI/pythia-70m','a39f36b100fe8a5377810d56c3f4789b9c53ac42',6),
    'smol': ('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2',30),
    'qwen': ('Qwen/Qwen2.5-0.5B','060db6499f32faf8b98477b0a26969ef7d8b9987',24),
    'gpt': ('distilbert/distilgpt2','2290a62682d06624634c1f46a6ad5be0f47f38aa',6)}
PAIRS = {6: [(1,3),(2,4),(3,5),(1,6)],30:[(5,12),(9,17),(17,25),(5,30)],
         24:[(4,10),(7,14),(14,20),(4,24)]}

def load_model(key,device='cpu'):
    model_id,rev,n=MODELS[key]
    local=Path('models')/model_id.split('/')[-1]
    path=str(local) if (local/'model.safetensors').exists() else model_id
    kw={} if path!=model_id else {'revision':rev}
    tok=AutoTokenizer.from_pretrained(path,**kw)
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,
                  attn_implementation='sdpa',**kw).to(device).eval().requires_grad_(False)
    assert model.config.num_hidden_layers==n
    # Defined on vocabulary strings, not on observed next tokens.
    digits=torch.zeros(model.config.vocab_size,dtype=torch.bool,device=device)
    for token,idx in tok.get_vocab().items():
        if re.search('[0-9]',token): digits[idx]=True
    return model,tok,digits

def cases(tok,corpus,split,count,length=48):
    rows=[]; ids=[]
    for line in Path('data',corpus+'_'+split+'.jsonl').read_text(encoding='utf8').splitlines():
        item=json.loads(line)
        s=tok.encode(item['text'],add_special_tokens=False)
        if len(s)>=length+1:
            rows.append(s[:length+1]); ids.append(item['id'])
        if len(rows)==count: break
    if len(rows)!=count: raise ValueError(f'Only {len(rows)} eligible passages')
    return torch.tensor(rows),ids

def make_projection(width,rank,device,seed=22940):
    gen=torch.Generator().manual_seed(seed)
    return (torch.randn(width,rank,generator=gen)/width**0.5).to(device)

def geometry(d,s,P,gain,mode='volume',nu=0.1):
    """Exact block capacity check with geometric backtracking on a common gain."""
    b,k,h=d.shape
    norm=lambda z: torch.linalg.vector_norm(z,dim=-1,keepdim=True).clamp_min(1e-12)
    v=s*(norm(d)/norm(s))
    if mode=='fixed':
        return d+gain*v,torch.full((b,),gain,device=d.device),torch.zeros(b,device=d.device)
    if mode not in ('volume','orthogonal','trace','shape'): raise KeyError(mode)
    if mode=='orthogonal':
        v=v-d*((v*d).sum(-1,keepdim=True)/norm(d).square())
    if k<2: raise ValueError('Volume gating needs at least two rows.')
    # The unedited per-row scale stays fixed along each candidate ray.
    scale=h**0.5/norm(d)
    x=((d*scale)@P).double(); w=((v*scale)@P).double()
    x=x-x.mean(1,keepdim=True); w=w-w.mean(1,keepdim=True)
    t=d.new_tensor([gain,gain/2,gain/4,gain/8,0.],dtype=torch.float64)
    z=x[:,None]+t[None,:,None,None]*w[:,None]
    if mode=='shape':
        # Re-normalize AFTER each candidate write to remove the scale channel.
        u=d[:,None]+t.to(d.dtype)[None,:,None,None]*v[:,None]
        z=((h**0.5*u/norm(u))@P).double()
        z=z-z.mean(2,keepdim=True)
    r=P.shape[1]
    cov=z.transpose(-1,-2)@z/(nu*(k-1))
    if mode=='trace':
        score=cov.diagonal(dim1=-2,dim2=-1).sum(-1)/r
    else:
        score=torch.linalg.slogdet(cov+torch.eye(r,device=d.device))[1]/(2*r)
    delta=score-score[:,[-1]]
    pick=(delta>=0).int().argmax(-1)
    a=t[pick].to(d.dtype)
    return d+a[:,None,None]*v,a,delta.gather(1,pick[:,None]).squeeze(1)

def get_layers(model):
    if model.config.model_type=='gpt_neox': return model.gpt_neox.layers
    if model.config.model_type=='gpt2': return model.transformer.h
    return model.model.layers

@torch.inference_mode()
def recirculate(model,x,pair,gain=0.1,mode='volume',K=16,rank=16,seed=22940,second=None,event_threshold=None):
    """Unscored warm-up, then blocks of K predictions. Edits apply to REPLAYED rows only.
    All prefix rows before the replayed block are retained in the edited KV cache.
    Optional second=(destination,source,gain) writes a second route additively.
    """
    assert x.shape[1]%K==0 and x.shape[1]>=2*K
    layers=get_layers(model); paths=[(*pair,gain)]
    if second is not None: paths.append(second)
    for d,s,_ in paths: assert 1<=d<s<=len(layers)
    assert len({d for d,s,a in paths})==len(paths)
    P=make_projection(model.config.hidden_size,rank,x.device,seed)
    cache=DynamicCache(); outputs=[]; edits={}; fresh={}; hooks=[]; stats=[]
    def hook_at(idx):
        def patch(layer,inputs,output):
            z=output[0] if isinstance(output,tuple) else output
            fresh[idx]=z[:,-K:].clone()
            if idx in edits:
                # The dual variant adds the stored delta to the replay at the later site.
                z=torch.cat((z[:,:K]+edits[idx],z[:,K:]),dim=1)
                return (z,)+output[1:] if isinstance(output,tuple) else z
        return patch
    try:
        for i in sorted({i for d,s,a in paths for i in (d,s)}):
            hooks.append(layers[i-1].register_forward_hook(hook_at(i)))
        for j in range(0,x.shape[1],K):
            skip=j and event_threshold is not None and not edits
            if j and not skip: cache.crop(j-K)
            tokens=x[:,j if skip else max(0,j-K):j+K]
            # The output head is only needed on current rows.
            res=model.base_model(input_ids=tokens,use_cache=True,past_key_values=cache)
            cache=res.past_key_values
            if j: outputs.append(model.get_output_embeddings()(res.last_hidden_state[:,-K:]))
            if j+K<x.shape[1]:
                for d,s,a in paths:
                    z,actual,delta=geometry(fresh[d],fresh[s],P,a,mode)
                    if event_threshold is not None:
                        if len(paths)!=1: raise ValueError('Event test uses a single route')
                        keep=delta>=event_threshold
                        actual=actual*keep
                        if keep.any():
                            edits[d]=(z-fresh[d])*keep[:,None,None]
                        else:
                            edits.clear()
                    else:
                        edits[d]=z-fresh[d]
                    stats.append(torch.stack([actual,delta],1))
    finally:
        for handle in hooks: handle.remove()
    return torch.cat(outputs,1),torch.stack(stats,1)

@torch.inference_mode()
def base(model,x,warmup=16):
    z=model.base_model(input_ids=x,use_cache=False).last_hidden_state[:,warmup:]
    return model.get_output_embeddings()(z)

def true_lp(logits,y):
    return logits.gather(-1,y.unsqueeze(-1)).squeeze(-1)-torch.logsumexp(logits,-1)
