"""Cross-check numerical implementation against direct intervals and a separate LP."""
import itertools, math
import torch
import numpy as np
from guard import redistribute, protected, scalar, stable
from scipy.optimize import linprog

def check_optimizer(N=128):
    rng=np.random.default_rng(1977)
    worst=0
    for _ in range(N):
        m=int(rng.integers(3,14))
        p,r=rng.dirichlet(np.ones(m),size=2)
        b=rng.random(m)*rng.choice([0.,.01,.5,2.])
        l=p*np.exp(-b)
        q,t=redistribute(*[torch.tensor(a)[None,:] for a in (p,r,b)])
        _,s=scalar(*[torch.tensor(a)[None,:] for a in (p,r,b)])
        q=q.numpy()[0]; t=t.item()
        idx=np.where(r>p)[0]
        A=np.zeros((len(idx),m+1))
        A[np.arange(len(idx)),idx]=-1;A[:,-1]=r[idx]-p[idx]
        lp=linprog(np.r_[np.zeros(m),-1.],A_ub=A,b_ub=-p[idx],A_eq=np.r_[np.ones(m),0.][None,:],
                   b_eq=[1.],bounds=list(zip(np.maximum(np.minimum(p,r),l),np.maximum(p,r)))+[(0,1)])
        assert lp.success and t+1e-10>=s.item()
        worst=max(worst,abs(t+lp.fun),abs(q.sum()-1),abs(.5*np.abs(r-q).sum()-np.maximum(l-r,0).sum()))
    assert worst<2e-7
    z=torch.tensor([[.2,.3,.5]],dtype=torch.float64)
    assert torch.equal(redistribute(z,z,z*0)[0],z)
    print(f'{N} LP and TV checks, largest discrepancy {worst:.3g}')

def check_intervals():
    torch.manual_seed(156)
    # Exhaustively visit every path of the same ternary, history-dependent tree.
    x=torch.tensor(list(itertools.product(range(3),repeat=6)))
    g=torch.tensor([False,True,True]); p=[]; r=[]
    for t in range(x.shape[1]):
        addr=(x[:,:t]*3**torch.arange(t)).sum(1).long()
        p.append(torch.randn(3**t,3)[addr]); r.append((torch.randn(3**t,3)*3)[addr])
    p,r=torch.stack(p,1),torch.stack(r,1)
    for eta in (.5,1.):
        stats=protected(p,r,x,g,eta=eta,check=True)
        for k,mask,cap in [(2,1.,.5),(3,g[x],.1)]:
            v=stats[:,:,0]*mask
            for t in range(1,7):
                worst=torch.stack([v[:,i:t].sum(1) for i in range(t+1)]).amax(0)
                assert abs(worst-stats[:,t-1,k]).max()<1e-11 and worst.max()<cap+1e-11
    print('729 paths x 21 intervals x 2 groups x 2 spending fractions verified')

def check_extremal():
    for alpha in (0.,.1,.5,.9):
        for B in (.1,.5,1.,3.):
            c=math.exp(-B)
            for n in (1,2,8,64):
                val=(B if not alpha else 1-c**alpha)*(1-(1-c)**n)/c
                e=1e-180
                a=1-c*(1-e)
                k=((1-e)*B+e*math.log(e/a)) if not alpha else 1-e**(1-alpha)*a**alpha-(1-e)*c**alpha
                actual=k*(1-a**n)/(1-a)
                assert math.isclose(actual,val,rel_tol=1e-11,abs_tol=1e-11)
    print('64 limiting binary checks of the finite-horizon constant')

def check_cache(key='pythia',device='cpu'):
    from recirc import load_model, base, recirculate, cases, PAIRS, MODELS
    m,tok,digit=load_model(key,device)
    pair=PAIRS[MODELS[key][2]][1]
    xx,_=cases(tok,'wiki','valid',2)
    x=xx[:,:-1].to(device)
    b=base(m,x)
    z,_=recirculate(m,x,pair,0.,'fixed')
    tv=lambda a,b: (stable(a)-stable(b)).abs().sum(-1).amax().item()/2
    null=tv(b,z)
    r,st=recirculate(m,x,pair,.15)
    changed=x.clone(); changed[:,25:]=changed[:,25:].flip(1)
    rp,_=recirculate(m,changed,pair,.15)
    prefix=tv(r[:,:9],rp[:,:9])
    # Null gain on block 2 after an edit on block 1 does not restore the clean cache.
    import recirc
    f=recirc.geometry
    calls=[]
    def first_only(d,s,P,gain,mode):
        calls.append(True)
        return f(d,s,P,gain if len(calls)==1 else 0.,'fixed')
    try:
        recirc.geometry=first_only
        residual,_=recirculate(m,x,pair,.15,'fixed')
    finally:
        recirc.geometry=f
    carry=tv(residual[:,16:],b[:,16:])
    assert null<.001 and prefix<.001 and st[:,:,1].min()>=-1e-10 and carry>null
    print(key,'max TV: zero gain, prefix perturbation, and residual after switching off',null,prefix,carry)

if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    check_optimizer();check_intervals();check_extremal()
    for key in sys.argv[1:]: check_cache(key)
