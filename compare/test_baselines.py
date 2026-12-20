"""Small independent checks. Run with python -B compare/test_baselines.py."""
import itertools
from baselines import torch,np,waterfill,mix_losses,GRID,worst

def check_projection():
    gen=torch.Generator().manual_seed(4158)
    err=0.
    # Bisection independently checks Newton's finite active sets.
    for scale in (1.,7.,50.):
        p=torch.softmax(scale*torch.randn((100,17),generator=gen,dtype=torch.float64),1)
        r=torch.softmax(scale*torch.randn((100,17),generator=gen,dtype=torch.float64),1)
        for eta in (0.,.0001,.5,1.):
            floor=p*torch.exp(-eta*torch.rand(p.shape,generator=gen,dtype=p.dtype))
            q,_=waterfill(r,floor)
            assert (q>=floor).all() and (q>0.).all()
            assert (q.sum(1)-1.).abs().max() < 5e-14
            f=floor.numpy()
            proposal=r.numpy()
            low=np.zeros((len(f),1)); high=np.ones_like(low)
            for _ in range(80):
                m=.5*(low+high)
                free=np.maximum(f,m*proposal).sum(axis=1,keepdims=True)<1.
                low=np.where(free,m,low)
                high=np.where(free,high,m)
            oracle=np.maximum(f,high*proposal)
            err=max(err,np.abs(oracle-q.numpy()).max())
            np.testing.assert_allclose(q.numpy(),oracle,rtol=0.,atol=6e-14)
    print('Independent projection check, 1200 rows. Maximum absolute error',err)

def check_share():
    raw=np.random.default_rng(998).standard_normal((3,6))
    losses=mix_losses(raw,GRID['share'],True)
    # Sum all reference/proposal hidden paths ending at each prefix.
    for i,(w,s) in enumerate(GRID['share']):
        for t in range(1,raw.shape[1]+1):
            evidence=np.zeros(len(raw))
            for path in itertools.product((0,1),repeat=t):
                mass=w if path[0] else 1.-w
                for a,b in zip(path[1:],path[:-1]):
                    mass*=s if a!=b else 1.-s
                evidence+=mass*np.exp(-raw[:,:t]@np.array(path))
            np.testing.assert_allclose(-np.log(evidence),losses[:,:t,i].sum(1),atol=1e-13)
    # Compare rolling update to the closed-form Bayes sequence mixture at s=0.
    z=raw.cumsum(1)
    w=.4
    i=GRID['share'].index((w,0.))
    np.testing.assert_allclose(losses[:,:,i].cumsum(1),-np.log(1.-w+w*np.exp(-z)),atol=1e-13)
    print('Fixed-share agrees with exhaustive hidden-path sums and the zero-switch limit.')

def check_intervals():
    raw=np.random.default_rng(13).standard_normal((24,32))
    for a in (raw,raw*(raw>0),raw*(raw<0)):
        brute=np.maximum(0,np.max([a[:,i:j].sum(1) for i in range(32) for j in range(i+1,33)],axis=0))
        np.testing.assert_allclose(brute,worst(a),atol=1e-13)
    print('Interval maxima agree with exhaustive enumeration.')

if __name__=='__main__':
    torch.set_num_threads(1)
    check_projection()
    check_share()
    check_intervals()
