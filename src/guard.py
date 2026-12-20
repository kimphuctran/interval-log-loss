"""Interval log-loss control. All comparisons are on the full common vocabulary."""
import math
import torch

def floors(p,digit,remaining,eta=.5):
    """remaining has columns (global, digit). A token may belong to both groups."""
    cap=eta*remaining.clamp_min(0.)
    return torch.where(digit[None,:],cap.min(1,keepdim=True).values,cap[:,[0]])

def redistribute(p,r,b):
    """Return a probability distribution and the fraction of gains retained.
    Inputs must be normalized, strictly positive FP64 rows. b is a broadcastable cap.
    """
    wins=(r-p).clamp_min(0)
    losses=(p-r).clamp_min(0)
    used=torch.minimum(losses,p*(-torch.expm1(-b)))
    mass=wins.sum(-1,keepdim=True)
    coef=torch.where(mass>0,used.sum(-1,keepdim=True)/mass.clamp_min(1e-300),
                     torch.ones_like(mass)).clamp(0,1)
    # max avoids subtractive cancellation even when r is tiny.
    q=torch.where(r<p,torch.maximum(r,p*torch.exp(-b)),p+coef*wins)
    return q,coef.squeeze(1)

def scalar(p,r,b):
    share=((p-r)/p).clamp_min(0)
    cap=-torch.expm1(-b)
    ratios=torch.where(share>0,cap/share.clamp_min(1e-300),torch.ones_like(share))
    coef=ratios.amin(-1,keepdim=True).clamp(0,1)
    return (1-coef)*p+coef*r,coef.squeeze(1)

def select(a,index): return a.gather(1,index[:,None]).squeeze(1)

def update(debt,x,digit):
    return torch.stack(((debt[:,0]+x).clamp_min(0),
                        (debt[:,1]+x*digit).clamp_min(0)),1)

@torch.inference_mode()
def protected(p_logits,r_logits,targets,digit,budgets=(.5,.1),eta=.5,
              policy='redistribute',check=False):
    """Accept targets only after computing q_t. Returns per-position statistics.
    One batch dimension, one sequence dimension, a common vocabulary.
    """
    if not (0<eta<=1 and min(budgets)>=0): raise ValueError('invalid budgets or fraction')
    B=p_logits.new_tensor(budgets,dtype=torch.float64)[None,:]
    D=torch.zeros((len(targets),2),device=targets.device,dtype=torch.float64)
    logs=[]
    for j in range(targets.shape[1]):
        p=stable(p_logits[:,j])
        r=stable(r_logits[:,j])
        b=floors(p,digit,B-D,eta)
        if policy=='ray': q,fraction=scalar(p,r,b)
        elif policy=='redistribute': q,fraction=redistribute(p,r,b)
        else: raise KeyError(policy)
        if check:
            assert torch.isfinite(q).all() and (q>0).all(), (j, policy, p.min(), r.min(), q.min(), p_logits.min(),r_logits.min(), p_logits.max(), (p==0).sum(),(r==0).sum(),(q==0).sum())
            assert (q.sum(-1)-1).abs().max()<1e-11
            assert (q>=p*torch.exp(-b)*(1-2e-12)).all()
        y=targets[:,j]
        x=select(p,y).log()-select(q,y).log()
        D=update(D,x,digit[y])
        logs.append(torch.stack([x,fraction,D[:,0],D[:,1],(q.argmax(1)==y).double()],1))
    logs=torch.stack(logs,1)
    if not torch.all(logs[:,:,2:4]<=B+1e-9): raise ArithmeticError('Budget check failed')
    return logs

def bayes_excess(raw,B=.5):
    """Log-loss excess of a sequence mixture. Prior probability of reference is exp(-B)."""
    total=torch.logaddexp(torch.full_like(raw,-B),math.log(-math.expm1(-B))-raw.cumsum(1))
    return -total.diff(dim=1,prepend=total.new_zeros((len(raw),1)))

def stable(z):
    """Truncate the logit range at 600 nats for underflow-prone padding entries."""
    z=z.double()
    return torch.softmax((z-z.amax(-1,keepdim=True)).clamp_min(-600),-1)
