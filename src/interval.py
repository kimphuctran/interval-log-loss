"""Reference implementation for overlapping groups, rates and two-sided control.

The all-ones first row represents the global group. Every call to decide
precedes the outcome. Commit the same observed outcome to both models.
"""
import numpy as np


class IntervalFilter:
    def __init__(self, budget, upper=None, rate=None):
        self.b = np.array(budget, float, ndmin=1)
        self.u = None if upper is None else np.array(upper, float, ndmin=1)
        self.rho = np.zeros_like(self.b) if rate is None else np.array(rate, float, ndmin=1)
        for value in (self.b, self.u, self.rho):
            if value is not None and (value.shape != self.b.shape or value.ndim!=1
                    or not np.isfinite(value).all() or np.any(value < 0)):
                raise ValueError('Budgets and rates must be compatible nonnegative vectors')
        self.loss = np.zeros_like(self.b)
        self.gain = np.zeros_like(self.b)
        self.pending = None

    def decide(self, reference, proposal, groups, eta=1.):
        if self.pending is not None:
            raise RuntimeError('Commit the preceding outcome first')
        p, r = map(lambda z: np.array(z, dtype=float), (reference, proposal))
        m = np.array(groups, dtype=bool)
        for z in (p, r):
            if z.ndim!=1 or z.shape!=p.shape or not np.all(z>0) or abs(z.sum()-1)>1.e-12:
                raise ValueError('Use positive probability vectors on a common alphabet')
        if m.shape!=(len(self.b),len(p)) or not m[0].all() or not (0 < eta <= 1):
            raise ValueError('Invalid membership matrix or spending fraction')
        def smallest(v):
            return np.where(m, v.clip(min=0)[:,None], np.inf).min(axis=0)
        lower = p*np.exp(-eta*smallest(self.b-self.loss+self.rho))
        upper = np.ones_like(p) if self.u is None else np.minimum(
            1.,p*np.exp(np.minimum(700,smallest(self.u-self.gain))))
        if np.any(lower<=0):
            raise ArithmeticError('Underflow in the floor')
        cost = np.minimum((p-r).clip(min=0), p-lower)
        proposed = (r-p).clip(min=0)
        capacity = np.minimum(proposed,upper-p)
        total = min(cost.sum(), capacity.sum())
        active = proposed > 0
        if not active.any() or total==0:
            q = p.copy()
            fraction = float(not active.any())
        else:
            if self.u is None:
                added = total/proposed.sum()*proposed
            else:
                lo, hi = 0., 1.
                for _ in range(64):
                    mid = (lo+hi)/2
                    if np.minimum(capacity,mid*proposed).sum() < total:
                        lo = mid
                    else:
                        hi = mid
                added = np.minimum(capacity,hi*proposed)
            # Convex combination on losses avoids subtractive cancellation.
            a = total/cost.sum()
            q = np.where(r < p, (1-a)*p + a*np.maximum(r,lower), p+added)
            fraction = (added[active]/proposed[active]).min()
        if (abs(q.sum()-1)>2.e-12 or np.any(q<lower-2.e-15)
                or np.any(q>upper+2.e-15) or np.any(q<=0)):
            raise ArithmeticError('Inaccurate allocation')
        self.pending = (m,np.log(p)-np.log(q))
        return q, float(fraction)

    def commit(self, outcome):
        if self.pending is None:
            raise RuntimeError('Decide before committing an outcome')
        m, x = self.pending
        if not isinstance(outcome,(int,np.integer)) or not 0 <= outcome < len(x):
            raise ValueError('Invalid outcome')
        self.loss = np.maximum(0,self.loss+m[:,outcome]*(x[outcome]-self.rho))
        if self.u is not None:
            self.gain = np.maximum(0,self.gain-m[:,outcome]*x[outcome])
        if np.any(self.loss>self.b+1e-10) or (self.u is not None and np.any(self.gain>self.u+1e-10)):
            raise ArithmeticError('Interval violation')
        self.pending = None


def check():
    rng = np.random.default_rng(17981)
    n = 32
    for use_upper in (False,True):
        for rate in (0.,.001):
            engine = IntervalFilter([.5,.1,.2],[.4,.15,.3] if use_upper else None,[rate,0.,0.])
            costs = []
            for t in range(n):
                p,r = rng.dirichlet(np.ones(9),2)
                m = rng.random((3,9))<.5
                m[0] = True
                q, keep = engine.decide(p,r,m,eta=1/(n-t))
                assert np.all(q >= np.minimum(p,r)-1e-12)
                assert np.all(q <= np.maximum(p,r)+1e-12)
                if not use_upper:
                    assert keep+1e-12 >= -np.expm1(-.1/n)
                y = rng.choice(9,p=q)
                costs.append(m[:,y]*(np.log(p[y])-np.log(q[y])))
                engine.commit(y)
                for start in range(t+1):
                    observed = np.sum(costs[start:],axis=0)
                    assert np.all(observed<=engine.b+engine.rho*(t-start+1)+1.e-10)
                    if use_upper:
                        assert np.all(-observed<=engine.u+1.e-10)
    print('Checks passed for 4 trajectories, 3 overlapping groups, 528 intervals each.')


if __name__ == '__main__':
    check()
