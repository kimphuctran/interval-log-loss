"""Optional learned dual-path proposal. Independent of the training-free study.

Example from the project root (after preparing data):
    PYTHONPATH=src python -c "from adaptive import demo; gate, log, rows = demo()"

The first 48 WikiText validation records are reserved for the fixed-route sweep.
The two-layer MLP alone is fitted, on subsequent validation records. The test
suffixes are scored by teacher forcing. This is a separate adaptation protocol.
"""
import torch
from torch import nn
import torch.nn.functional as F
import pandas as pd
from transformers.cache_utils import DynamicCache
from recirc import (PAIRS, base, cases, get_layers, load_model, make_projection,
                    true_lp)
from guard import protected


def norm(z):
    return z.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def capacity(z, scale, projection, nu=0.1):
    """Fixed pre-write row scale for the comparison at a replay site."""
    x = ((z * scale) @ projection).double()
    x = x - x.mean(1, keepdim=True)
    cov = x.transpose(-1, -2) @ x / (nu * (x.shape[1] - 1))
    r = projection.shape[1]
    return torch.linalg.slogdet(cov + torch.eye(r, device=z.device))[1] / (2*r)


class DualGate(nn.Module):
    """Two scalars per completed block from six features per route."""
    def __init__(self, width, rank=16, seed=22940, maximum=0.15):
        super().__init__()
        self.register_buffer('projection', make_projection(width, rank, 'cpu', seed))
        self.net = nn.Sequential(nn.Linear(12, 32), nn.Tanh(), nn.Linear(32, 2))
        self.maximum = maximum

    def forward(self, fresh, routes, orthogonal=True):
        feats, directions = [], []
        for j, (d, s) in enumerate(routes):
            x, z = fresh[d], fresh[s]
            nx, nz = norm(x), norm(z)
            cx, cz = x / nx, z / nz
            cosine = (cx * cz).sum(-1)
            ratio = (nz / nx).log().squeeze(-1)
            h = x.shape[-1]**0.5
            feats.extend([cosine.mean(1), cosine.std(1, unbiased=False),
                          ratio.mean(1), ratio.std(1, unbiased=False),
                          capacity(x, h/nx, self.projection).float(),
                          capacity(z, h/nz, self.projection).float()])
            v = cz * nx
            if orthogonal and j == 0:
                v = v - x * cosine[..., None]
            directions.append(v)
        alpha = self.maximum * torch.sigmoid(self.net(torch.stack(feats, dim=-1)))
        return {d: directions[j] * alpha[:, j, None, None]
                for j, (d, _) in enumerate(routes)}, alpha


def propose(model, x, gate, K=16, orthogonal=True):
    """Differentiable recurrent proposal. No target is an input to the gate.

    The first pass of block b supplies the feature values for the replay of b.
    The second destination receives an additive change on top of the output
    already affected by the first write. Capacity changes compare pre/post
    states of the actual replay at each site. KV history is retained.
    """
    if K < 2 or x.shape[1] % K or x.shape[1] < 2*K:
        raise ValueError('Need at least two complete blocks of K >= 2')
    layers = get_layers(model)
    routes = PAIRS[len(layers)][1:3]
    assert routes[0][0] < routes[1][0]
    cache = DynamicCache()
    fresh, edits = {}, {}
    hooks, pred, gains, changes = [], [], [], []

    def make_hook(idx):
        def hook(layer, inputs, output):
            z = output[0] if isinstance(output, tuple) else output
            fresh[idx] = z[:, -K:].clone()
            if idx not in edits:
                return None
            before = z[:, :K]
            after = before + edits[idx]
            scale = before.shape[-1]**0.5 / norm(before)
            changes.append(capacity(after, scale, gate.projection)
                           - capacity(before, scale, gate.projection))
            patched = torch.cat((after, z[:, K:]), 1)
            return (patched,) + output[1:] if isinstance(output, tuple) else patched
        return hook

    try:
        for i in sorted({i for pair in routes for i in pair}):
            hooks.append(layers[i-1].register_forward_hook(make_hook(i)))
        for j in range(0, x.shape[1], K):
            if j:
                cache.crop(j-K)
            ids = x[:, max(j-K, 0):j+K]
            res = model.base_model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = res.past_key_values
            if j:
                pred.append(model.get_output_embeddings()(res.last_hidden_state[:, -K:]))
            if j+K < x.shape[1]:
                edits, alpha = gate(fresh, routes, orthogonal)
                gains.append(alpha)
    finally:
        for handle in hooks:
            handle.remove()
    return (torch.cat(pred, 1), torch.stack(gains, 1),
            torch.stack(changes, 1).reshape(len(x), -1, 2))


def objective(p, r, y, digit, delta_h, budgets=(.5, .1), eta=.5,
              weights=(1., 1., 1.)):
    """Teacher-forced CE plus capacity loss and missing probability masses.

    Training uses the relaxed, zero-debt floors. The two shortfalls are the
    total missing mass under the global floor and the missing mass under the
    digit floor on digit IDs. The inference filter recomputes the actual floors
    from the preceding observations, irrespective of how well training went.
    """
    ce = F.cross_entropy(r.flatten(0, 1), y.flatten())
    capacity_loss = (-delta_h).relu().mean()
    pp, rr = p.softmax(-1), r.softmax(-1)
    lo = torch.exp(-eta * p.new_tensor(budgets))
    global_loss = (lo[0]*pp - rr).relu().sum(-1).mean()
    digit_loss = (lo[1]*pp[..., digit] - rr[..., digit]).relu().sum(-1).mean()
    parts = (capacity_loss, global_loss, digit_loss)
    total = ce + sum(w*v for w, v in zip(weights, parts))
    return total, dict(ce=ce, capacity=capacity_loss, shortfall_all=global_loss,
                       shortfall_digit=digit_loss)


def demo(key='pythia', device='cpu', n_train=32, n_test=8, batch=2, epochs=1,
         lr=0.003, seed=22940, orthogonal=True, budgets=(.5, .1), eta=.5,
         weights=(1., 1., 1.), corpus='wiki'):
    """Fit the gate and return it, a batch log, and token-level test metrics."""
    if min(n_train, n_test, batch, epochs) < 1:
        raise ValueError('Counts must be positive')
    if len(weights) != 3 or min(weights) < 0 or min(budgets) < 0 or not 0 < eta <= 1:
        raise ValueError('Invalid penalties or budgets')
    model, tok, digit = load_model(key, device)
    train, _ = cases(tok, 'wiki', 'valid', 48+n_train)
    train = train[48:]
    torch.manual_seed(seed)
    gate = DualGate(model.config.hidden_size, seed=seed).to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=0.)
    log, frames = [], []
    for epoch in range(epochs):
        for j in range(0, n_train, batch):
            block = train[j:j+batch].to(device)
            x, y = block[:, :-1], block[:, 17:]
            optimizer.zero_grad(set_to_none=True)
            p = base(model, x).clone()
            r, gains, dh = propose(model, x, gate, orthogonal=orthogonal)
            loss, terms = objective(p, r, y, digit, dh, budgets, eta, weights)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
            assert all(w.grad is None for w in model.parameters())
            optimizer.step()
            log.append(dict(epoch=epoch+1, offset=48+j, size=len(x),
                            objective=loss.item(), grad_norm=grad.item(),
                            **{k: v.item() for k, v in terms.items()}))
            del p, r, gains, dh, loss, terms
    gate.eval()
    test, ids = cases(tok, corpus, 'test', n_test)
    with torch.inference_mode():
        for j in range(0, n_test, batch):
            block = test[j:j+batch].to(device)
            x, y = block[:, :-1], block[:, 17:]
            p = base(model, x)
            r, gains, dh = propose(model, x, gate, orthogonal=orthogonal)
            z = protected(p, r, y, digit, budgets, eta, check=(j == 0))
            lp = true_lp(p.double(), y)
            stats = dict(base=-lp, raw=lp-true_lp(r.double(), y), digit=digit[y].int(),
                         guarded=z[..., 0], retention=z[..., 1], debt=z[..., 2],
                         digit_debt=z[..., 3], guarded_acc=z[..., 4].int())
            for i, route in enumerate(['shallow', 'deep']):
                stats['gain_'+route] = gains[:, :, i].repeat_interleave(16, 1)
                stats['dH_'+route] = dh[:, :, i].repeat_interleave(16, 1)
            df = pd.DataFrame({k: v.cpu().numpy().reshape(-1) for k, v in stats.items()})
            df.insert(0, 'id', [sid for sid in ids[j:j+len(y)] for _ in range(32)])
            df.insert(1, 'pos', list(range(17, 49))*len(y))
            frames.append(df)
            del p, r, z
    return gate, pd.DataFrame(log), pd.concat(frames, ignore_index=True)
