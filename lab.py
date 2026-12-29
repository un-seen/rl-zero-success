"""Small-transformer laboratory: does pass/fail RL need the model to succeed first?

Task: a prompt is two operations and six digits; the answer is six digits, and exactly one
answer is right. So the TRUE chance of a correct answer is computable (the product of the
probabilities of the six right digits) and does not have to be estimated by sampling.
"""
import os
import numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from functools import partial

L = 6
NONE, REV, ADD, SWAP, ROT, SEP = 10, 11, 12, 13, 14, 15
VOCAB, P, T = 16, 2 + L + 1, 2 + L + 1 + L - 1      # prompt length, model input length
TARGET = (REV, ADD)                                 # reverse, then add 3 to each digit
OPS = {NONE: lambda x: x, REV: lambda x: x[:, ::-1], ADD: lambda x: (x + 3) % 10,
       SWAP: lambda x: x[:, [1, 0, 3, 2, 5, 4]], ROT: lambda x: np.roll(x, -1, 1)}

def is_test(v):
    """A fixed pseudo-random 1 in 50 of the million possible prompts, kept for testing only."""
    return (v.astype(np.uint64) * np.uint64(2654435761) % np.uint64(2**32)) // np.uint64(64) % np.uint64(50) == 0

def digits(rng, n, held_out=False):
    out = np.empty(0, np.int64)
    while len(out) < n:
        v = rng.integers(0, 10**L, 2 * n + 50 if not held_out else 60 * n)
        out = np.concatenate([out, v[is_test(v) == held_out]])
    v = out[:n]
    return np.stack([v // 10**i % 10 for i in range(L)][::-1], 1)

def make(x, a, b):
    n = len(x); y = OPS[b](OPS[a](x))
    pr = np.concatenate([np.full((n, 1), a), np.full((n, 1), b), x, np.full((n, 1), SEP)], 1)
    return pr.astype(np.int32), y.astype(np.int32)

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h, s.n1, s.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.u, s.v = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def __call__(s, x):
        B, t, d = x.shape
        q, k, v = [z.reshape(B, t, s.h, -1).transpose(0, 2, 1, 3) for z in mx.split(s.qkv(s.n1(x)), 3, -1)]
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // s.h) ** -0.5, mask="causal")
        x = x + s.o(a.transpose(0, 2, 1, 3).reshape(B, t, d))
        return x + s.v(nn.gelu(s.u(s.n2(x))))

class GPT(nn.Module):
    def __init__(s, d=128, h=4, n=3):
        super().__init__()
        s.e, s.p = nn.Embedding(VOCAB, d), nn.Embedding(T, d)
        s.b, s.n, s.out = [Block(d, h) for _ in range(n)], nn.LayerNorm(d), nn.Linear(d, 10)
    def __call__(s, t):
        x = s.e(t) + s.p(mx.arange(t.shape[1]))
        for b in s.b: x = b(x)
        return s.out(s.n(x))

def answer_logp(m, pr, y):
    """log-probability of each answer digit, given the prompt and the digits before it"""
    lg = m(mx.concatenate([pr, y[:, :-1]], 1))[:, P - 1:]
    return mx.take_along_axis(nn.log_softmax(lg, -1), y[..., None], -1)[..., 0]

class Runner:
    def __init__(s, lr, seed, weights=None, clip=1.0):
        mx.random.seed(seed); s.rng = np.random.default_rng(seed); s.m = GPT()
        if weights is not None: s.m.update(tree_map(lambda a: mx.array(a), weights))
        s.opt = optim.Adam(lr); s.opt.init(s.m.trainable_parameters()); mx.eval(s.m.parameters(), s.opt.state)
        st = [s.m.state, s.opt.state, mx.random.state]
        def loss(pr, y, w): return -(answer_logp(s.m, pr, y) * w).sum() / pr.shape[0]
        vg = nn.value_and_grad(s.m, loss)
        @partial(mx.compile, inputs=st, outputs=st)
        def step(pr, y, w):
            l, g = vg(pr, y, w); g, _ = optim.clip_grad_norm(g, clip); s.opt.update(s.m, g); return l
        @partial(mx.compile, inputs=st, outputs=st)
        def sample(pr, forced, k):
            """k: per row, how many leading digits are supplied as a hint"""
            out = []
            for i in range(L):
                lg = s.m(mx.concatenate([pr] + out, 1))[:, -1]
                c = mx.random.categorical(lg)
                out.append(mx.where(i < k, forced[:, i], c)[:, None].astype(mx.int32))
            return mx.concatenate(out, 1)
        s._step, s._sample, s.st = step, sample, st
        s._lp = partial(mx.compile, inputs=st)(lambda pr, y: answer_logp(s.m, pr, y))
    def step(s, pr, y, w):
        l = s._step(mx.array(pr), mx.array(y), mx.array(w.astype(np.float32))); mx.eval(l, s.st); return float(l)
    def sample(s, pr, y=None, k=None):
        z = np.zeros((len(pr), L), np.int32)
        o = s._sample(mx.array(pr), mx.array(z if y is None else y), mx.array(np.zeros(len(pr), np.int32) if k is None else k))
        return np.array(o)
    def exact(s, pr, y):
        """true chance that one attempt is right, for each prompt"""
        return np.exp(np.array(s._lp(mx.array(pr), mx.array(y))).astype(np.float64).sum(1))
    def weights(s): return tree_map(lambda a: np.array(a), s.m.parameters())

def held_out(n=500):
    x = np.unique(digits(np.random.default_rng(12345), n * 2, True), axis=0)
    return make(np.random.default_rng(1).permutation(x)[:n], *TARGET)

def pretrain(seed, steps, batch=512, lr=1e-3):
    """Teach the single operations only. The two-operation target is never shown."""
    r = Runner(lr, seed); one = np.ones((batch, L))
    for i in range(steps):
        r.opt.learning_rate = lr * min(1, i / 100) * (1 - 0.95 * i / steps)
        parts = [make(digits(r.rng, batch // 8), *op) for op in
                 [(REV, NONE), (NONE, REV), (ADD, NONE), (NONE, ADD), (SWAP, NONE), (NONE, SWAP), (ROT, NONE), (NONE, ROT)]]
        r.step(np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts]), one)
    return r

def save_base(seed, weights):
    os.makedirs("weights", exist_ok=True); f = f"weights/base-{seed}.safetensors"
    mx.save_safetensors(f + ".tmp.safetensors", {k: mx.array(v) for k, v in tree_flatten(weights)}); os.replace(f + ".tmp.safetensors", f)

def load_base(seed):
    return tree_unflatten([(k, np.array(v)) for k, v in mx.load(f"weights/base-{seed}.safetensors").items()])

def worked_examples(weights, n, seed, steps, lr=1e-4, batch=64):
    """Supervised training on n worked examples of the target, mixed with the old operations."""
    r = Runner(lr, seed, weights)
    if n == 0: return r
    pr, y = make(digits(np.random.default_rng(7000 + seed), n), *TARGET)
    for _ in range(steps):
        i = r.rng.integers(0, n, batch // 2); a, b = [(REV, NONE), (NONE, ADD), (ADD, NONE), (NONE, REV)][r.rng.integers(4)]
        p2, y2 = make(digits(r.rng, batch // 2), a, b)
        r.step(np.concatenate([pr[i], p2]), np.concatenate([y[i], y2]), np.ones((batch, L)))
    return r

def rl(weights, seed, steps, reward="passfail", warm=0, groups=32, n=16, lr=1e-4, hints=False, every=20, ev=None):
    """GRPO without the variance division: weight = reward - mean reward of the prompt's group."""
    r = Runner(lr, seed, weights); ev = ev or held_out()
    log = dict(step=[], p=[], seen=[]); seen = 0
    for t in range(steps + 1):
        if t % every == 0:
            log["step"].append(t); log["p"].append(float(r.exact(*ev).mean())); log["seen"].append(seen)
        if t == steps: break
        pr, y = make(digits(r.rng, groups), *TARGET)
        k = np.zeros(groups, np.int32)
        if hints: k[: groups // 2] = r.rng.integers(1, L, groups // 2)
        PR, Y, K = np.repeat(pr, n, 0), np.repeat(y, n, 0), np.repeat(k, n)
        o = r.sample(PR, Y, K); ok = o == Y; full = ok.all(1).astype(float)
        rew = ok.mean(1) if (reward == "partial" or t < warm) else full
        seen += int((full.reshape(groups, n)[k == 0].sum(1) > 0).sum())
        adv = (rew.reshape(groups, n) - rew.reshape(groups, n).mean(1, keepdims=True)).reshape(-1)
        if np.abs(adv).max() > 1e-12: r.step(PR, o, adv[:, None] * (np.arange(L)[None] >= K[:, None]))
        else: r.step(PR, o, np.zeros((len(PR), L)))
    return r, log
