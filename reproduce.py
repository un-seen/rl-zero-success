"""Repeat one run of the main experiment from the published weights and set it beside ours.

    python reproduce.py 8 14             base model 8, 14 worked-example updates, pass/fail reward
    python reproduce.py 8 0 partial      the same base model, no worked examples, partial credit
"""
import json, sys, numpy as np
from lab import *

seed, updates = int(sys.argv[1]), int(sys.argv[2]); arm = sys.argv[3] if len(sys.argv) > 3 else "passfail"
ours = json.load(open(f"runs2/s{seed}_d{updates}_{arm}_800.json")); ev = held_out()
start = worked_examples(load_base(seed), 300 if updates else 0, seed, updates, 3e-5)
kw = dict(passfail={}, partial=dict(reward="partial"), warm=dict(warm=100), hints=dict(hints=True))[arm]
r, log = rl(start.weights(), 1000 * seed + updates, 800, ev=ev, lr=1e-5, **kw)
print(f"score before RL   published {np.mean(ours['p0']):.4g}   here {log['p'][0]:.4g}")
print(f"score after RL    published {np.mean(ours['p1']):.4g}   here {r.exact(*ev).mean():.4g}")
