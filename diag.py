"""Post-hoc: why did pass/fail RL push models with real successes down to zero?
Variants change one thing each: learning rate; skipping the optimiser on no-signal steps; updating on successes only."""
import os, sys, json, time, numpy as np
os.nice(15)
import mlx.core as mx; mx.set_cache_limit(256*2**20)
from lab import *
ev=held_out()
def go(start,seed,steps,lr=1e-4,skip=False,pos=False,every=10):
    r=Runner(lr,seed,start); ps=[];seen=[];tot=0
    for t in range(steps+1):
        if t%every==0: ps.append(float(r.exact(*ev).mean())); seen.append(tot)
        if t==steps: break
        pr,y=make(digits(r.rng,32),*TARGET); PR,Y=np.repeat(pr,16,0),np.repeat(y,16,0)
        o=r.sample(PR); rew=(o==Y).all(1).astype(float).reshape(32,16); tot+=int((rew.sum(1)>0).sum())
        adv=(rew-rew.mean(1,keepdims=True)).reshape(-1)
        if pos: adv=np.maximum(adv,0)
        if skip and np.abs(adv).max()<1e-12: continue
        r.step(PR,o,np.repeat(adv[:,None],L,1))
    return ps,seen
V=dict(original={},skip=dict(skip=True),lr3e5=dict(lr=3e-5),lr1e5=dict(lr=1e-5),lr1e5_skip=dict(lr=1e-5,skip=True),successes_only=dict(pos=True))
if __name__=="__main__":
    for s,d in [(5,28),(1,20)]:
        w=worked_examples(load_base(s),300,s,d,3e-5).weights()
        for n,k in V.items():
            t=time.time(); p,q=go(w,1000*s+d,150,**k); print(s,d,f"{n:15}"," ".join("%.0e"%x for x in p),"seen",q[-1],f"{time.time()-t:.0f}s",flush=True)
