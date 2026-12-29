"""The main experiment, learning rate 1e-5, and the paired check. Skips any run whose file is already in runs2/.

    python run2.py 0 & python run2.py 1      the two halves
"""
import os, sys, json, time, numpy as np
os.nice(15)
import mlx.core as mx
mx.set_cache_limit(256*2**20)
os.makedirs("runs2",exist_ok=True)
from lab import *
DOSES=[0,4,7,10,14,20,28,40]; ev=held_out()
def base(seed):
    if not os.path.exists(f"weights/base-{seed}.safetensors"): save_base(seed,pretrain(seed,1500).weights())
def job(seed,dose,arm,steps,lr=1e-5):
    name=f"s{seed}_d{dose}_{arm}_{steps}"; out=f"runs2/{name}.json"
    if os.path.exists(out): return
    t=time.time(); w=load_base(seed)
    c=worked_examples(w,300,seed,dose,3e-5) if dose else worked_examples(w,0,seed,0)
    p0=c.exact(*ev); start=c.weights(); d={}
    if arm=="passfail" and steps==800:
        PR,Y=np.repeat(ev[0],16,0),np.repeat(ev[1],16,0)      # two independent draws of 128 attempts
        d["draws"]=[sum((c.sample(PR)==Y).all(1).reshape(-1,16).sum(1) for _ in range(8)).tolist() for _ in range(2)]
    kw=dict(passfail={},partial=dict(reward="partial"),warm=dict(warm=100),hints=dict(hints=True))[arm]
    r,log=rl(start,1000*seed+dose,steps,ev=ev,lr=lr,**kw); p1=r.exact(*ev); end=dict(tree_flatten(r.weights()))
    d.update(seed=seed,dose=dose,arm=arm,steps=steps,p0=p0.tolist(),p1=p1.tolist(),log=log,
             unchanged=bool(all((v==end[k]).all() for k,v in tree_flatten(start))),secs=time.time()-t)
    json.dump(d,open(out+".tmp","w")); os.replace(out+".tmp",out)
    print(f"{name} {p0.mean():.1e} -> {p1.mean():.3f} seen {log['seen'][-1]} {d['secs']:.0f}s",flush=True)
if __name__=="__main__":
    k=int(sys.argv[1])                      # two halves run side by side
    seeds=[6,8,10] if k==0 else [7,9]
    for s in seeds+([1,2,3] if k==0 else [4,5]): base(s)
    J=[(s,0,a,800) for s in range(6,11) for a in ("partial","warm","hints")]+[(s,d,"passfail",800) for d in DOSES for s in range(6,11)]
    J+=[(s,d,"passfail",150) for d in DOSES for s in range(1,6)]
    for j in J[k::2]:
        while not os.path.exists(f"weights/base-{j[0]}.safetensors"): time.sleep(3)
        job(*j)
    print("DONE",k,flush=True)
