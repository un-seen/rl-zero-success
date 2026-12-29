import time, sys, numpy as np
from lab import *
ev=held_out(); t=time.time(); b=pretrain(900,1500); w=b.weights()
print("pretrain s",round(time.time()-t,1),"params",sum(v.size for _,v in tree_flatten(b.m.parameters())))
for op in [(REV,NONE),(NONE,ADD),(SWAP,NONE)]:
    print(op, b.exact(*make(digits(np.random.default_rng(5),300,True),*op)).mean().round(4))
p=b.exact(*ev); print("target zero-shot mean p",p.mean(),"max",p.max(),flush=True)
for n in [30,100,300,1000]:
    t=time.time(); r=worked_examples(w,n,900,150); p=r.exact(*ev); print("ex",n,"p",p.mean(),"med",np.median(p),"s",round(time.time()-t,1),flush=True)
t=time.time(); _,l=rl(w,900,60,ev=ev); print("rl60 s",round(time.time()-t,1),l["p"],l["seen"])
