import sys, time, os
from lab import *
ev=held_out()
if not os.path.exists("weights/base-900.safetensors"): save_base(900, pretrain(900,1500).weights())
w=load_base(900); t=time.time()
if sys.argv[1]=="dose":
    for n,lr in [(30,3e-5),(300,3e-5)]:
        for s in [5,10,15,20,30,45,60,90]:
            p=worked_examples(w,n,900,s,lr).exact(*ev); print(n,s,"mean %.2e median %.2e pass@256 %.3f"%(p.mean(),np.median(p),(1-(1-p)**256).mean()),flush=True)
else:
    a=sys.argv[1]; kw=dict(partial=dict(reward="partial"),warm=dict(warm=100),hints=dict(hints=True))[a]
    _,l=rl(w,900,300,ev=ev,every=50,**kw); print(a,["%.2e"%x for x in l["p"]],l["seen"],round(time.time()-t))
