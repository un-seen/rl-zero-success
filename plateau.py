import json,glob,numpy as np
from lab import *
ev=held_out(); x=ev[0][:,2:8]; R=[json.load(open(f)) for f in sorted(glob.glob("runs2/*_800.json"))]
for r in R:
    p=np.array(r["p1"]); m=p.mean()
    if .009<m<.97:
        hi=p>.5; best=max(((abs((x[:,i]==x[:,j]).astype(float)-hi).mean(),i,j) for i in range(6) for j in range(i)),key=lambda t:-t[0])
        print(r["seed"],r["dose"],r["arm"],"mean %.3f"%m,"share p>.9 %.3f"%(p>.9).mean(),"p<.1 %.3f"%(p<.1).mean(),"best rule digit%d==digit%d explains %.3f"%(best[1]+1,best[2]+1,1-best[0]), "distinct digits hi %.2f lo %.2f"%(np.mean([len(set(a)) for a in x[hi]]) if hi.any() else 0,np.mean([len(set(a)) for a in x[~hi]]) if (~hi).any() else 0))
z=[(np.array(r["draws"][0])==0) for r in R if r["arm"]=="passfail"]; b=[np.array(r["draws"][1])>0 for r in R if r["arm"]=="passfail"]
print("redraw pooled",sum((a&c).sum() for a,c in zip(z,b)),"/",sum(a.sum() for a in z))
for lo,hi in [(0,0),(4,14),(20,28)]:
    I=[(a,c) for r,a,c in zip([r for r in R if r["arm"]=="passfail"],z,b) if lo<=r["dose"]<=hi]; print(lo,hi,sum((a&c).sum() for a,c in I),sum(a.sum() for a,_ in I))
for r in R:
    if r["seed"]==7 and r["dose"]==0 and r["arm"]=="passfail": print(r["log"]["seen"])
from lab import Runner
rep=np.array([[d]*6 for d in range(10)]); q=make(rep,*TARGET)
for s in range(6,11): print("base",s,"same-digit prompts p:",np.round(Runner(1e-5,0,load_base(s)).exact(*q),3))
# what matters beyond the average: concentration of the starting successes
for r in R:
    if r["arm"]=="passfail" and r["dose"] and np.mean(r["p0"])>1e-3 and np.mean(r["p1"])<.2: p=np.array(r["p0"]); print("weak",r["seed"],r["dose"],"%.1e"%p.mean(),"top prompt share of successes %.2f"%(p.max()/p.sum()),"fell",np.mean(r["p1"])<p.mean())
