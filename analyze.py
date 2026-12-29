import json, glob, sys, numpy as np
# usage: analyze.py [first|second]
SECOND=len(sys.argv)<2 or sys.argv[1]=="second"
DIR,ST,SEEDS,NAME=("runs2",800,range(6,11),"results2.json") if SECOND else ("runs",400,range(1,6),"results1.json")
R=[json.load(open(f)) for f in sorted(glob.glob(DIR+"/*.json"))]
key={(r["seed"],r["dose"],r["arm"],r["steps"]):r for r in R}
out=dict(runs=[]); m=lambda r,k:float(np.mean(r[k]))
def groups(p,steps=ST): return float(steps*32*np.mean(1-(1-np.array(p))**16))
main=[r for r in R if r["arm"]=="passfail" and r["steps"]==ST]
print("dose seed   p0       seen/128k  expected-groups  p1     took>=.5  unchanged")
floor_n=floor_k=0; ef=[]; 
for r in sorted(main,key=lambda r:(r["dose"],r["seed"])):
    a,b=map(np.array,r["draws"]); obs=int(a.sum()+b.sum()); z=a==0; p=np.array(r["p0"])
    r["obs"]=obs; w=(1-p)**128; exp=float((w*(1-w)).sum()/w.sum())
    rr=int((b[z]>0).sum()); g=groups(p)
    row=dict(seed=r["seed"],dose=r["dose"],p0=m(r,"p0"),p1=m(r,"p1"),obs=obs,groups=g,seen=r["log"]["seen"][-1],unchanged=r["unchanged"],zero128=int(z.sum()),resolved=rr,expfloor=exp,step=r["log"]["step"],curve=r["log"]["p"],
             pass256=float(np.mean(1-(1-p)**256)),n_true=float((p>1e-3).mean()),minp=float(p.min()),maxp=float(p.max()))
    out["runs"].append(row)
    print(f'{r["dose"]:4} {r["seed"]:3} {row["p0"]:9.1e} {obs:7} {g:10.2f}/{row["seen"]:<6} {row["p1"]:.4f} {row["p1"]>=.5!s:6} {r["unchanged"]}  zero128={row["zero128"]} resolved={rr} ({100*rr/max(1,z.sum()):.1f}% exp {100*exp:.1f}%)')
rows=out["runs"]; f=lambda s:len([x for x in rows if s(x)])
for name,c in [("observed zero",lambda x:x["obs"]==0),("some success",lambda x:x["obs"]>0)]:
    S=[x for x in rows if c(x)]; print(name,len(S),"improved",sum(x["p1"]-x["p0"]>=.01 for x in S),"took off",sum(x["p1"]>=.5 for x in S),"reliable",sum(x["p1"]>=.85 for x in S),"unchanged",sum(x["unchanged"] for x in S),"fell",sum(x["p1"]<x["p0"] for x in S))
for lo,hi in [(0,1),(1,10),(10,35),(35,100),(100,1e9)]:
    S=[x for x in rows if lo<=x["groups"]<hi]; print("expected groups",lo,hi,"runs",len(S),"took off",sum(x["p1"]>=.5 for x in S))
print("\nfixes at dose 0"); out["fixes"]={}
for a in ("passfail","partial","warm","hints"):
    L=[key.get((s,0,a,ST)) for s in SEEDS]; L=[x for x in L if x]; out["fixes"][a]=dict(final=[m(x,"p1") for x in L],curves=[x["log"]["p"] for x in L]); print(a,[f"{m(x,'p1'):.4g}" for x in L],"first step mean p>=.5:",[next((s for s,p in zip(x["log"]["step"],x["log"]["p"]) if p>=.5),None) for x in L])
print("\nlong reruns"); out["long"]=[]
for r in sorted((r for r in R if r["steps"]==1600),key=lambda r:(r["dose"],r["seed"])):
    s=key[(r["seed"],r["dose"],"passfail",ST)]; g=groups(r["p0"],1600)
    out["long"].append(dict(seed=r["seed"],dose=r["dose"],p0=m(r,"p0"),p400=m(s,"p1"),p1600=m(r,"p1"),groups=g,obs=s["obs"],unchanged=r["unchanged"],step=r["log"]["step"],curve=r["log"]["p"])); print(r["dose"],r["seed"],f'{m(r,"p0"):.1e} 400:{m(s,"p1"):.3f} 1600:{m(r,"p1"):.3f} exp groups {g:.1f} seen {r["log"]["seen"][-1]} obs {s["obs"]} unchanged {r["unchanged"]}')
if SECOND:
    print("\npaired: first run at 1e-4 (step 140) against 1e-5 (step 140), seeds 1-5"); out["paired"]=[]
    for r in sorted((r for r in R if r["steps"]==150),key=lambda r:(r["dose"],r["seed"])):
        a=json.load(open(f'runs/s{r["seed"]}_d{r["dose"]}_passfail_400.json')); hi=a["log"]["p"][7]; lo=r["log"]["p"][7]; p=m(r,"p0")
        obs=sum(map(sum,a["draws"])); out["paired"].append(dict(seed=r["seed"],dose=r["dose"],p0=p,hi=hi,lo=lo,obs=obs))
    P=[x for x in out["paired"] if x["obs"]>0]; print(len(P),"with a success; fell at 1e-4:",sum(x["hi"]<x["p0"] for x in P),"fell at 1e-5:",sum(x["lo"]<x["p0"] for x in P),"below a tenth of the start:",sum(x["hi"]<x["p0"]/10 for x in P),sum(x["lo"]<x["p0"]/10 for x in P))
json.dump(out,open(NAME,"w"))
