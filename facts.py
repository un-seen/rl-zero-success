import json,glob,numpy as np
from lab import *
x=held_out()[0][:,2:8]; eq=x[:,2]==x[:,3]; print("matching prompts",eq.sum())
R=[json.load(open(f)) for f in glob.glob("runs2/*passfail_800.json")]
A=B=C=D=0
for r in sorted(R,key=lambda r:(r["dose"],r["seed"])):
    p0,p1=np.array(r["p0"]),np.array(r["p1"]); a,b=map(np.array,r["draws"]); z=a==0
    if p1.mean()>=.5: A+=z.sum();B+=(z&(p1>=.5)).sum();C+=(z&(b>0)).sum();D+=(z&(p1>=.85)).sum(); print("takeoff",r["seed"],r["dose"],"start %.4f"%p0.mean(),"end %.4f"%p1.mean(),"unsolved128",z.sum(),"of these now>=.5",(z&(p1>=.5)).sum(),"redraw",(z&(b>0)).sum(),"both draws 0:",((a+b)==0).sum())
    if abs(p1.mean()-.106)<.003: print("plateau",r["seed"],r["dose"],"start %.4f"%p0.mean(),"match %.4f other max %.2e | start match %.4f other %.2e"%(p1[eq].mean(),p1[~eq].max(),p0[eq].mean(),p0[~eq].mean()),"last400",[round(v,3) for v in r["log"]["p"][20::5]])
    d=p1.mean()-p0.mean()
    if (a+b).sum()>0 and d<.01: print("not improved",r["seed"],r["dose"],"%.5f->%.5f"%(p0.mean(),p1.mean()))
    if (a+b).sum()==0: print("zero",r["seed"],r["dose"],"seen",r["log"]["seen"][-1],r["unchanged"],"%.1e"%p1.mean())
print("takeoffs: unsolved",A,"now>=.5",B,">=.85",D,"redraw",C)
print(sorted((round(float(np.mean(r["p0"])),4),round(float(np.mean(r["p1"])),3)) for r in R if sum(map(sum,r["draws"]))>0))
