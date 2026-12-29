"""Check dp/dt = sum pi^2 (r-p)^2 >= p^2 (1-p)^2 / m, and the chance that 16 attempts contain a success."""
import numpy as np
rng=np.random.default_rng(0); worst=9; err=0
for _ in range(20000):
    n=rng.integers(2,60); m=rng.integers(1,n); th=rng.normal(0,rng.uniform(.1,6),n); r=np.zeros(n); r[rng.permutation(n)[:m]]=1
    f=lambda t:(np.exp(t-t.max())/np.exp(t-t.max()).sum()*r).sum()
    pi=np.exp(th-th.max()); pi/=pi.sum(); p=pi@r; g=pi*(r-p); rate=(g**2).sum()
    if p*(1-p)>1e-6: worst=min(worst,rate/(p*p*(1-p)**2/m)); h=1e-5; err=max(err,abs((f(th+h*g)-f(th-h*g))/(2*h)-rate))
print("smallest rate/bound",worst,"max difference from numerical derivative",err)
for p in (.01,.001,0): print(p,"16 tries:",round(100*(1-(1-p)**16),2),"%")
print("3/256 =",3/256, " exact 95%:",1-.05**(1/256))
