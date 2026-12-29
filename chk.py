from lab import *
x=digits(np.random.default_rng(0),200000,False); v=(x*10**np.arange(5,-1,-1)).sum(1); print("train has test prompts:",is_test(v).sum())
pr,y=held_out(); print(len(pr),"last digits", np.bincount(pr[:,7],minlength=10)); u=np.arange(10**6); print("test share",is_test(u).mean())
print(make(np.array([[1,2,3,4,5,6]]),*TARGET))
