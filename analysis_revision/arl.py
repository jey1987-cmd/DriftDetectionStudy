import numpy as np, json
from scipy.stats import norm
rng=np.random.default_rng(20261122)
NREF=20
# 1) ARL0 of the paper's rule (3 SD, two consecutive days) with reference estimated from 20 days, normal null.
#    Conditional on the reference estimate the exceedance prob is p; expected wait for 2 consecutive hits = (1+p)/p^2.
n=2_000_000
ref=rng.standard_normal((n,NREF)); m=ref.mean(1); sd=ref.std(1,ddof=1)
# test obs ~ N(0,1): threshold in null units = (m+3sd)
p=1-norm.cdf(m+3*sd)
arl_2of2=np.mean((1+p)/p**2)
arl_theory=(1+0.00134990)/0.00134990**2
arl_med=(1+np.median(p))/np.median(p)**2   # median over reference draws; the mean is dominated by extreme draws
print("2-of-2 at 3 SD: ARL0 known-parameter %.3g days; with 20-day reference estimate %.3g days (median-reference %.3g)"%(arl_theory,arl_2of2,arl_med))
# 2) simulation for 1-of-1, CUSUM(k=.5), EWMA(lam=.2): path-based, grids of thresholds, target ARL0
T=8000; reps=4000
def paths():
    ref=rng.standard_normal((reps,NREF)); m=ref.mean(1,keepdims=True); sd=ref.std(1,ddof=1,keepdims=True)
    X=rng.standard_normal((reps,T)); Z=(X-m)/sd
    return Z.astype(np.float32)
Z=paths()
def first_cross(P,thr):
    gt=P>thr; idx=gt.argmax(1).astype(np.float64); idx[~gt.any(1)]=T   # censored at T
    return idx+1
def arl(P,thr): 
    rl=first_cross(P,thr); return rl.mean(), (rl>=T).mean()
# build paths
S=np.zeros(reps,np.float32); C=np.empty_like(Z)
for t in range(T):
    S=np.maximum(0,S+Z[:,t]-0.5); C[:,t]=S
lam=0.2; E=np.empty_like(Z); e=np.zeros(reps,np.float32)
for t in range(T):
    e=lam*Z[:,t]+(1-lam)*e; E[:,t]=e
Ecs=E/np.sqrt(lam/(2-lam))   # in units of L
target=[370,500]
res={}
grids={"one_of_one":(Z,np.arange(1.8,6.01,0.05)),"cusum_k0.5":(C,np.arange(1.5,9.01,0.1)),"ewma_l0.2":(Ecs,np.arange(1.3,5.01,0.05))}
for name,(P,g) in grids.items():
    tab=[(float(x),)+arl(P,x) for x in g]
    res[name]=tab
out={}
for name,tab in res.items():
    for tg in target:
        best=min(tab,key=lambda r:abs(r[1]-tg))
        out[f"{name}@{tg}"]={"param":round(best[0],2),"arl":round(best[1],1),"censored_frac":round(best[2],4)}
print(json.dumps(out,indent=1))
with open("results/arl_simulation.json","w",newline="\n") as f:
    json.dump({"arl_2of2_est_mean":float(arl_2of2),"arl_2of2_est_median_reference":float(arl_med),"arl_2of2_known":arl_theory,"calib":out},f,indent=1)
