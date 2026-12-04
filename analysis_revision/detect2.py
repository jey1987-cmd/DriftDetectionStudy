import sys; sys.path.insert(0,'.')
from common import *
import warnings, json; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
s=load_signals(); S=series(s); arms=ARMS(S)
SIGS=["S1","S3","S4","S5","S6"]          # S2 is degenerate (exactly 0 in the reference window on D and BASE)
def members(f): return [a for a in arms if fam(a)==f and a!="D_ext150" and (a,"S4") in S]
def expo(a,sg,rule,end=90):
    z=zscore(S[(a,sg)])[:end]; d=rule(z)
    return (d-34 if d is not None else end-35), d is not None
FAM={"one-day Shewhart (L)":lambda L:(lambda z:r_one(z,L)),
     "CUSUM k=0.5 (h)":lambda h:(lambda z:r_cusum(z,0.5,h)),
     "EWMA lam=0.2 (L)":lambda L:(lambda z:r_ewma(z,0.2,L))}
grid={"one-day Shewhart (L)":np.arange(2.0,6.01,0.05),"CUSUM k=0.5 (h)":np.arange(1.0,40.01,0.1),"EWMA lam=0.2 (L)":np.arange(1.0,5.01,0.05)}
base=members("BASE"); assert len(base)==11
def base_stats(rule):
    ex=0; al=0
    for a in base:
        for sg in SIGS:
            e,h=expo(a,sg,rule); ex+=e; al+=h
    return ex,al
calib={}
paper=lambda z:r_two_of_two(z,3.0)
ex,al=base_stats(paper); calib["paper: 3 SD, 2 consecutive days"]=dict(param=None,exposure=ex,alarms=al,arl0=ex/max(al,1),rule=paper)
for name,mk in FAM.items():
    for p in grid[name]:
        ex,al=base_stats(mk(p))
        if al<=5:
            calib[name]=dict(param=round(float(p),2),exposure=ex,alarms=al,arl0=ex/max(al,1),rule=mk(p)); break
print("Empirical in-control calibration on 11 stationary series x 5 signals (<=5 alarms in ~%d signal-days):"%ex)
for k,v in calib.items(): print(f"  {k}: param={v['param']} alarms={v['alarms']} exposure={v['exposure']} ARL0~{v['arl0']:.0f} days")
rows=[]
for f in ["D","C","B","BASE"]:
    for sg in SIGS:
        for k,v in calib.items():
            lags=[]; 
            for a in members(f):
                d=v["rule"](zscore(S[(a,sg)])[:90]); lags.append(None if d is None else d-35)
            hit=[l for l in lags if l is not None]
            rows.append(dict(arm=f,signal=sg,rule=k,param=v["param"],n=len(lags),detected=len(hit),median_lag=float(np.median(hit)) if hit else None,range=(f"{min(hit)}-{max(hit)}" if hit else "")))
df=pd.DataFrame(rows); df.to_csv("results/detection_common_arl.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_columns",20)
for f in ["D","C","B","BASE"]:
    print("\nArm",f,": series detected / 11 (median lag)")
    t=df[df.arm==f].copy(); t["cell"]=t.apply(lambda r:f"{r.detected}/11"+(f" (lag {r.median_lag:.0f})" if r.median_lag is not None else ""),axis=1)
    print(t.pivot(index="signal",columns="rule",values="cell")[list(calib)].to_string())
print("\nArm D, 150-day run (single series): first alarm lag")
for sg in SIGS:
    z=zscore(S[("D_ext150",sg)])
    print(sg,{k:(None if v["rule"](z) is None else v["rule"](z)-35) for k,v in calib.items()})
json.dump({k:{kk:vv for kk,vv in v.items() if kk!="rule"} for k,v in calib.items()},open("results/calibration_empirical.json","w"),indent=1,default=float)
