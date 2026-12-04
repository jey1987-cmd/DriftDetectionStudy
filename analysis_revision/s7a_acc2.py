import sys; sys.path.insert(0,'.')
from common import *
import warnings, json; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
P=pd.read_csv(R+"--1.csv"); P.columns=[c.lower() for c in P.columns]
P2=pd.read_csv(R+"step3/predictions_B_C.csv"); P2.columns=[c.lower() for c in P2.columns]
P=pd.concat([P,P2],ignore_index=True)
s=load_signals()
rng=np.random.default_rng(20261122)
def s7a_series(df,n=None,rng=None,ref_floor=1e-6):
    labs=sorted(df.predicted_label_norm.unique())
    out={}
    refdf=df[df.day_index.between(15,34)]
    if n: refdf=refdf.groupby("day_index",group_keys=False).apply(lambda g:g.sample(n,random_state=int(rng.integers(1e9))))
    p=refdf.predicted_label_norm.value_counts(normalize=True).reindex(labs).fillna(0).clip(lower=ref_floor)
    for d,g in df.groupby("day_index"):
        if n: g=g.sample(n,random_state=int(rng.integers(1e9)))
        obs=g.predicted_label_norm.value_counts().reindex(labs).fillna(0)
        exp=p*len(g); out[d]=float(((obs-exp)**2/exp).sum())
    return pd.Series(out)

ARMS_P=[a for a in ["BASE","D","B","C"] if (P.arm==a).any()]
stored={a:s[(s.arm==a)&(s.signal=="S7a")].set_index("day_index").statistic for a in ARMS_P}
full={a:s7a_series(P[P.arm==a]) for a in ARMS_P}
print("validation vs stored S7a (max abs diff):",{a:round((full[a]-stored[a]).abs().max(),4) for a in ARMS_P})
# S7a at 200 records/day: 300 random subsamples; paper's rule (3 SD from ref days 15-34, two consecutive days)
def paper_fire(ser):
    ref=ser.loc[15:34]; thr=ref.mean()+3*ref.std(ddof=1)
    over=(ser>thr).astype(int); 
    for d in range(36,90):
        if over.loc[d] and over.loc[d-1]: return d-35
    return None
NS=300; res={}
for a in ARMS_P:
    lags=[]
    df=P[P.arm==a]
    for i in range(NS):
        lags.append(paper_fire(s7a_series(df,n=200,rng=rng)))
    hit=[l for l in lags if l is not None]
    res[a]=dict(detected=len(hit),total=NS,median_lag=float(np.median(hit)) if hit else None,iqr=(float(np.percentile(hit,25)),float(np.percentile(hit,75))) if hit else None)
print("S7a at 200 records/day, paper rule, %d random subsamples:"%NS); print(json.dumps(res,indent=1))
print("S7a full (2000/day) paper rule:",{a:paper_fire(full[a]) for a in ARMS_P})
# true-label accuracy monitor (lower side), full 2000/day
acc={a:P[P.arm==a].groupby("day_index").correct.mean() for a in ARMS_P}
print("\nTrue-label accuracy monitor (alarm on drop). First alarm lag by rule:")
cal=json.load(open("results/calibration_empirical.json"))
def zlow(ser):
    a=np.full(90,np.nan); a[ser.index]=-ser.values
    return zscore(a)
for a in ARMS_P:
    z=zlow(acc[a]); z=np.nan_to_num(z,nan=0.0)
    out={"paper 3SDx2":r_two_of_two(z,3.0),"Shewhart1 L=4.05":r_one(z,4.05),"CUSUM k.5 h=12.7":r_cusum(z,0.5,12.7),"EWMA l.2 L=4.65":r_ewma(z,0.2,4.65)}
    print(a,{k:(None if v is None else v-35) for k,v in out.items()}, "acc z day69 %.1f"%z[69])
pd.DataFrame(acc).to_csv("results/accuracy_monitor_daily_all.csv")
json.dump(res,open("results/s7a_200_per_day_all.json","w"),indent=1)
