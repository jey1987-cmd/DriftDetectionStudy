import numpy as np, pandas as pd
import os
# Folder holding the exported Snowflake results (see README in this folder):
#   --2.csv               daily signal statistics, all arms and replicates (arm, signal, day_index, statistic)
#   --1.csv               stored predictions, arms BASE and D (arm, day_index, record_id, true_label, predicted_label_norm, correct)
#   step3/predictions_B_C.csv   same columns, arms B and C
R=os.path.join(os.environ.get("DRIFT_DATA_DIR","./data"),"")
def load_signals():
    s=pd.read_csv(R+"--2.csv"); s.columns=[c.lower() for c in s.columns]
    return s
def series(s):
    """dict (arm, signal) -> np.array indexed by day (nan where missing)"""
    out={}
    for (arm,sig),g in s.groupby(["arm","signal"]):
        n=int(g.day_index.max())+1
        a=np.full(n,np.nan); a[g.day_index.values]=g.statistic.values
        out[(arm,sig)]=a
    return out
def zscore(a):
    ref=a[15:35]; sd=ref.std(ddof=1)
    if sd==0:   # degenerate reference (S2 on Arm D is exactly 0): same behaviour as SQL threshold = mu
        return np.where(a>ref.mean(),np.inf,np.where(a<ref.mean(),-np.inf,0.0))
    return (a-ref.mean())/sd   # STDDEV in SQL = sample SD
ARMS=lambda S: sorted({a for a,_ in S})
def fam(arm): return arm.split("_s")[0] if "_s" in arm else arm
# rules: each takes z array (days 0..), returns first alarm day >=35 or None
def r_two_of_two(z,L=3.0):
    over=z>L
    for d in range(36,len(z)):
        if over[d] and over[d-1]: return d
    return None
def r_one(z,L):
    for d in range(35,len(z)):
        if z[d]>L: return d
    return None
def r_cusum(z,k,h):
    S=0.0
    for d in range(35,len(z)):
        S=max(0.0,S+z[d]-k)
        if S>h: return d
    return None
def r_ewma(z,lam,L):
    lim=L*np.sqrt(lam/(2-lam)); Z=0.0
    for d in range(35,len(z)):
        Z=lam*z[d]+(1-lam)*Z
        if Z>lim: return d
    return None
