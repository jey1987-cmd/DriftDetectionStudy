# Table 4: standardized shift of each signal after day 75 (days 75-89), in reference-window
# standard deviations. Averaged within each arm over its series; SD across series.
import sys; sys.path.insert(0,'.')
from common import *
import warnings; warnings.filterwarnings("ignore")
S=series(load_signals()); arms=ARMS(S)
SIGS=["S1","S3","S4","S5","S6"]          # S2 is constant in the reference window on D and BASE
def members(f): return [a for a in arms if fam(a)==f and a!="D_ext150" and (a,"S4") in S]
rows=[]
for sg in SIGS:
    for f in ["D","BASE","C","B"]:
        v=np.array([np.nanmean(zscore(S[(a,sg)])[75:90]) for a in members(f)])
        assert len(v)==11
        rows.append(dict(signal=sg,arm=f,n=len(v),mean_shift=round(float(v.mean()),4),sd_across_series=round(float(v.std(ddof=1)),4)))
df=pd.DataFrame(rows); df.to_csv("results/table4_shift.csv",index=False,lineterminator="\n")
t=df.assign(cell=df.apply(lambda r:f"{r.mean_shift:.2f} ({r.sd_across_series:.2f})",axis=1))
print(t.pivot(index="signal",columns="arm",values="cell")[["D","BASE","C","B"]].to_string())
