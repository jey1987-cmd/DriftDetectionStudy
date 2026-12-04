# Table 6, last row: the true-label accuracy monitor at 200 records per day.
# 300 random subsamples per arm (200 records on every day, drawn without replacement),
# fixed rule on a drop in accuracy, standardized on reference days 15-34.
import sys; sys.path.insert(0,'.')
from common import *
import warnings, json; warnings.filterwarnings("ignore")
P=pd.read_csv(R+"--1.csv"); P2=pd.read_csv(R+"step3/predictions_B_C.csv")
for x in (P,P2): x.columns=[c.lower() for c in x.columns]
P=pd.concat([P,P2],ignore_index=True)
P=P.sort_values(["arm","day_index","record_id"])   # draws do not depend on export row order
SEED=20261122; NS=300; N=200
rng=np.random.default_rng(SEED)
def lag(acc):
    a=np.full(90,np.nan); a[acc.index]=-acc.values
    d=r_two_of_two(np.nan_to_num(zscore(a),nan=0.0),3.0)
    return None if d is None else d-35
res={}
for arm in ["BASE","D","B","C"]:
    days={d:g.correct.to_numpy(float) for d,g in P[P.arm==arm].groupby("day_index")}
    assert days, "no predictions for arm "+arm
    lags=[lag(pd.Series({d:rng.choice(v,N,replace=False).mean() for d,v in days.items()})) for _ in range(NS)]
    hit=[l for l in lags if l is not None]
    res[arm]=dict(detected=len(hit),total=NS,median_lag=float(np.median(hit)) if hit else None,iqr=[float(np.percentile(hit,25)),float(np.percentile(hit,75))] if hit else None)
print("Accuracy monitor at %d records/day, fixed rule, %d random subsamples (seed %d):"%(N,NS,SEED)); print(json.dumps(res,indent=1))
with open("results/accuracy_monitor_200_per_day.json","w",newline="\n") as f: json.dump(res,f,indent=1)
