# Results, "Monitors at a common false-alarm rate": how far the standardized stationary control
# sits above zero, and how many alarms limits calibrated for a standard normal null produce on it.
# Run arl.py first (it writes results/arl_simulation.json).
import sys; sys.path.insert(0,'.')
from common import *
import warnings, json; warnings.filterwarnings("ignore")
S=series(load_signals()); arms=ARMS(S)
SIGS=["S1","S3","S4","S5","S6"]
base=[a for a in arms if fam(a)=="BASE" and (a,"S4") in S]; assert len(base)==11
offset={sg:round(float(np.mean([zscore(S[(a,sg)])[35:90].mean() for a in base])),4) for sg in SIGS}
cal=json.load(open("results/arl_simulation.json"))["calib"]
mk={"one_of_one":lambda p:(lambda z:r_one(z,p)),"cusum_k0.5":lambda p:(lambda z:r_cusum(z,0.5,p)),"ewma_l0.2":lambda p:(lambda z:r_ewma(z,0.2,p))}
ARL=500; expected=len(base)*len(SIGS)*55/ARL
rules={}
for name,make in mk.items():
    p=cal[f"{name}@{ARL}"]["param"]
    n=sum(make(p)(zscore(S[(a,sg)])[:90]) is not None for a in base for sg in SIGS)
    rules[name]=dict(param=p,alarms=int(n),series=len(base)*len(SIGS))
print("mean standardized shift of the control, days 35-89:",offset)
print("alarms on the control with normal-null limits (in-control run length %d; about %.0f expected):"%(ARL,expected))
for k,v in rules.items(): print(f"  {k}: limit {v['param']} -> {v['alarms']} alarms in {v['series']} series")
with open("results/control_limits.json","w",newline="\n") as f: json.dump(dict(offset=offset,expected_alarms=expected,rules=rules),f,indent=1)
