"""Recompute armD_accuracy_three_ways.csv from the Arm D predictions export and the rephrase flags.

Inputs : --1.csv (the predictions export; columns ARM, DAY_INDEX, RECORD_ID, TRUE_LABEL,
         PREDICTED_LABEL_NORM, CORRECT; see README) and flags_D.csv (flags.py).
Output : results/armD_accuracy_three_ways.csv
Usage  : DRIFT_DATA_DIR=../data python armD_accuracy_three_ways.py   (run from analysis_revision/)
"""
import os
import pandas as pd

D = os.environ.get("DRIFT_DATA_DIR", "./data")
pred_csv = os.path.join(D, "--1.csv")
flags_csv = os.path.join(D, "flags_D.csv")
out_csv = "results/armD_accuracy_three_ways.csv"
p = pd.read_csv(pred_csv)
p.columns = [c.lower() for c in p.columns]
p = p[p.arm == "D"]
f = pd.read_csv(flags_csv)
m = p.merge(f[["record_id", "rephrased", "adjacent_class"]], on="record_id", how="left", validate="one_to_one")
assert m.rephrased.notna().all(), "unmatched record ids"

rows = []
for day, g in m.groupby("day_index"):
    adj = g[g.adjacent_class == 1]
    reph = g[g.rephrased == 1]
    adj_nr = adj[adj.rephrased == 0]
    rows.append({
        "day": int(day),
        "n": len(g),
        "acc_all": g.correct.mean(),
        "acc_adjacent": adj.correct.mean() if len(adj) else float("nan"),
        "acc_rephrased": reph.correct.mean() if len(reph) else float("nan"),
        "share_rephrased": g.rephrased.mean(),
        "acc_adj_not_rephrased": adj_nr.correct.mean() if len(adj_nr) else float("nan"),
        "n_adj": len(adj),
    })
pd.DataFrame(rows).to_csv(out_csv, index=False)
print("wrote", out_csv, len(rows), "days")
