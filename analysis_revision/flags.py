"""Flag which Arm D records the generator rephrased, and check the regeneration against corpus/D.

Needs only the standard library and this repository (no Snowflake export).
Output : flags_D.csv (record_id, day_index, true_label, rephrased, adjacent_class); written only
         if every regenerated record matches the shipped corpus.
Usage  : python flags.py .. --out "$DRIFT_DATA_DIR/flags_D.csv"   (run from analysis_revision/)
"""
import argparse, csv, json, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("--out", default="flags_D.csv"); a = ap.parse_args()
repo = Path(a.repo); sys.path.insert(0, str(repo / "python"))
import generate_311_corpus as g
FLAGS = []
orig = g.Generator.template_label
def wrapped(self, label, day):
    r = orig(self, label, day); FLAGS.append((day, r != label)); return r
g.Generator.template_label = wrapped
recs = g.generate("D", "medium", seed=g.SEED)
assert len(recs) == len(FLAGS)
d = repo / "corpus" / "D"; bad = 0; n = 0
for day in range(g.DAYS):
    f = d / f"day_{day:03d}.jsonl"
    if not f.exists(): continue
    n += 1
    stored = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
    mine = recs[day*g.RECORDS_PER_DAY:(day+1)*g.RECORDS_PER_DAY]
    if len(stored) != len(mine): bad += 1; continue
    for s, m in zip(stored, mine):
        if (s["record_id"], s["text"], s["true_label"]) != (m.record_id, m.text, m.true_label): bad += 1
print("day files compared:", n, "mismatches:", bad)
by = {}
for r, (day, fl) in zip(recs, FLAGS):
    by.setdefault(day, []).append(int(fl))
pct = lambda d: 100*sum(by[d])/len(by[d])
print("days 35-89 mean %.2f | day 69 %.2f | day 75 %.2f | max %.2f (day %d)" % (
  sum(pct(d) for d in range(35,90))/55, pct(69), pct(75), max(pct(d) for d in range(35,90)), max(range(35,90), key=pct)))
if bad == 0:
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["record_id","day_index","true_label","rephrased","adjacent_class"])
        for r, (day, fl) in zip(recs, FLAGS): w.writerow([r.record_id, r.day_index, r.true_label, int(fl), int(r.true_label in g.ADJACENT)])
    print("wrote", a.out)
