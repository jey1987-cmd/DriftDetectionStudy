# analysis_revision

Analysis code added during the revision of the manuscript. All scripts read exported Snowflake results from the folder named by the `DRIFT_DATA_DIR` environment variable (default `./data`):

| File in `DRIFT_DATA_DIR` | Content | Produced by |
|---|---|---|
| `--2.csv` | daily signal statistics for every arm and replicate: `arm, signal, day_index, statistic` | the signal views in `sql/drift_signals.sql` |
| `--1.csv` | stored classifier predictions for arms BASE and D: `arm, day_index, record_id, true_label, predicted_label_norm, correct` | the `predictions` table |
| `step3/predictions_B_C.csv` | the same columns for arms B and C | `exports_B_C.sql` |
| `flags_D.csv` | which arm D records were rephrased: `record_id, day_index, true_label, rephrased, adjacent_class` | `flags.py` (no Snowflake needed) |

| Script | Output (in `results/`) | Manuscript |
|---|---|---|
| `table4_shift.py` | `table4_shift.csv` | Table 4 |
| `detect2.py` | `calibration_empirical.json`, `detection_common_arl.csv` | Table 5; Methods "Evaluation method" |
| `s7a_acc2.py` | `s7a_200_per_day_all.json`, `accuracy_monitor_daily_all.csv` | Table 6: S7a rows and the full-sample accuracy monitor |
| `acc200.py` | `accuracy_monitor_200_per_day.json` | Table 6: accuracy monitor at 200 records per day |
| `arl.py` | `arl_simulation.json` | simulated in-control run lengths under a normal null |
| `control_limits.py` (after `arl.py`) | `control_limits.json` | offset of the stationary control, and its alarms under normal-null limits |

| `flags.py` | `flags_D.csv` (written where `--out` points) | rephrased share of arm D |
| `armD_accuracy_three_ways.py` (after `flags.py`) | `armD_accuracy_three_ways.csv` | Figure 5 data: daily accuracy over all records, the four affected classes and rephrased records only |

```bash
python flags.py .. --out "$DRIFT_DATA_DIR/flags_D.csv"
python armD_accuracy_three_ways.py
```

Stored results are included so the numbers can be compared without Snowflake access. Re-running the scripts needs the exports, except for `flags.py` and `arl.py`.

The scripts were run on the exported results with Python 3.13 on Windows 10 and the package versions pinned in `../requirements.txt`. `s7a_acc2.py` takes several minutes; the others take under a minute each.
