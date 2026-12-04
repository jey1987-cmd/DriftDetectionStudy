# analysis_revision

Analysis code added during the revision of the manuscript. All scripts read exported Snowflake results from the folder named by the `DRIFT_DATA_DIR` environment variable (default `./data`):

| File in `DRIFT_DATA_DIR` | Content | Produced by |
|---|---|---|
| `--2.csv` | daily signal statistics for every arm and replicate: `arm, signal, day_index, statistic` | the signal views in `sql/drift_signals.sql` |
| `--1.csv` | stored classifier predictions for arms BASE and D: `arm, day_index, record_id, true_label, predicted_label_norm, correct` | the `predictions` table |
| `step3/predictions_B_C.csv` | the same columns for arms B and C | `exports_B_C.sql` |

| Script | Output (in `results/`) | Manuscript |
|---|---|---|
| `detect2.py` | `calibration_empirical.json`, `detection_common_arl.csv` | Tables 4, 5; Methods "Evaluation method" |
| `s7a_acc2.py` | `s7a_200_per_day_all.json`, `accuracy_monitor_daily_all.csv` | Table 6 |
| `arl.py` | printed run lengths | in-control run length of the fixed rule |

`results/armD_accuracy_three_ways.csv` holds the daily accuracy over all records, over the four affected classes and over rephrased records only (Figure 5). Stored results are included so the numbers can be checked without Snowflake access.

Status note: the scripts' file paths were made portable for this release; re-run them on your exports and compare with the stored results before relying on them.
