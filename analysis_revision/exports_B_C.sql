-- Read-only export for the remaining S7a / accuracy comparisons (Arms B and C).
USE SCHEMA DT_STUDY.DRIFT;
-- Save as predictions_B_C.csv  (about 150,000 rows per arm)
SELECT arm, day_index, record_id, true_label, predicted_label_norm,
       IFF(predicted_label_norm = true_label, 1, 0) AS correct
FROM predictions
WHERE arm IN ('B', 'C')
ORDER BY arm, day_index, record_id;
