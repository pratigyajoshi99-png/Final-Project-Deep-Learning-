Mean ± std over folds × seeds. 'pooled' = out-of-fold predictions of a seed pooled, averaged over seeds.
Paper P.1203 rows come from 30 P.NATS databases, ours from the same PVSs as the other models.

| Device | Dataset | Model | RMSE (ours) | PCC (ours) | SCC (ours) | pooled RMSE | RMSE (paper) | PCC (paper) | SCC (paper) |
|---|---|---|---|---|---|---|---|---|---|
| mobile | TR04 | gru | 0.5151 ± 0.0834 | 0.7855 ± 0.0982 | 0.7683 ± 0.1097 | 0.5205 | – | – | – |
| mobile | TR04 | lstm | 0.5031 ± 0.0659 | 0.7924 ± 0.0977 | 0.7738 ± 0.1209 | 0.5065 | – | – | – |
| pc | TR04 | gru | 0.5309 ± 0.0667 | 0.8237 ± 0.0692 | 0.7943 ± 0.1025 | 0.5342 | – | – | – |
| pc | TR04 | lstm | 0.5522 ± 0.0691 | 0.7932 ± 0.1158 | 0.7524 ± 0.0968 | 0.5557 | – | – | – |
