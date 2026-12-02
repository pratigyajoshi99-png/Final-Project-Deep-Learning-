SMOGN placement. 'nested/before' = augmentation before the CV split (leaky); 'nested/inside' = augmentation of the inner training part only; 'paper/before' = augmentation before the split and early stopping on the reported fold.

| Dataset | Device | Variant | Ratio | Model | RMSE (orig. test) | PCC | SCC | RMSE incl. synthetic test |
|---|---|---|---|---|---|---|---|---|
| TR04 | mobile | nested/before | 3 | transformer | 0.3413 ± 0.0662 | 0.9363 ± 0.0119 | 0.8816 ± 0.0578 | 0.2949 |
| TR04 | mobile | nested/inside | 3 | transformer | 0.4519 ± 0.0565 | 0.8133 ± 0.1158 | 0.7463 ± 0.1264 | 0.4519 |
| TR04 | mobile | nested/none | 1 | transformer | 0.5029 ± 0.1097 | 0.7916 ± 0.1667 | 0.7442 ± 0.1350 | 0.5029 |
