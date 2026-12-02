Held-out evaluation: trained on all of TR04+TR06 (inner split for early stopping), tested on VL04 / VL13, which the paper does not use. Both have PC ratings only. VL representations are mapped to the Q scale with `--quality-map nearest`.

| Train MOS | Test set | Model | RMSE | PCC | SCC | RMSE (seed ensemble) |
|---|---|---|---|---|---|---|
| pc | VL04+VL13-pc | linear | 0.6353 | 0.7469 | 0.7387 | 0.6353 |
| pc | VL04+VL13-pc | p1203 | 0.6184 | 0.7850 | 0.7696 | 0.6184 |
| pc | VL04+VL13-pc | transformer | 0.7596 | 0.6081 | 0.5994 | 0.7596 |
| pc | VL04-pc | linear | 0.5969 | 0.7675 | 0.7527 | 0.5969 |
| pc | VL04-pc | p1203 | 0.6315 | 0.7645 | 0.7540 | 0.6315 |
| pc | VL04-pc | transformer | 0.6880 | 0.6699 | 0.6795 | 0.6880 |
| pc | VL13-pc | linear | 0.7698 | 0.7175 | 0.6286 | 0.7698 |
| pc | VL13-pc | p1203 | 0.5627 | 0.8768 | 0.8536 | 0.5627 |
| pc | VL13-pc | transformer | 0.9957 | 0.3250 | 0.0607 | 0.9957 |
