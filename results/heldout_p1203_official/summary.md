Held-out evaluation: trained on all of TR04+TR06 (inner split for early stopping), tested on VL04 / VL13, which the paper does not use. Both have PC ratings only. VL representations are mapped to the Q scale with `--quality-map nearest`.

| Train MOS | Test set | Model | RMSE | PCC | SCC | RMSE (seed ensemble) |
|---|---|---|---|---|---|---|
| pc | VL04+VL13-pc | linear | 0.6353 | 0.7469 | 0.7387 | 0.6353 |
| pc | VL04+VL13-pc | p1203 | 0.6389 | 0.7655 | 0.7509 | 0.6389 |
| pc | VL04-pc | linear | 0.5969 | 0.7675 | 0.7527 | 0.5969 |
| pc | VL04-pc | p1203 | 0.6539 | 0.7430 | 0.7346 | 0.6539 |
| pc | VL13-pc | linear | 0.7698 | 0.7175 | 0.6286 | 0.7698 |
| pc | VL13-pc | p1203 | 0.5747 | 0.8680 | 0.8250 | 0.5747 |
