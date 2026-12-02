Held-out evaluation: trained on all of TR04+TR06 (inner split for early stopping), tested on VL04 / VL13, which the paper does not use. Both have PC ratings only. VL representations are mapped to the Q scale with `--quality-map nearest`.

| Train MOS | Test set | Model | RMSE | PCC | SCC | RMSE (seed ensemble) |
|---|---|---|---|---|---|---|
| pc | VL04+VL13-pc | linear | 0.6416 | 0.7324 | 0.7294 | 0.6416 |
| pc | VL04-pc | linear | 0.5774 | 0.7696 | 0.7675 | 0.5774 |
| pc | VL13-pc | linear | 0.8515 | 0.6403 | 0.6571 | 0.8515 |
