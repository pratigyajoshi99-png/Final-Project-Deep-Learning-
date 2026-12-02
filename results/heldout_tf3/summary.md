Held-out evaluation: trained on all of TR04+TR06 (inner split for early stopping), tested on VL04 / VL13, which the paper does not use. Both have PC ratings only. VL representations are mapped to the Q scale with `--quality-map nearest`.

| Train MOS | Test set | Model | RMSE | PCC | SCC | RMSE (seed ensemble) |
|---|---|---|---|---|---|---|
| pc | VL04+VL13-pc | transformer | 0.7487 ± 0.0533 | 0.6160 ± 0.0621 | 0.5839 ± 0.0940 | 0.7189 |
| pc | VL04-pc | transformer | 0.6756 ± 0.0614 | 0.6912 ± 0.0526 | 0.6750 ± 0.0828 | 0.6461 |
| pc | VL13-pc | transformer | 0.9877 ± 0.0340 | 0.3666 ± 0.0394 | 0.2405 ± 0.1630 | 0.9561 |
