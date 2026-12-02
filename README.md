
Reproduction of: M. A. Hamidi et al., *"A Transformer-Based Modelling Approach for Robust QoE
Estimation in Video Streaming"*, MedComNet 2025, doi:10.1109/MedComNet65822.2025.11103557.

```bash
git clone https://github.com/itu-p1203/open-dataset data/open-dataset
pip install -r requirements.txt
pip install git+https://github.com/itu-p1203/itu-p1203.git   # P.1203 reference software
```

Or open `notebooks/colab.ipynb`, which runs all of these steps for you. Use a GPU runtime: the Transformer's
attention over ~200-second sequences with 4×256-dim heads is slow on a CPU.

## Running in VS Code

1. Open the `qoe_transformer` folder in VS Code (File → Open Folder) and install the **Python** extension.
2. In the terminal (Ctrl+`):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   git clone https://github.com/itu-p1203/open-dataset data/open-dataset
   ```
3. Ctrl+Shift+P → **Python: Select Interpreter** → pick `.venv`.
4. **Run and Debug** (Ctrl+Shift+D) → choose a run from the dropdown → F5.
   Start with **Quick check** (about 30 s). The ready-made runs are in `.vscode/launch.json`.

The runs in `launch.json` use the dataset's precomputed P.1203 scores, so the P.1203 software is not needed.

## Running

```bash
python run.py explore                      # dataset statistics + plots
python run.py p1203 --source official      # P.1203 mode 0 on all PVSs (also: features, precomputed)
python run.py table2 --models transformer gru lstm linear p1203 --seeds 0 1 2 3 4
python run.py smogn-study --models transformer linear --seeds 0 1 2
python run.py heldout --models transformer gru linear p1203 --seeds 0 1 2 3 4
python run.py table2 --quick               # 1 seed, 2 folds, 3 epochs: checks the pipeline only
```

Every command writes to `results/<experiment>[_tag]/`:
`runs.csv` (one row per seed × fold × model), `predictions.csv` (out-of-fold predictions),
`summary.csv`, `summary.md` (Markdown table, the paper's numbers alongside for Table II), and
`config.json` (every option used).

Useful switches: `--group-by hrc` (stricter folds, see below), `--protocol paper`,
`--smogn none|inside|before`, `--smogn-ratio 2..10`, `--cross-protocol cv|full`,
`--pooling channels_first|channels_last`, `--norm-position pre|post`, `--tag NAME`.

## Code layout

```
run.py              CLI with every experiment
qoe/data.py         YAML HRC event lists -> per-second (Q, D, S) tuples, padding, summary features
qoe/smogn.py        SMOGN oversampling (SmoteR interpolation + Gaussian noise), uniform MOS targets
qoe/models.py       Transformer (Fig. 2), GRU/LSTM, ridge regression on summary features, P.1203 lookup
qoe/p1203.py        runs the ITU-T P.1203 reference software (mode 0)
qoe/evaluation.py   metrics, group k-fold, nested CV, SMOGN placement, held-out evaluation
qoe/paper.py        the paper's Table II, for comparison
notebooks/colab.ipynb                              runs the main pipeline in Colab
notebooks/alternative_pytorch_implementation.ipynb  our first, independent PyTorch version (not the main pipeline, see below)
results/            summaries of every run (summary.md, runs.csv, predictions.csv, config.json)
```

## Data

The dataset is the P.1203 open dataset (https://github.com/itu-p1203/open-dataset), with sequences
rebuilt from `test_configs/*-config.yaml`:

| DB | role | PVSs | HRCs | length (s) | ratings |
|---|---|---|---|---|---|
| TR04 | train (paper) | 60 | 20 | 60–84 | PC + mobile |
| TR06 | train (paper) | 22 | 11 | 180–204 | PC + mobile |
| VL04 | held-out test | 60 | 30 | 60–84 | PC only |
| VL13 | held-out test | 15 | 15 | 240–280 | PC only |

Encoding (paper Sec. IV-B): each second becomes `(Q, D, S)`. Q comes from Table I (7/6/4/2).
D = 1 during the initial delay (`buffering` events), and S = 1 during stalling (`stall` events). TR06's
`customPercent` HRCs are scaled to 180 s. We checked the rebuilt timelines against the stalling
input of the official P.1203 JSON files, and all 157 PVSs match.

**Important property of the data:** the input depends only on the HRC. In TR04, three different source
videos share each HRC, so they have *identical* input sequences but different MOS values. TR04 has
only 20 distinct inputs, and TR06 has 11. With random folds, the same input sequence can appear in both
training and test. `--group-by hrc` keeps HRCs together and measures generalisation to unseen streaming
conditions. Report both settings.

## Decisions the paper leaves open (our defaults, all switchable)

| Item | Paper | Our default | Option |
|---|---|---|---|
| Q during initial delay | not stated | 0 (no frame shown) | `--buffering-q zero/next` |
| Q during a stall | not stated | quality of the frozen frame | `--stall-q prev/zero/next` |
| Padding length | "longest sequence" | longest in the setting's data | `--pad-global` |
| LayerNorm position | Fig. 2: before MHA / Conv1D | pre-norm | `--norm-position` |
| 2nd Conv1D filters | "each containing 8 filters" | input dim (3), needed for the residual add | `--second-conv-filters 8` (adds a projection) |
| GlobalAveragePooling1D axis | "array of features for each data point" | `channels_first` (average over the 3 features, one value per time step), as in the Keras time-series Transformer example that Fig. 2 matches | `--pooling channels_last` |
| MLP dropout | "final dropout layer, 0.25" | one dropout after the 128 layer | `--mlp-dropout-each` |
| L2 factor / learning rate / batch size | not stated | 1e-4 / 1e-3 / 16 | `--l2 --lr --batch-size` |
| Early stopping | "converge in 40 epochs" | patience 20, restore best weights | `--patience --epochs` |
| SMOGN details | SMOGN, ×3 | uniform targets over 4 MOS bins, k = 5, oversampling only | `--smogn-ratio --smogn-bins --smogn-k` |
| "70/30 split" + "5-fold CV" | both mentioned | 5-fold outer CV, 20 % inner early-stopping split | `--folds --inner-frac` |
| VL quality ladders | not used | nearest Table I level in (log bitrate, log height) | `--quality-map nearest/interp` |
| Output bias init | not stated | mean training MOS | – |

Note on pooling: with `channels_last` and no positional encoding, the model is **permutation-invariant**:
MHA without positions plus pointwise Conv1D plus a temporal average ignores the order of the seconds.
Comparing the two `--pooling` settings is a cheap but informative ablation.

## Evaluation protocol

* **Outer CV:** 5 folds over groups (PVS or HRC), reshuffled per seed.
* **Inner split:** 20 % of the training groups for early stopping. The test fold is never used for any decision.
* **SMOGN:** by default only on the inner training part (`--smogn inside`).
* **Reporting:** mean ± std over fold × seed runs, plus the pooled out-of-fold RMSE/PCC/SCC per seed (averaged over seeds).
* **PC+Mobile:** each PVS contributes two samples (one per device rating), kept in the same fold.
* **Cross-device (`--cross-protocol cv`):** train on device A's MOS and test on device B's MOS of *held-out* PVSs.
  `full` copies the paper's apparent setup (train on all of A, test on all of B). There, the test inputs are the
  training inputs and only the labels change.
* **`--protocol paper`:** our best guess of the paper's procedure. SMOGN runs before the split, and early stopping
  uses the reported fold. It is included to quantify how optimistic that is.

## P.1203 baseline

`python run.py p1203 --source official` feeds the dataset's mode-0 input JSONs to `P1203Standalone`.
`--source features` builds the mode-0 input from `features_mode0.csv` (per-second bitrate,
resolution, frame rate), so the software also computes O.22 itself. `precomputed` reads `O46.csv`.
The command prints the difference to `O46.csv` as a sanity check.

Finding: P.1203 mode 0 on TR04/TR06 reproduces the paper's P.1203 rows almost exactly (e.g. PC TR04
RMSE 0.5258 vs. 0.5257 in the paper, mobile TR06 0.3965 vs. 0.3964). The paper's P.1203 numbers
were therefore computed on the same 82 PVSs, even though Sec. V says they come from all 30 P.NATS databases.

**Our run of the reference software** (itu-p1203 v1.12, mode 0; `results/p1203/p1203_metrics_official.csv`
and `..._features.csv`):

| Data | PC RMSE (PCC) official | PC RMSE features | Mobile RMSE (PCC) official | Mobile RMSE features |
|---|---|---|---|---|
| TR04 | 0.515 (0.88) | 0.514 | 0.393 (0.91) | 0.398 |
| TR06 | 0.379 (0.95) | 0.378 | 0.423 (0.91) | 0.388 |
| TR04+TR06 | 0.482 (0.90) | 0.481 | 0.401 (0.90) | 0.395 |
| VL04 | 0.654 (0.74) | 0.653 | – | – |
| VL13 | 0.575 (0.87) | 0.576 | – | – |

Compared with `O46.csv` (made with v1.4.1): mean |difference| 0.04 (official) and 0.13 (features). The current
software version gives slightly different scores, but the same metrics up to ±0.03 RMSE. The VL rows are a true
held-out result for P.1203. The TR rows are not, because TR04/TR06 were used when P.1203 was developed.

## Results (summary)

RMSE (mean ± std over folds × seeds); PCC in brackets. Paper, Table II: PC TR04 0.393, PC TR04+TR06 0.370,
mobile TR04 0.355. **Noise floor:** predicting each PVS's MOS by the mean MOS of the other PVSs with the same
HRC (identical input) gives RMSE 0.476 (PC) / 0.399 (mobile) on TR04+TR06. A model that only sees the
(Q, D, S) input cannot do better than this on average, and the paper's numbers are below it.

**0. Table II format** (main pipeline; folds by PVS; SMOGN inside; 3 seeds × 5 folds unless noted;
`results/table2*`)

| Data | Device | Transformer | Linear (ridge) | P.1203 (software) | Paper Transformer |
|---|---|---|---|---|---|
| TR04 | PC | 0.541 ± 0.088 | 0.550 ± 0.252 | 0.506 ± 0.099 | 0.393 |
| TR04 | mobile | 0.467 ± 0.080 | 0.502 ± 0.202 | 0.387 ± 0.069 | 0.355 |
| TR06 | PC | 0.573 ± 0.134 | 0.783 ± 1.260* | 0.364 ± 0.118 | 0.303 |
| TR06 | mobile | 0.441 ± 0.131 | 0.637 ± 0.983* | 0.405 ± 0.149 | 0.286 |
| TR04+TR06 | PC | 0.509 ± 0.092 (seed 0) | 0.485 ± 0.091 | 0.476 ± 0.078 | 0.370 |
| TR04+TR06 | mobile | – | 0.477 ± 0.105 | 0.398 ± 0.050 | 0.355 |

\* TR06 has only 22 PVSs (about 4 per test fold). One fold produces a very large linear-model error, so its
mean and std are not meaningful. The TR06 and TR04+TR06 Transformer rows were run with Keras on the PyTorch backend.
P.1203 is not trained, so its rows only show how its fixed predictions score on the same test folds.

**1. How folds are formed matters most** (main pipeline, Transformer, PC, SMOGN inside, honest early stopping)

| Data | Folds by PVS (identical inputs in train and test) | Folds by HRC (unseen conditions) |
|---|---|---|
| TR04 | 0.541 ± 0.088 (0.82), 3 seeds | – |
| TR04+TR06 | 0.509 ± 0.092 (0.86), seed 0 | 0.833 ± 0.190 (0.55), seed 0 |

With PVS folds, the model essentially recognises the HRC and returns the MOS of its twins, which lands
near the noise floor. With HRC folds it is worse than a linear model on 5 summary features (0.57).
(The TR04+TR06 rows: `results/table2_combined*`, run with Keras on the PyTorch backend. A rerun of the
TR04 row in that setup gives 0.558, which matches.)

**2. SMOGN placement and the paper's likely protocol**

| Setting | Main pipeline (TR04, mobile, PVS folds) | Alternative notebook (TR04+TR06, PC) |
|---|---|---|
| no SMOGN | 0.503 ± 0.110 | 0.799 (grouped) |
| SMOGN inside the training part | 0.452 ± 0.057 | 0.754 (grouped) / 0.696 (random) |
| SMOGN before the split | **0.341 ± 0.066** | 0.671 (grouped) |
| SMOGN before + early stopping on the test videos | – | **0.516 (grouped) / 0.602 (random)**; mobile 0.414 |

Both leaks make the model look clearly better. With them, our numbers approach the paper's.

**3. Baselines on TR04+TR06 (PC)**: linear model 0.57 (0.78–0.84); GRU 0.68–0.71; P.1203 mode 0
(reference software, `run.py p1203` and the alternative notebook) **0.48 (0.90)**. P.1203 was developed with TR04/TR06,
so this is not a held-out result for it.

**4. Held-out databases (trained on TR04+TR06, PC)**

| Model | VL04 (60 PVSs) | VL13 (15 PVSs, 240–280 s) |
|---|---|---|
| Transformer (main, 3 seeds) | 0.676 ± 0.061 | 0.988 ± 0.034 |
| Transformer (alternative, 10 models) | 0.771 ± 0.237 | 1.349 ± 0.321 |
| GRU (alternative) | 0.722 ± 0.109 | 0.977 ± 0.120 |
| Linear on summary features | 0.53–0.60 | 0.77–0.85 |
| P.1203 mode 0 (reference software run, both pipelines) | 0.618–0.654 | 0.557–0.575 |

The Transformer generalises worst. On VL13 it fails because its sequences are longer than anything in training:
with `channels_first` pooling every second has its own input weight, and seconds beyond ~204 were always zero
padding during training.

**Conclusion.** Under honest evaluation the reproduced Transformer does not reach the reported accuracy, and it
does not beat simple baselines on unseen conditions or unseen databases. Numbers like the paper's appear only
when identical inputs are shared between train and test, SMOGN is applied before the split, or the test fold is
used for early stopping. Two independent implementations agree on this.

## Licences

The dataset and the P.1203 software are for non-commercial research only. Please cite
Robitza et al., MMSys 2018, as requested in the dataset README.
