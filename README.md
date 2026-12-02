# Reproducing a Transformer-Based QoE Estimator for Video Streaming (Track 1)

Polina Orhunova (sih56), Pratigya Joshi (pvk24)

Reproduction of: M. A. Hamidi et al., *"A Transformer-Based Modelling Approach for Robust QoE
Estimation in Video Streaming"*, MedComNet 2025, doi:10.1109/MedComNet65822.2025.11103557.
No public code exists, so everything here was written from the paper.

The code covers the proposal plus the four changes the professor asked for:

| Review comment | Where it is handled |
|---|---|
| 1. Fix the protocol: CV, early stopping on a separate inner split, mean + spread over folds and seeds | `qoe/evaluation.py` (`run_cv`): outer group k-fold, inner group split for early stopping, several seeds |
| 2. Test where SMOGN is applied (before the split vs. inside training folds) | `python run.py smogn-study` (`--smogn none/inside/before`, `--protocol paper`) |
| 3. Truly held-out test on the two unused validation databases | `python run.py heldout` (VL04, VL13) |
| 4. Baselines: run P.1203 yourselves, a linear model on summary features, a small LSTM/GRU | `python run.py p1203`, `--models linear gru lstm p1203` |

## Setup (Colab or local)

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
notebooks/colab.ipynb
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

## Licences

The dataset and the P.1203 software are for non-commercial research only. Please cite
Robitza et al., MMSys 2018, as requested in the dataset README.
