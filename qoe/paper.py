"""Table II of Hamidi et al. (MedComNet 2025): reference numbers (RMSE, PCC, SCC)."""
import pandas as pd

_ROWS = [
    # device, model, dataset, rmse, pcc, scc
    ("mobile", "p1203", "TR04", 0.3850, 0.9118, 0.8858),
    ("mobile", "p1203", "TR06", 0.3964, 0.9195, 0.8994),
    ("mobile", "p1203", "TR04+TR06", 0.3881, 0.9092, 0.8869),
    ("mobile", "transformer", "TR04", 0.3552, 0.9230, 0.8920),
    ("mobile", "transformer", "TR06", 0.2855, 0.9540, 0.9525),
    ("mobile", "transformer", "TR04+TR06", 0.3549, 0.9267, 0.9152),
    ("pc", "p1203", "TR04", 0.5257, 0.8783, 0.8235),
    ("pc", "p1203", "TR06", 0.3595, 0.9548, 0.9206),
    ("pc", "p1203", "TR04+TR06", 0.4867, 0.9014, 0.8654),
    ("pc", "transformer", "TR04", 0.3934, 0.9148, 0.8714),
    ("pc", "transformer", "TR06", 0.3031, 0.9589, 0.9377),
    ("pc", "transformer", "TR04+TR06", 0.3698, 0.9289, 0.9043),
    ("both", "p1203", "TR04", 0.4608, 0.8854, 0.8472),
    ("both", "p1203", "TR06", 0.3784, 0.9286, 0.8998),
    ("both", "p1203", "TR04+TR06", 0.4402, 0.8959, 0.8692),
    ("both", "transformer", "TR04", 0.3987, 0.9093, 0.8733),
    ("both", "transformer", "TR06", 0.3344, 0.9456, 0.9442),
    ("both", "transformer", "TR04+TR06", 0.3873, 0.9192, 0.8972),
    ("mobile->pc", "transformer", "TR06", 0.3426, 0.9536, 0.9541),
    ("mobile->pc", "transformer", "TR04", 0.4006, 0.9151, 0.8786),
    ("pc->mobile", "transformer", "TR06", 0.3608, 0.9566, 0.9634),
    ("pc->mobile", "transformer", "TR04", 0.4055, 0.9051, 0.8538),
]

# Note: Sec. V claims the P.1203 rows come from the full set of 30 P.NATS
# databases, but P.1203 mode 0 on exactly these TR04/TR06 PVSs reproduces them
# to ~1e-4 (see `python run.py p1203`), so they were computed on the same PVSs.
PAPER_TABLE2 = pd.DataFrame(_ROWS, columns=["device", "model", "dataset",
                                            "paper_rmse", "paper_pcc", "paper_scc"])
