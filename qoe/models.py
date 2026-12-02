"""Models: the paper's Transformer plus the baselines asked for in the review.

All models share one interface:

    model = make_model(name, cfg)
    model.fit(train_ds, val_ds, seed)   # val_ds is used for early stopping only
    pred = model.predict(test_ds)
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .data import Dataset


# --------------------------------------------------------------------------
# Hyper-parameters
# --------------------------------------------------------------------------
@dataclass
class TransformerConfig:
    # --- stated in the paper (Sec. IV-D, Fig. 2) ---
    n_blocks: int = 4              # "optimal number of stacked encoder blocks N ... 4"
    num_heads: int = 4             # "4 attention heads"
    head_size: int = 256           # "each of size 256"
    attn_dropout: float = 0.15
    ff_filters: int = 8            # "two Conv1D layers, each containing 8 filters, kernel size 1"
    ff_dropout: float = 0.15
    mlp_units: tuple = (512, 256, 128)
    mlp_dropout: float = 0.25      # "a final dropout layer with a dropping rate of 0.25"
    # --- NOT stated in the paper: our defaults, all exposed on the CLI ---
    l2: float = 1e-4               # "L2 kernel regularization" (factor not given)
    learning_rate: float = 1e-3    # Adam (lr not given; Keras default)
    batch_size: int = 16
    max_epochs: int = 300
    patience: int = 20             # paper: "converge in 40 epochs" with early stopping
    norm_position: str = "pre"     # Fig. 2 draws LayerNorm before MHA / Conv1D
    pooling: str = "channels_first"  # see README: Keras example the paper follows
    second_conv_filters: str = "input"  # "input" (needed for the residual) or "8" (+projection)
    mlp_dropout_each: bool = False  # dropout after every Dense instead of only the last


@dataclass
class RNNConfig:
    cell: str = "gru"              # gru | lstm
    units: int = 32
    dense_units: int = 16
    dropout: float = 0.2
    learning_rate: float = 1e-3
    batch_size: int = 16
    max_epochs: int = 300
    patience: int = 20


@dataclass
class ModelConfigs:
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    rnn: RNNConfig = field(default_factory=RNNConfig)
    p1203_scores: object = None    # DataFrame [pvs_id, context, O46]
    verbose: int = 0

    def to_dict(self):
        d = dict(transformer=asdict(self.transformer), rnn=asdict(self.rnn))
        return d


def _set_seed(seed):
    import keras
    keras.utils.set_random_seed(int(seed))


# --------------------------------------------------------------------------
# Transformer (Hamidi et al., Fig. 2)
# --------------------------------------------------------------------------
def build_transformer(seq_len: int, n_features: int, c: TransformerConfig):
    import keras
    from keras import layers, regularizers

    def encoder_block(x):
        # --- Multi-head attention module ---
        h = layers.LayerNormalization(epsilon=1e-6)(x) if c.norm_position == "pre" else x
        h = layers.MultiHeadAttention(num_heads=c.num_heads, key_dim=c.head_size,
                                      dropout=c.attn_dropout)(h, h)
        h = layers.Dropout(c.attn_dropout)(h)
        if c.norm_position == "post":
            h = layers.LayerNormalization(epsilon=1e-6)(h)
        x = layers.Add()([x, h])                       # skip connection
        # --- Feed-forward module ---
        h = layers.LayerNormalization(epsilon=1e-6)(x) if c.norm_position == "pre" else x
        h = layers.Conv1D(c.ff_filters, kernel_size=1, activation="relu")(h)
        h = layers.Dropout(c.ff_dropout)(h)
        if c.second_conv_filters == "input":
            h = layers.Conv1D(n_features, kernel_size=1)(h)
        else:  # literal reading "each containing 8 filters": project back for the residual
            h = layers.Conv1D(int(c.second_conv_filters), kernel_size=1)(h)
            h = layers.Dense(n_features)(h)
        if c.norm_position == "post":
            h = layers.LayerNormalization(epsilon=1e-6)(h)
        return layers.Add()([x, h])                    # skip connection

    inp = keras.Input(shape=(seq_len, n_features))
    x = inp
    for _ in range(c.n_blocks):
        x = encoder_block(x)
    x = layers.GlobalAveragePooling1D(data_format=c.pooling)(x)
    for u in c.mlp_units:
        x = layers.Dense(u, activation="relu", kernel_regularizer=regularizers.l2(c.l2))(x)
        if c.mlp_dropout_each:
            x = layers.Dropout(c.mlp_dropout)(x)
    if not c.mlp_dropout_each:
        x = layers.Dropout(c.mlp_dropout)(x)
    out = layers.Dense(1)(x)                           # regression head
    model = keras.Model(inp, out, name="qoe_transformer")
    model.compile(optimizer=keras.optimizers.Adam(c.learning_rate), loss="mse")
    return model


def build_rnn(seq_len: int, n_features: int, c: RNNConfig):
    import keras
    from keras import layers
    Cell = {"gru": layers.GRU, "lstm": layers.LSTM}[c.cell]
    inp = keras.Input(shape=(seq_len, n_features))
    x = layers.Masking(mask_value=0.0)(inp)            # ignore zero padding
    # use_cudnn=False: cuDNN only accepts masks that are pure right-padding
    x = Cell(c.units, use_cudnn=False)(x)
    x = layers.Dropout(c.dropout)(x)
    x = layers.Dense(c.dense_units, activation="relu")(x)
    out = layers.Dense(1)(x)
    model = keras.Model(inp, out, name=f"qoe_{c.cell}")
    model.compile(optimizer=keras.optimizers.Adam(c.learning_rate), loss="mse")
    return model


class KerasRegressor:
    def __init__(self, builder, cfg, verbose=0):
        self.builder, self.cfg, self.verbose = builder, cfg, verbose
        self.model, self.history, self.best_epoch = None, None, None

    def fit(self, train: Dataset, val: Dataset | None, seed: int):
        import keras
        _set_seed(seed)
        self.model = self.builder(train.X.shape[1], train.X.shape[2], self.cfg)
        # start the regression head at the mean MOS instead of 0 (init detail
        # not given in the paper; speeds up convergence, does not change the model)
        self.model.layers[-1].bias.assign(np.array([float(np.mean(train.y))], dtype="float32"))
        callbacks, val_data = [], None
        if val is not None and len(val):
            val_data = (val.X, val.y)
            callbacks.append(keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.cfg.patience, restore_best_weights=True))
        h = self.model.fit(train.X, train.y, validation_data=val_data,
                           epochs=self.cfg.max_epochs, batch_size=self.cfg.batch_size,
                           shuffle=True, callbacks=callbacks, verbose=self.verbose)
        self.history = h.history
        if "val_loss" in h.history:
            self.best_epoch = int(np.argmin(h.history["val_loss"])) + 1
        else:
            self.best_epoch = len(h.history["loss"])
        return self

    def predict(self, ds: Dataset):
        return self.model.predict(ds.X, verbose=0, batch_size=64).ravel()


# --------------------------------------------------------------------------
# Linear baseline on summary features
# --------------------------------------------------------------------------
class LinearSummary:
    """Ridge regression on stall / delay / quality / switch summary features."""

    def __init__(self):
        self.model, self.best_epoch = None, None

    def fit(self, train: Dataset, val: Dataset | None, seed: int):
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        X, y = train.X_summary, train.y
        if val is not None and len(val):        # no early stopping -> use all training data
            X, y = np.vstack([X, val.X_summary]), np.concatenate([y, val.y])
        self.model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
        self.model.fit(X, y)
        return self

    def predict(self, ds: Dataset):
        return self.model.predict(ds.X_summary)


# --------------------------------------------------------------------------
# ITU-T P.1203 (no training: looks up the reference software's O46)
# --------------------------------------------------------------------------
class P1203Lookup:
    def __init__(self, scores):
        if scores is None:
            raise ValueError("P.1203 scores missing: run `python run.py p1203` first "
                             "or pass --p1203-csv")
        self.table = {(r.pvs_id, r.context): r.O46 for r in scores.itertuples()}
        self.best_epoch = None

    def fit(self, train, val, seed):
        return self

    def predict(self, ds: Dataset):
        return np.array([self.table.get((p, c), np.nan) for p, c in
                         zip(ds.meta.pvs_id, ds.meta.context_eval)], dtype=float)


MODEL_NAMES = ("transformer", "gru", "lstm", "linear", "p1203")


def make_model(name: str, cfgs: ModelConfigs):
    if name == "transformer":
        return KerasRegressor(build_transformer, cfgs.transformer, cfgs.verbose)
    if name in ("gru", "lstm"):
        c = RNNConfig(**{**asdict(cfgs.rnn), "cell": name})
        return KerasRegressor(build_rnn, c, cfgs.verbose)
    if name == "linear":
        return LinearSummary()
    if name == "p1203":
        return P1203Lookup(cfgs.p1203_scores)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
