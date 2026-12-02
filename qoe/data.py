"""Data loading and encoding for the P.1203 open dataset.

Every processed video sequence (PVS) is turned into a per-second sequence of
tuples (Q, D, S) as in Section IV-B of Hamidi et al. (MedComNet 2025):

    Q  quality level of the frame shown in that second (Table I: 7, 6, 4, 2)
    D  1 if the second belongs to the initial loading delay, else 0
    S  1 if the second belongs to a stalling (rebuffering) event, else 0

The per-second timeline is rebuilt from the HRC event lists in
``test_configs/<DB>-config.yaml``. In those files an event is
``[representation_id, seconds]``, ``["buffering", seconds]`` (initial delay)
or ``["stall", seconds]`` (rebuffering). TR06 uses ``customPercent`` HRCs,
whose durations are fractions of the 180 s source.

Decisions the paper does not state are exposed as options (see README):
  * ``buffering_q`` / ``stall_q``: which Q value to put in seconds without
    playback (the paper only says "quality level of the video frame").
  * ``quality_map``: how representations of the validation databases (VL04,
    VL13), which use other bitrate ladders, are mapped onto the Q scale.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

TRAIN_DBS = ("TR04", "TR06")
VALIDATION_DBS = ("VL04", "VL13")
ALL_DBS = TRAIN_DBS + VALIDATION_DBS

# Table I of the paper: Q -> (bitrate kbps, height px)
PAPER_Q_LEVELS = {7: (10000, 1080), 6: (2500, 1080), 4: (500, 480), 2: (150, 240)}

FEATURES = ("Q", "D", "S")


# --------------------------------------------------------------------------
# Quality mapping
# --------------------------------------------------------------------------
def _q_from_representation(height: int, bitrate: float, method: str) -> float:
    """Map a (height, bitrate) representation onto the paper's Q scale."""
    qs = np.array(sorted(PAPER_Q_LEVELS))                       # 2, 4, 6, 7
    brs = np.array([PAPER_Q_LEVELS[q][0] for q in qs], float)
    hs = np.array([PAPER_Q_LEVELS[q][1] for q in qs], float)
    if method == "nearest":
        d = np.abs(np.log2(bitrate / brs)) + np.abs(np.log2(height / hs))
        return float(qs[int(np.argmin(d))])
    if method == "interp":
        # piecewise-linear in log-bitrate between the Table I anchors
        return float(np.interp(np.log(bitrate), np.log(brs), qs))
    raise ValueError(f"unknown quality_map {method!r}")


def build_quality_map(config: dict, method: str = "nearest") -> dict[str, float]:
    qmap = {}
    for height, v_bitrate, rep_id, _a_bitrate in config["audioVisualQualityLevels"]:
        m = re.fullmatch(r"Q(\d)", str(rep_id))
        if m and int(m.group(1)) in PAPER_Q_LEVELS:
            qmap[rep_id] = float(m.group(1))        # TR04/TR06: use the label as is
        else:
            qmap[rep_id] = _q_from_representation(height, v_bitrate, method)
    return qmap


# --------------------------------------------------------------------------
# Per-second sequences
# --------------------------------------------------------------------------
def hrc_to_sequence(events, video_duration, qmap, hrc_type="customSeconds",
                    buffering_q="zero", stall_q="prev") -> np.ndarray:
    """Expand an HRC event list into an (n_seconds, 3) array of (Q, D, S)."""
    expanded = []  # (kind, q, n_seconds)
    for name, dur in events:
        if hrc_type == "customPercent":
            dur = dur * video_duration
        n = int(round(dur))
        if name == "buffering":
            expanded.append(("D", None, n))
        elif name == "stall":
            expanded.append(("S", None, n))
        else:
            expanded.append(("P", qmap[name], n))

    rows = []
    last_q = None
    for i, (kind, q, n) in enumerate(expanded):
        if kind == "P":
            rows += [(q, 0.0, 0.0)] * n
            last_q = q
            continue
        nxt = next((e[1] for e in expanded[i + 1:] if e[0] == "P"), 0.0)
        if kind == "D":
            qv = {"zero": 0.0, "next": nxt}[buffering_q]
            rows += [(qv, 1.0, 0.0)] * n
        else:
            prev = last_q if last_q is not None else nxt
            qv = {"zero": 0.0, "prev": prev, "next": nxt}[stall_q]
            rows += [(qv, 0.0, 1.0)] * n
    return np.asarray(rows, dtype=np.float32)


def parse_pvs_id(pvs_id: str):
    db, src, hrc = pvs_id.split("_")
    return db, src, hrc


def load_pvs_table(data_dir: str, dbs=ALL_DBS, quality_map="nearest",
                   buffering_q="zero", stall_q="prev") -> pd.DataFrame:
    """One row per PVS: ids, (Q,D,S) sequence and MOS for PC / mobile."""
    mos_path = os.path.join(data_dir, "subjective_scores", "mos.csv")
    if not os.path.exists(mos_path):
        mos_path = os.path.join(data_dir, "mos.csv")
    mos = pd.read_csv(mos_path)
    mos = mos.pivot_table(index="pvs_id", columns="context", values="mos")

    rows = []
    for db in dbs:
        cfg_path = os.path.join(data_dir, "test_configs", f"{db}-config.yaml")
        with open(cfg_path) as fh:
            cfg = yaml.safe_load(fh)
        qmap = build_quality_map(cfg, quality_map)
        dur = cfg["defaultVideoDurationInSec"]
        for pvs_id in sorted(i for i in mos.index if i.startswith(db + "_")):
            _, src, hrc = parse_pvs_id(pvs_id)
            h = cfg["hrcList"][hrc]
            seq = hrc_to_sequence(h["eventList"], dur, qmap, h.get("type", "customSeconds"),
                                  buffering_q, stall_q)
            rows.append(dict(
                pvs_id=pvs_id, db=db, src=src, hrc=f"{db}_{hrc}", seq=seq, length=len(seq),
                mos_pc=mos.loc[pvs_id].get("pc", np.nan),
                mos_mobile=mos.loc[pvs_id].get("mobile", np.nan),
            ))
    return pd.DataFrame(rows)


def pad_sequences(seqs, pad_len: int) -> np.ndarray:
    """Zero-pad at the end (paper: tuples with Q = D = S = 0)."""
    out = np.zeros((len(seqs), pad_len, len(FEATURES)), dtype=np.float32)
    for i, s in enumerate(seqs):
        n = min(len(s), pad_len)
        out[i, :n] = s[:n]
    return out


# --------------------------------------------------------------------------
# Summary features for the linear baseline
# --------------------------------------------------------------------------
SUMMARY_FEATURES = (
    "length", "playback_s", "initial_delay_s", "n_stalls", "stall_s", "mean_stall_s",
    "mean_q", "std_q", "min_q", "last_q", "n_switches", "switch_magnitude", "frac_low_q",
)


def summary_features(X: np.ndarray) -> np.ndarray:
    """Hand-crafted session features from padded (N, L, 3) sequences.

    Works on synthetic (SMOGN-interpolated) sequences too: D and S are
    thresholded at 0.5 and padding is any all-~zero tuple.
    """
    feats = []
    for s in X:
        valid = np.abs(s).sum(1) > 1e-6
        s = s[valid]
        q, d, st = s[:, 0], s[:, 1] > 0.5, s[:, 2] > 0.5
        play = ~d & ~st
        qp = q[play] if play.any() else np.array([0.0])
        runs = np.diff(np.concatenate([[0], st.astype(int), [0]]))
        n_stalls = int((runs == 1).sum())
        dq = np.abs(np.diff(qp)) if len(qp) > 1 else np.array([0.0])
        feats.append([
            len(s), play.sum(), d.sum(), n_stalls, st.sum(),
            st.sum() / n_stalls if n_stalls else 0.0,
            qp.mean(), qp.std(), qp.min(), qp[-1],
            int((dq > 0.5).sum()), dq.sum(), float((qp <= 2.5).mean()),
        ])
    return np.asarray(feats, dtype=np.float32)


# --------------------------------------------------------------------------
# Datasets for experiments
# --------------------------------------------------------------------------
@dataclass
class Dataset:
    X: np.ndarray            # (N, L, 3) padded sequences
    y: np.ndarray            # training target (MOS of the training device)
    y_eval: np.ndarray       # evaluation target (differs only for cross-device)
    meta: pd.DataFrame       # pvs_id, db, hrc, context_train, context_eval, group, synthetic
    name: str = ""
    extra: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.y)

    def subset(self, idx):
        idx = np.asarray(idx)
        return Dataset(self.X[idx], self.y[idx], self.y_eval[idx],
                       self.meta.iloc[idx].reset_index(drop=True), self.name, self.extra)

    @property
    def X_summary(self):
        if "X_summary" not in self.extra or len(self.extra["X_summary"]) != len(self):
            self.extra = dict(self.extra, X_summary=summary_features(self.X))
        return self.extra["X_summary"]


def make_dataset(pvs: pd.DataFrame, dbs, train_device: str, eval_device: str | None = None,
                 pad_len: int | None = None) -> Dataset:
    """Build a Dataset.

    train_device / eval_device in {"pc", "mobile", "both"}. "both" stacks the
    PC and the mobile rating of each PVS as two samples (paper: "PC + Mobile").
    If eval_device differs from train_device (cross-device), each sample is
    trained on the MOS of one device and evaluated on the MOS of the other.
    """
    eval_device = eval_device or train_device
    df = pvs[pvs.db.isin(dbs)].reset_index(drop=True)
    pad_len = pad_len or int(df.length.max())

    rows = []
    if train_device == "both":
        assert eval_device == "both", "cross-device needs a single device"
        for ctx in ("pc", "mobile"):
            sub = df[df[f"mos_{ctx}"].notna()]
            for _, r in sub.iterrows():
                rows.append((r, r[f"mos_{ctx}"], r[f"mos_{ctx}"], ctx, ctx))
    else:
        sub = df[df[f"mos_{train_device}"].notna() & df[f"mos_{eval_device}"].notna()]
        for _, r in sub.iterrows():
            rows.append((r, r[f"mos_{train_device}"], r[f"mos_{eval_device}"],
                         train_device, eval_device))

    X = pad_sequences([r[0].seq for r in rows], pad_len)
    meta = pd.DataFrame(dict(
        pvs_id=[r[0].pvs_id for r in rows], db=[r[0].db for r in rows],
        hrc=[r[0].hrc for r in rows], src=[r[0].src for r in rows],
        context_train=[r[3] for r in rows], context_eval=[r[4] for r in rows],
        synthetic=False,
    ))
    name = f"{'+'.join(dbs)}|{train_device}->{eval_device}"
    return Dataset(X, np.array([r[1] for r in rows], np.float32),
                   np.array([r[2] for r in rows], np.float32), meta, name)


def describe(pvs: pd.DataFrame) -> pd.DataFrame:
    """Small exploration table per database."""
    out = []
    for db, g in pvs.groupby("db"):
        seqs = g.seq.tolist()
        out.append(dict(
            db=db, n_pvs=len(g), n_hrc=g.hrc.nunique(), n_src=g.src.nunique(),
            len_min=g.length.min(), len_max=g.length.max(),
            n_with_initial_delay=int(sum(s[:, 1].any() for s in seqs)),
            n_with_stalls=int(sum(s[:, 2].any() for s in seqs)),
            mos_pc_mean=g.mos_pc.mean(), mos_pc_std=g.mos_pc.std(), n_pc=g.mos_pc.notna().sum(),
            mos_mobile_mean=g.mos_mobile.mean(), mos_mobile_std=g.mos_mobile.std(),
            n_mobile=g.mos_mobile.notna().sum(),
        ))
    return pd.DataFrame(out)
