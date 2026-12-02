"""Run the ITU-T P.1203 reference software (mode 0) on the open dataset.

Install the reference implementation first (non-commercial research licence):

    pip install git+https://github.com/itu-p1203/itu-p1203.git

Three sources of P.1203 scores are supported:

``official``     The ``mode0/*-input.json`` files shipped with the dataset
                 (O21/O22 per second + stalling + device) are fed to
                 ``P1203Standalone``; the software runs the Pq integration.
``features``     Full mode-0 run from raw metadata: per-second video segments
                 are built from ``features/features_mode0.csv`` (segment
                 bitrate, coding resolution, frame rate) so that the software
                 also computes O22 itself; O21 comes from ``O21.csv`` and
                 stalling from the input JSON.
``precomputed``  ``O46.csv`` from the dataset (mode 0) - no software needed;
                 useful as a cross-check of the two runs above.
"""
from __future__ import annotations

import glob
import json
import os
import re

import pandas as pd

FNAME_RE = re.compile(r"^\d+-(?P<pvs>[A-Z]{2}\d{2}_SRC\d+_HRC\d+)-(?P<ctx>pc|mobile)-input\.json$")


def _import_p1203():
    try:
        from itu_p1203 import P1203Standalone
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "itu_p1203 is not installed. Run:\n"
            "  pip install git+https://github.com/itu-p1203/itu-p1203.git") from e
    return P1203Standalone


def _input_files(data_dir):
    for path in sorted(glob.glob(os.path.join(data_dir, "mode0", "*-input.json"))):
        m = FNAME_RE.match(os.path.basename(path))
        if m:
            yield m.group("pvs"), m.group("ctx"), path


def run_official(data_dir: str) -> pd.DataFrame:
    P1203Standalone = _import_p1203()
    rows = []
    for pvs, ctx, path in _input_files(data_dir):
        with open(path) as fh:
            report = json.load(fh)
        res = P1203Standalone(report, quiet=True).calculate_complete()
        rows.append(dict(pvs_id=pvs, context=ctx, O46=float(res["O46"])))
    return pd.DataFrame(rows)


def build_mode0_report(pvs_id, ctx, features: pd.DataFrame, o21: pd.DataFrame, stalling):
    """Build a P.1203 mode-0 input report with one 1-s video segment per sample."""
    f = features[features.pvs_id == pvs_id].sort_values("sample_index")
    segments = [dict(
        bitrate=float(r.bitrate_kbps_segment_size), codec="h264", duration=1.0,
        fps=float(r.framerate), resolution=f"{int(r.coding_width)}x{int(r.coding_height)}",
        start=float(i),
    ) for i, r in enumerate(f.itertuples())]
    o21_list = o21[o21.pvs_id == pvs_id].sort_values("sample_index").O21.tolist()
    n = min(len(segments), len(o21_list)) if o21_list else len(segments)
    return {
        "I13": {"segments": segments[:n], "streamId": 1},
        "O21": o21_list[:n],
        "I23": {"stalling": stalling},
        "IGen": {"device": ctx, "displaySize": "1920x1080", "viewingDistance": "150cm"},
    }


def run_from_features(data_dir: str) -> pd.DataFrame:
    P1203Standalone = _import_p1203()
    features = pd.read_csv(os.path.join(data_dir, "features", "features_mode0.csv"))
    o21 = pd.read_csv(os.path.join(data_dir, "O21.csv"))
    rows = []
    for pvs, ctx, path in _input_files(data_dir):
        with open(path) as fh:
            stalling = json.load(fh)["I23"]["stalling"]
        report = build_mode0_report(pvs, ctx, features, o21, stalling)
        res = P1203Standalone(report, quiet=True).calculate_complete()
        rows.append(dict(pvs_id=pvs, context=ctx, O46=float(res["O46"])))
    return pd.DataFrame(rows)


def load_precomputed(data_dir: str, mode: int = 0) -> pd.DataFrame:
    o46 = pd.read_csv(os.path.join(data_dir, "O46.csv"))
    o46 = o46[o46["mode"] == mode]
    return o46[["pvs_id", "context", "O46"]].reset_index(drop=True)


def get_scores(data_dir: str, source: str) -> pd.DataFrame:
    return {"official": run_official, "features": run_from_features,
            "precomputed": load_precomputed}[source](data_dir)
