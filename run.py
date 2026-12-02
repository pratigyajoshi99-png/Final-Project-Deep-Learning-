#!/usr/bin/env python3
"""Reproduction of "A Transformer-Based Modelling Approach for Robust QoE
Estimation in Video Streaming" (Hamidi et al., MedComNet 2025) - Track 1.

Sub-commands
    explore       dataset statistics and plots
    p1203         run the ITU-T P.1203 reference software (mode 0)
    table2        reproduce Table II (devices x datasets + cross-device)
    smogn-study   SMOGN before vs inside the split (+ paper protocol, ratios)
    heldout       train on TR04+TR06, test on the unused VL04 / VL13 databases
    all           p1203 -> table2 -> smogn-study -> heldout

Examples
    python run.py explore --data-dir data/open-dataset
    python run.py p1203 --source official
    python run.py table2 --models transformer gru lstm linear p1203 --seeds 0 1 2
    python run.py smogn-study --seeds 0 1 2
    python run.py heldout --models transformer gru linear p1203
    python run.py table2 --quick            # smoke test (1 seed, 2 folds, 3 epochs)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

import numpy as np
import pandas as pd

from qoe import data as D
from qoe.evaluation import (fmt_pm, metrics, run_cross_device_full, run_cv, run_holdout,
                            summarize)
from qoe.models import MODEL_NAMES, ModelConfigs, RNNConfig, TransformerConfig
from qoe.paper import PAPER_TABLE2

DATASETS = {"TR04": ("TR04",), "TR06": ("TR06",), "TR04+TR06": ("TR04", "TR06")}
DEVICES = ("mobile", "pc", "both")
CROSS = (("mobile", "pc", "TR06"), ("mobile", "pc", "TR04"),
         ("pc", "mobile", "TR06"), ("pc", "mobile", "TR04"))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def build_cfgs(a) -> ModelConfigs:
    t = TransformerConfig(
        n_blocks=a.n_blocks, num_heads=a.num_heads, head_size=a.head_size,
        attn_dropout=a.attn_dropout, ff_filters=a.ff_filters, ff_dropout=a.ff_dropout,
        mlp_dropout=a.mlp_dropout, l2=a.l2, learning_rate=a.lr, batch_size=a.batch_size,
        max_epochs=a.epochs, patience=a.patience, norm_position=a.norm_position,
        pooling=a.pooling, second_conv_filters=a.second_conv_filters,
        mlp_dropout_each=a.mlp_dropout_each)
    r = RNNConfig(units=a.rnn_units, learning_rate=a.lr, batch_size=a.batch_size,
                  max_epochs=a.epochs, patience=a.patience)
    cfgs = ModelConfigs(transformer=t, rnn=r, verbose=a.verbose)
    if "p1203" in a.models:
        cfgs.p1203_scores = load_p1203(a)
    return cfgs


def load_p1203(a) -> pd.DataFrame:
    path = a.p1203_csv or os.path.join(a.out, "p1203", f"p1203_scores_{a.p1203_source}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    from qoe.p1203 import get_scores
    print(f"[p1203] computing scores (source={a.p1203_source}) ...")
    s = get_scores(a.data_dir, a.p1203_source)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    s.to_csv(path, index=False)
    return s


def load_pvs(a, dbs=D.ALL_DBS):
    return D.load_pvs_table(a.data_dir, dbs, quality_map=a.quality_map,
                            buffering_q=a.buffering_q, stall_q=a.stall_q)


def smogn_kwargs(a):
    return dict(ratio=a.smogn_ratio, n_bins=a.smogn_bins, k=a.smogn_k)


def outdir(a, name):
    d = os.path.join(a.out, name + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as fh:
        cfg = {k: v for k, v in vars(a).items() if k != "func"}
        cfg["model_configs"] = {"transformer": asdict(build_cfgs_no_p1203(a).transformer)}
        json.dump(cfg, fh, indent=2, default=str)
    return d


def build_cfgs_no_p1203(a):
    models = a.models
    a.models = [m for m in models if m != "p1203"]
    c = build_cfgs(a)
    a.models = models
    return c


def save(d, rows, oof, summary, md=None):
    rows.to_csv(os.path.join(d, "runs.csv"), index=False)
    if oof is not None and len(oof):
        oof.to_csv(os.path.join(d, "predictions.csv"), index=False)
    summary.to_csv(os.path.join(d, "summary.csv"), index=False)
    if md:
        with open(os.path.join(d, "summary.md"), "w") as fh:
            fh.write(md)
        print("\n" + md)
    print(f"[saved] {d}")


# --------------------------------------------------------------------------
# explore
# --------------------------------------------------------------------------
def cmd_explore(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = outdir(a, "explore")
    pvs = load_pvs(a)
    desc = D.describe(pvs)
    desc.to_csv(os.path.join(d, "databases.csv"), index=False)
    print(desc.to_string(index=False))

    # identical inputs: PVSs sharing an HRC
    keys = pvs.seq.apply(lambda s: s.tobytes())
    dup = pvs.assign(k=keys).groupby(["db", "k"]).pvs_id.count()
    print(f"\nUnique input sequences per DB (PVSs with the same HRC share inputs):")
    print(dup.groupby("db").size().rename("unique_inputs").to_string())

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    tr = pvs[pvs.db.isin(D.TRAIN_DBS)]
    bins = np.linspace(1, 5, 17)
    ax[0].hist([tr.mos_pc, tr.mos_mobile], bins=bins, label=["PC", "Mobile"])
    ax[0].set(title="MOS distribution TR04+TR06", xlabel="MOS", ylabel="#PVS")
    ax[0].legend()
    ax[1].scatter(tr.mos_pc, tr.mos_mobile, s=14)
    ax[1].plot([1, 5], [1, 5], "k--", lw=0.8)
    ax[1].set(title="PC vs mobile MOS", xlabel="MOS PC", ylabel="MOS mobile")
    for db, g in pvs.groupby("db"):
        ax[2].hist(g.length, bins=20, alpha=0.6, label=db)
    ax[2].set(title="Sequence length (s, incl. delay/stalls)", xlabel="seconds")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(d, "mos_and_lengths.png"), dpi=130)

    fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
    ex = pvs[pvs.db == "TR04"].drop_duplicates("hrc").head(4)
    for axx, (_, r) in zip(axes, ex.iterrows()):
        s = r.seq
        axx.step(range(len(s)), s[:, 0], where="post", label="Q")
        axx.fill_between(range(len(s)), 0, 7 * s[:, 1], step="post", alpha=0.3, label="D")
        axx.fill_between(range(len(s)), 0, 7 * s[:, 2], step="post", alpha=0.3, label="S")
        axx.set_title(f"{r.pvs_id}  MOS pc={r.mos_pc:.2f} mobile={r.mos_mobile:.2f}", fontsize=9)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("second")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "example_sequences.png"), dpi=130)
    print(f"[saved] {d}")


# --------------------------------------------------------------------------
# p1203
# --------------------------------------------------------------------------
def cmd_p1203(a):
    from qoe.p1203 import get_scores, load_precomputed
    d = os.path.join(a.out, "p1203")
    os.makedirs(d, exist_ok=True)
    s = get_scores(a.data_dir, a.source)
    s.to_csv(os.path.join(d, f"p1203_scores_{a.source}.csv"), index=False)
    if a.source != "precomputed":
        ref = load_precomputed(a.data_dir).rename(columns={"O46": "O46_dataset"})
        cmp_ = s.merge(ref, on=["pvs_id", "context"])
        diff = (cmp_.O46 - cmp_.O46_dataset).abs()
        print(f"[check] |O46 ours - O46.csv| mean={diff.mean():.4f} max={diff.max():.4f} "
              f"(n={len(cmp_)})")
    pvs = load_pvs(a)
    rows = []
    for db in D.ALL_DBS + ("TR04+TR06",):
        dbs = DATASETS.get(db, (db,))
        for ctx in ("pc", "mobile", "both"):
            sub = pvs[pvs.db.isin(dbs)]
            pairs = []
            for c in (("pc", "mobile") if ctx == "both" else (ctx,)):
                t = sub[sub[f"mos_{c}"].notna()][["pvs_id", f"mos_{c}"]].rename(
                    columns={f"mos_{c}": "mos"})
                t["context"] = c
                pairs.append(t)
            t = pd.concat(pairs).merge(s, on=["pvs_id", "context"])
            if len(t) >= 3:
                rows.append(dict(dataset=db, device=ctx, **metrics(t.mos, t.O46)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(d, f"p1203_metrics_{a.source}.csv"), index=False)
    print(res.round(4).to_string(index=False))


# --------------------------------------------------------------------------
# table2
# --------------------------------------------------------------------------
def table2_markdown(summary: pd.DataFrame) -> str:
    s = summary.copy()
    s["device_key"] = np.where(s.eval_device != s.train_device,
                               s.train_device + "->" + s.eval_device, s.train_device)
    s = s.merge(PAPER_TABLE2, left_on=["device_key", "model", "dataset"],
                right_on=["device", "model", "dataset"], how="left")
    lines = ["| Device | Dataset | Model | RMSE (ours) | PCC (ours) | SCC (ours) | "
             "pooled RMSE | RMSE (paper) | PCC (paper) | SCC (paper) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    order = {k: i for i, k in enumerate(["mobile", "pc", "both", "mobile->pc", "pc->mobile"])}
    s = s.sort_values(by=["device_key", "dataset", "model"],
                      key=lambda c: c.map(order) if c.name == "device_key" else c)
    for r in s.itertuples():
        pr = lambda v: "–" if pd.isna(v) else f"{v:.4f}"
        lines.append(f"| {r.device_key} | {r.dataset} | {r.model} | "
                     f"{fmt_pm(r.rmse_mean, r.rmse_std)} | {fmt_pm(r.pcc_mean, r.pcc_std)} | "
                     f"{fmt_pm(r.scc_mean, r.scc_std)} | {pr(getattr(r, 'pooled_rmse', np.nan))} | "
                     f"{pr(r.paper_rmse)} | {pr(r.paper_pcc)} | {pr(r.paper_scc)} |")
    return ("Mean ± std over folds × seeds. 'pooled' = out-of-fold predictions of a seed pooled, "
            "averaged over seeds.\nPaper P.1203 rows come from 30 P.NATS databases, ours from "
            "the same PVSs as the other models.\n\n" + "\n".join(lines) + "\n")


def cmd_table2(a):
    d = outdir(a, "table2")
    cfgs = build_cfgs(a)
    pvs = load_pvs(a)
    global_pad = int(pvs.length.max()) if a.pad_global else None
    all_rows, all_oof = [], []

    settings = [(dev, dev, ds) for dev in a.devices for ds in a.datasets]
    if not a.skip_cross:
        settings += [c for c in CROSS if c[2] in a.datasets]
    for tr_dev, ev_dev, dsname in settings:
        print(f"\n=== {dsname} | train={tr_dev} eval={ev_dev} ===")
        ds = D.make_dataset(pvs, DATASETS[dsname], tr_dev, ev_dev, pad_len=global_pad)
        setting = dict(dataset=dsname, train_device=tr_dev, eval_device=ev_dev)
        if tr_dev != ev_dev and a.cross_protocol == "full":
            rows, oof = run_cross_device_full(ds, a.models, cfgs, a.seeds, a.group_by,
                                              a.smogn, smogn_kwargs(a), a.inner_frac,
                                              setting)
        else:
            rows, oof = run_cv(ds, a.models, cfgs, a.seeds, a.folds, a.group_by, a.smogn,
                               smogn_kwargs(a), a.inner_frac, a.protocol, setting)
        all_rows.append(rows)
        all_oof.append(oof)
        # write partial results after every setting (long Colab runs)
        pd.concat(all_rows).to_csv(os.path.join(d, "runs.csv"), index=False)

    rows, oof = pd.concat(all_rows), pd.concat(all_oof)
    summary = summarize(rows, oof, ["dataset", "train_device", "eval_device", "model"])
    save(d, rows, oof, summary, table2_markdown(summary))


# --------------------------------------------------------------------------
# smogn-study
# --------------------------------------------------------------------------
def cmd_smogn(a):
    d = outdir(a, "smogn_study")
    cfgs = build_cfgs(a)
    pvs = load_pvs(a)
    variants = [("nested", m, r) for m in a.smogn_modes for r in
                (a.ratios if m != "none" else [1.0])]
    if a.include_paper_protocol:
        variants += [("paper", "before", r) for r in a.ratios]
    all_rows, all_oof = [], []
    for dev in a.devices:
        for dsname in a.datasets:
            ds0 = D.make_dataset(pvs, DATASETS[dsname], dev, dev)
            for protocol, mode, ratio in variants:
                print(f"\n=== {dsname} | {dev} | protocol={protocol} smogn={mode} ratio={ratio} ===")
                kw = dict(smogn_kwargs(a), ratio=ratio)
                setting = dict(dataset=dsname, device=dev, ratio=ratio, variant=f"{protocol}/{mode}")
                rows, oof = run_cv(ds0.subset(np.arange(len(ds0))), a.models, cfgs, a.seeds,
                                   a.folds, a.group_by, mode, kw, a.inner_frac, protocol, setting)
                all_rows.append(rows)
                all_oof.append(oof)
                pd.concat(all_rows).to_csv(os.path.join(d, "runs.csv"), index=False)
    rows, oof = pd.concat(all_rows), pd.concat(all_oof)
    summary = summarize(rows, oof, ["dataset", "device", "variant", "ratio", "model"])
    lines = ["| Dataset | Device | Variant | Ratio | Model | RMSE (orig. test) | PCC | SCC | "
             "RMSE incl. synthetic test |", "|---|---|---|---|---|---|---|---|---|"]
    for r in summary.itertuples():
        lines.append(f"| {r.dataset} | {r.device} | {r.variant} | {r.ratio:g} | {r.model} | "
                     f"{fmt_pm(r.rmse_mean, r.rmse_std)} | {fmt_pm(r.pcc_mean, r.pcc_std)} | "
                     f"{fmt_pm(r.scc_mean, r.scc_std)} | "
                     f"{getattr(r, 'rmse_all_mean', np.nan):.4f} |")
    md = ("SMOGN placement. 'nested/before' = augmentation before the CV split (leaky); "
          "'nested/inside' = augmentation of the inner training part only; 'paper/before' = "
          "augmentation before the split and early stopping on the reported fold.\n\n"
          + "\n".join(lines) + "\n")
    save(d, rows, oof, summary, md)


# --------------------------------------------------------------------------
# heldout
# --------------------------------------------------------------------------
def cmd_heldout(a):
    d = outdir(a, "heldout")
    cfgs = build_cfgs(a)
    pvs = load_pvs(a)
    pad = int(pvs.length.max())          # one length for train and test databases
    test_sets = {}
    for db in D.VALIDATION_DBS:
        for ctx in ("pc", "mobile"):
            if pvs[pvs.db == db][f"mos_{ctx}"].notna().sum() >= 3:
                test_sets[f"{db}-{ctx}"] = D.make_dataset(pvs, (db,), ctx, ctx, pad_len=pad)
    # also the union of both validation DBs
    test_sets["VL04+VL13-pc"] = D.make_dataset(pvs, D.VALIDATION_DBS, "pc", "pc", pad_len=pad)
    print("held-out test sets:", {k: len(v) for k, v in test_sets.items()})

    all_rows, all_pred = [], []
    for dev in a.devices:
        print(f"\n=== train TR04+TR06 on {dev} MOS ===")
        tr = D.make_dataset(pvs, D.TRAIN_DBS, dev, dev, pad_len=pad)
        rows, preds = run_holdout(tr, test_sets, a.models, cfgs, a.seeds, a.group_by, a.smogn,
                                  smogn_kwargs(a), a.inner_frac, dict(train_device=dev))
        all_rows.append(rows)
        all_pred.append(preds)
    rows, preds = pd.concat(all_rows), pd.concat(all_pred)

    summary = summarize(rows, None, ["train_device", "test_set", "model"])
    # seed-ensemble (average prediction over seeds)
    ens = []
    for k, g in preds.groupby(["train_device", "test_set", "model"]):
        m = g.groupby("pvs_id").agg(y=("y", "first"), pred=("pred", "mean"))
        ens.append(dict(zip(["train_device", "test_set", "model"], k),
                        **{f"ens_{kk}": v for kk, v in metrics(m.y, m.pred).items()}))
    summary = summary.merge(pd.DataFrame(ens), on=["train_device", "test_set", "model"])
    lines = ["| Train MOS | Test set | Model | RMSE | PCC | SCC | RMSE (seed ensemble) |",
             "|---|---|---|---|---|---|---|"]
    for r in summary.itertuples():
        lines.append(f"| {r.train_device} | {r.test_set} | {r.model} | "
                     f"{fmt_pm(r.rmse_mean, r.rmse_std)} | {fmt_pm(r.pcc_mean, r.pcc_std)} | "
                     f"{fmt_pm(r.scc_mean, r.scc_std)} | {r.ens_rmse:.4f} |")
    md = ("Held-out evaluation: trained on all of TR04+TR06 (inner split for early stopping), "
          "tested on VL04 / VL13, which the paper does not use. Both have PC ratings only. "
          "VL representations are mapped to the Q scale with "
          f"`--quality-map {a.quality_map}`.\n\n" + "\n".join(lines) + "\n")
    save(d, rows, preds, summary, md)


def cmd_all(a):
    if "p1203" in a.models:
        a.source = a.p1203_source
        cmd_p1203(a)
    cmd_explore(a)
    cmd_table2(a)
    a.devices = [x for x in a.devices if x != "both"] or ["pc"]
    cmd_smogn(a)
    a.devices = ["pc", "mobile", "both"]
    cmd_heldout(a)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        g = sp.add_argument_group("data")
        g.add_argument("--data-dir", default="data/open-dataset",
                       help="clone of https://github.com/itu-p1203/open-dataset")
        g.add_argument("--out", default="results")
        g.add_argument("--tag", default="", help="suffix for the output folder")
        g.add_argument("--quality-map", choices=["nearest", "interp"], default="nearest",
                       help="mapping of VL04/VL13 representations to Q")
        g.add_argument("--buffering-q", choices=["zero", "next"], default="zero",
                       help="Q during initial delay seconds")
        g.add_argument("--stall-q", choices=["prev", "zero", "next"], default="prev",
                       help="Q during stalling seconds (frozen frame = prev)")
        g.add_argument("--pad-global", action="store_true",
                       help="pad every setting to the longest sequence of all DBs")
        g = sp.add_argument_group("protocol")
        g.add_argument("--models", nargs="+", default=["transformer"], choices=MODEL_NAMES)
        g.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
        g.add_argument("--folds", type=int, default=5)
        g.add_argument("--inner-frac", type=float, default=0.2,
                       help="share of training groups used for early stopping")
        g.add_argument("--group-by", choices=["pvs", "hrc"], default="pvs")
        g.add_argument("--protocol", choices=["nested", "paper"], default="nested")
        g.add_argument("--smogn", choices=["none", "inside", "before"], default="inside")
        g.add_argument("--smogn-ratio", type=float, default=3.0)
        g.add_argument("--smogn-bins", type=int, default=4)
        g.add_argument("--smogn-k", type=int, default=5)
        g.add_argument("--p1203-source", choices=["official", "features", "precomputed"],
                       default="official")
        g.add_argument("--p1203-csv", default=None)
        g = sp.add_argument_group("model (paper values are defaults where given)")
        g.add_argument("--n-blocks", type=int, default=4)
        g.add_argument("--num-heads", type=int, default=4)
        g.add_argument("--head-size", type=int, default=256)
        g.add_argument("--ff-filters", type=int, default=8)
        g.add_argument("--attn-dropout", type=float, default=0.15)
        g.add_argument("--ff-dropout", type=float, default=0.15)
        g.add_argument("--mlp-dropout", type=float, default=0.25)
        g.add_argument("--mlp-dropout-each", action="store_true")
        g.add_argument("--l2", type=float, default=1e-4)
        g.add_argument("--lr", type=float, default=1e-3)
        g.add_argument("--batch-size", type=int, default=16)
        g.add_argument("--epochs", type=int, default=300)
        g.add_argument("--patience", type=int, default=20)
        g.add_argument("--norm-position", choices=["pre", "post"], default="pre")
        g.add_argument("--pooling", choices=["channels_first", "channels_last"],
                       default="channels_first")
        g.add_argument("--second-conv-filters", default="input")
        g.add_argument("--rnn-units", type=int, default=32)
        g.add_argument("--verbose", type=int, default=0)
        g.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 2 folds, 3 epochs")
        sp.add_argument("--devices", nargs="+", default=list(DEVICES), choices=DEVICES)
        sp.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))

    sp = sub.add_parser("explore"); common(sp); sp.set_defaults(func=cmd_explore)
    sp = sub.add_parser("p1203"); common(sp)
    sp.add_argument("--source", choices=["official", "features", "precomputed"], default="official")
    sp.set_defaults(func=cmd_p1203)
    sp = sub.add_parser("table2"); common(sp)
    sp.add_argument("--skip-cross", action="store_true")
    sp.add_argument("--cross-protocol", choices=["cv", "full"], default="cv",
                    help="cv: test on held-out PVSs; full: paper-like, same PVSs")
    sp.set_defaults(func=cmd_table2)
    sp = sub.add_parser("smogn-study"); common(sp)
    sp.add_argument("--smogn-modes", nargs="+", default=["none", "inside", "before"])
    sp.add_argument("--ratios", nargs="+", type=float, default=[3.0])
    sp.add_argument("--include-paper-protocol", action="store_true", default=True)
    sp.add_argument("--no-paper-protocol", dest="include_paper_protocol", action="store_false")
    sp.set_defaults(func=cmd_smogn, devices=["mobile", "pc"], datasets=["TR04+TR06"])
    sp = sub.add_parser("heldout"); common(sp); sp.set_defaults(func=cmd_heldout)
    sp = sub.add_parser("all"); common(sp)
    sp.add_argument("--skip-cross", action="store_true")
    sp.add_argument("--cross-protocol", choices=["cv", "full"], default="cv")
    sp.add_argument("--smogn-modes", nargs="+", default=["none", "inside", "before"])
    sp.add_argument("--ratios", nargs="+", type=float, default=[3.0])
    sp.add_argument("--include-paper-protocol", action="store_true", default=True)
    sp.set_defaults(func=cmd_all)

    a = p.parse_args(argv)
    if a.quick:
        a.seeds, a.folds, a.epochs, a.patience = a.seeds[:1], 2, 3, 2
    if not os.path.isdir(a.data_dir):
        sys.exit(f"data dir {a.data_dir!r} not found. Run:\n"
                 "  git clone https://github.com/itu-p1203/open-dataset data/open-dataset")
    a.func(a)


if __name__ == "__main__":
    main()
