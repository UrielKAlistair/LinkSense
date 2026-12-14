#!/usr/bin/env python3
"""Compare models on one fold's test APs with a paired topology bootstrap.

INPUT
  the tabular run's test_predictions.csv (baselines/train.py) and the
  test_predictions_fold<k>.csv of each cell-model run (tf/train.py)
OUTPUT
  printed: each model's MAE, and selection metrics on the scans with more than
  one labelled AP; each model's difference from a reference model with its 95%
  bootstrap interval. Written as JSON to --out.

PROCESS
  1. Align every model's predictions on the same APs, matched by scan and label.
  2. Score every model on the full test set.
  3. Resample test topologies with replacement, score every model on the same
     resample, and keep each model's difference from the reference.

Run:
  .venv/bin/python3 ~/workspace/wifi-band-2g4/scripts/scratch_v2/paired_bootstrap.py \
      --table results/v2/table/test_predictions.csv \
      --cell encoder=results/v2/joint_ap/test_predictions_fold0.csv \
      --cell llm_1b=results/v2/llm_joint/test_predictions_fold0.csv \
      --reference encoder --out results/v2/paired_bootstrap_fold0.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TABLE_MODELS = {"ridge_linear": "pred_ridge_linear", "hist_gbr": "pred_hist_gbr",
                "random_forest": "pred_random_forest", "strongest_rssi": "pred_strongest_rssi"}
REGRESSORS = ("ridge_linear", "hist_gbr", "random_forest")
N_RESAMPLES = 5_000


def main():
    args = parse_args()

    # 1. One row per test AP, a column per model's prediction.
    aps = align(args.table, dict(spec.split("=", 1) for spec in args.cell))
    models = [m for m in aps.columns if m not in ("topology_id", "scan_id", "label")]
    multi = aps.groupby("scan_id")["label"].transform("size") > 1
    print(f"{len(aps)} test APs, {aps.scan_id.nunique()} scans, "
          f"{aps.topology_id.nunique()} topologies; "
          f"{aps[multi].scan_id.nunique()} scans with more than one labelled AP")

    # 2. Point estimates on the full test set.
    point = {m: metrics(aps, multi, m) for m in models}

    # 3. Paired topology bootstrap of each model's difference from the reference.
    topologies = aps.topology_id.unique()
    rows_of = aps.groupby("topology_id").indices
    rng = np.random.default_rng(0)
    draws = {m: [] for m in models if m != args.reference}
    for _ in range(N_RESAMPLES):
        drawn = rng.choice(topologies, len(topologies))
        rows = np.concatenate([rows_of[t] for t in drawn])
        sample = aps.iloc[rows].reset_index(drop=True)
        # A topology drawn twice is scored as two topologies: its copies get
        # distinct scan ids.
        copy = np.concatenate([np.full(len(rows_of[t]), j) for j, t in enumerate(drawn)])
        sample["scan_id"] = sample.scan_id + "#" + copy.astype(str)
        sample_multi = sample.groupby("scan_id")["label"].transform("size") > 1
        reference = metrics(sample, sample_multi, args.reference)
        for m in draws:
            draws[m].append({k: v - reference[k] for k, v in metrics(sample, sample_multi, m).items()
                             if v is not None and reference[k] is not None})

    report = {"point": point, "difference_from": args.reference, "differences": {}}
    for m, values in draws.items():
        frame = pd.DataFrame(values)
        report["differences"][m] = {
            k: {"mean": float(frame[k].mean()), "ci95": frame[k].quantile([0.025, 0.975]).tolist()}
            for k in frame.columns}
    show(report)
    Path(args.out).write_text(json.dumps(report, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--cell", action="append", required=True, help="name=path")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def align(table_path, cell_paths):
    """Every model's prediction per test AP. Within a scan, APs are matched by
    their label, the one value both outputs carry."""
    table = pd.read_csv(table_path).rename(columns={"label_throughput_mbps": "label"})
    table = table[["topology_id", "scan_id", "label", *TABLE_MODELS.values()]].rename(
        columns={v: k for k, v in TABLE_MODELS.items()})
    table["key"] = table.label.round(3)
    for name, path in cell_paths.items():
        cell = pd.read_csv(path).rename(columns={"label_throughput_mbps": "label", "pred": name})
        cell["key"] = cell.label.round(3)
        merged = table.merge(cell[["scan_id", "key", name]], on=["scan_id", "key"], how="inner",
                             validate="one_to_one")
        assert len(merged) == len(table) == len(cell), (name, len(merged), len(table), len(cell))
        table = merged
    return table.drop(columns="key")


def metrics(aps, multi, model):
    """MAE (regressors only) on every AP; top-1 rate and mean regret on scans
    with more than one labelled AP. APs tied for the top prediction are picked
    with equal chance, as common.evaluate does."""
    scans = aps[multi]
    by_scan = scans.groupby("scan_id")
    is_top = scans[model] == by_scan[model].transform("max")
    is_best = scans.label == by_scan["label"].transform("max")
    regret = by_scan["label"].transform("max") - scans.label
    n_top = is_top.groupby(scans.scan_id).transform("sum")
    weight = is_top / n_top    # each scan's weights sum to 1
    n_scans = scans.scan_id.nunique()
    has_throughput = model not in TABLE_MODELS or model in REGRESSORS
    return {"mae": float((aps[model] - aps.label).abs().mean()) if has_throughput else None,
            "top1_rate": float((weight * is_best).sum() / n_scans),
            "mean_regret_mbps": float((weight * regret).sum() / n_scans)}


def show(report):
    print("\npoint estimates (top-1 and regret over the multi-AP scans only)")
    print(pd.DataFrame(report["point"]).T.round(3).to_string())
    print(f"\ndifference from {report['difference_from']} (mean [95% interval])")
    for m, values in report["differences"].items():
        cells = [f"{k} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                 for k, v in values.items()]
        print(f"  {m:15s} " + "   ".join(cells))


if __name__ == "__main__":
    main()
