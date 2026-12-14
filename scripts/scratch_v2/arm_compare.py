#!/usr/bin/env python3
"""Compare multi-seed arms on the test APs of one fold, or of several folds
pooled, against a reference arm.

An arm is one model trained at several seeds, and its score is the mean of its
seeds' scores. The difference d between an arm and the reference carries two
kinds of noise: which topologies the test set holds, and which seeds were run.

  v_test  the variance of d under a paired topology bootstrap, each arm's
          seeds averaged inside every resample
  v_seed  s_A^2 / n_A + s_B^2 / n_B, from each arm's spread across seeds
  interval  d +- t(0.975, nu) * sqrt(v_test + v_seed), with nu from
            Welch-Satterthwaite: the bootstrap term counts as n_topologies - 1
            degrees of freedom, each seed term as n_seeds - 1. An arm run at
            one seed takes its seed SD from --seed-sd (e.g. measured on fold 0),
            counted as known, or 0 if none is given

Verdict on the primary metric (test MAE): "effect" when the interval excludes 0,
"no effect" when it lies inside +-margin, otherwise "unresolved". Top-1 and
regret, over the scans with more than one labelled AP, are reported with the
same interval but carry no verdict.

INPUT   --arm name=spec,spec,... ; a spec is one seed: a cell run's prediction
        CSV (its `pred` column), or path#column for a column of a tabular CSV.
        A spec may join several CSVs with "+", one per fold, to pool the folds:
        every topology is tested in exactly one fold, so the pooled topologies
        are resampled as one set. Folds share training data, so the pooled
        interval is narrower than the folds' independence would justify.
OUTPUT  printed table, and JSON to --out

Run:
  .venv/bin/python3 ~/workspace/wifi-band-2g4/scripts/scratch_v2/arm_compare.py \
      --arm base=results/v2/joint_ap/test_predictions_fold0.csv,results/v2/arms/base_s1/test_predictions_fold0.csv,results/v2/arms/base_s2/test_predictions_fold0.csv \
      --arm pbld=... --arm pool=... --arm hist_gbr=... --arm mlp=... \
      --reference base --margin 0.1 --out results/v2/arms/compare_fold0.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

N_RESAMPLES = 5_000
METRICS = ("mae", "top1_rate", "mean_regret_mbps")


def main():
    args = parse_args()

    # 1. One row per test AP, one column per (arm, seed).
    arms = {name: specs.split(",") for name, specs in
            (a.split("=", 1) for a in args.arm)}
    aps, columns = align(arms)
    multi = aps.groupby("scan_id")["label"].transform("size") > 1
    print(f"{len(aps)} test APs, {aps.scan_id.nunique()} scans, "
          f"{aps.topology_id.nunique()} topologies, "
          f"{aps[multi].scan_id.nunique()} multi-AP scans")

    # 2. Each seed's scores on the full test set, and each arm's seed spread.
    per_seed = {arm: pd.DataFrame([metrics(aps, multi, c) for c in cols])
                for arm, cols in columns.items()}

    # 3. Paired topology bootstrap of the seed-averaged difference.
    topologies = aps.topology_id.unique()
    rows_of = aps.groupby("topology_id").indices
    rng = np.random.default_rng(0)
    draws = {arm: [] for arm in arms if arm != args.reference}
    for _ in range(N_RESAMPLES):
        drawn = rng.choice(topologies, len(topologies))
        rows = np.concatenate([rows_of[t] for t in drawn])
        sample = aps.iloc[rows].reset_index(drop=True)
        copy = np.concatenate([np.full(len(rows_of[t]), j) for j, t in enumerate(drawn)])
        sample["scan_id"] = sample.scan_id + "#" + copy.astype(str)
        sample_multi = sample.groupby("scan_id")["label"].transform("size") > 1
        means = {arm: pd.DataFrame([metrics(sample, sample_multi, c) for c in cols]).mean()
                 for arm, cols in columns.items()}
        for arm in draws:
            draws[arm].append(means[arm] - means[args.reference])

    # 4. Combine the two variances into one interval per metric.
    report = {"reference": args.reference, "margin": args.margin, "arms": {}}
    ref = per_seed[args.reference]
    for arm, seeds in per_seed.items():
        entry = {"per_seed": seeds.to_dict(orient="list"),
                 "mean": seeds.mean().to_dict(), "sd": seeds.std(ddof=1).to_dict()}
        if arm in draws:
            boot = pd.DataFrame(draws[arm])
            entry["difference"] = {}
            for k in METRICS:
                d = seeds[k].mean() - ref[k].mean()
                v_test = boot[k].var(ddof=1)
                v_arm, v_ref = (seed_variance(f, k, args.seed_sd.get(a))
                                for f, a in ((seeds, arm), (ref, args.reference)))
                nu = (v_test + v_arm + v_ref) ** 2 / (
                    v_test ** 2 / (len(topologies) - 1)
                    + sum(v ** 2 / (len(f) - 1)
                          for v, f in ((v_arm, seeds), (v_ref, ref)) if len(f) > 1))
                half = stats.t.ppf(0.975, nu) * np.sqrt(v_test + v_arm + v_ref)
                entry["difference"][k] = {"d": d, "v_test": v_test,
                                          "v_seed": v_arm + v_ref, "dof": nu,
                                          "interval": [d - half, d + half]}
            entry["verdict"] = verdict(entry["difference"]["mae"]["interval"], args.margin)
        report["arms"][arm] = entry
    show(report)
    Path(args.out).write_text(json.dumps(report, indent=2, default=float))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", required=True, help="name=spec,spec,...")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--margin", type=float, default=None,
                        help="equivalence margin on MAE, Mbit/s; without it no "
                             "arm can be called 'no effect'")
    parser.add_argument("--seed-sd", action="append", default=[],
                        help="name=sd: the MAE seed SD of an arm run at one seed")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    args.seed_sd = {name: float(sd) for name, sd in
                    (a.split("=", 1) for a in args.seed_sd)}
    return args


def seed_variance(seeds, metric, given_sd):
    """The variance of an arm's seed mean: from its seeds, or from a given MAE
    SD when it was run at one seed (no SD is known for the other metrics)."""
    if len(seeds) > 1:
        return seeds[metric].var(ddof=1) / len(seeds)
    return given_sd ** 2 if given_sd is not None and metric == "mae" else 0.0


def align(arms):
    """Every (arm, seed) prediction per test AP. Within a scan, APs are matched
    by position: every output lists a scan's labelled APs in the cache's AP
    order. The labels, to 3 dp, must then agree."""
    aps, columns = None, {}
    for arm, specs in arms.items():
        columns[arm] = []
        for i, spec in enumerate(specs):
            path, _, column = spec.partition("#")
            frame = pd.concat([pd.read_csv(p) for p in path.split("+")]).rename(
                columns={"label_throughput_mbps": "label"})
            # A cell run's CSV has no topology column; a scan id is its
            # topology id, then "__" and the client.
            topology = frame.scan_id.str.split("__").str[0]
            if "topology_id" in frame:
                assert (topology == frame.topology_id).all(), path
            frame["topology_id"] = topology
            name = f"{arm}__{i}"
            frame = frame[["topology_id", "scan_id", "label", column or "pred"]].rename(
                columns={column or "pred": name})
            frame["key"] = frame.groupby("scan_id").cumcount()
            if aps is None:
                aps = frame
            else:
                merged = aps.merge(frame[["scan_id", "key", "label", name]],
                                   on=["scan_id", "key"], how="inner",
                                   validate="one_to_one", suffixes=("", "_other"))
                assert len(merged) == len(aps) == len(frame), (name, len(merged), len(aps))
                assert (merged.label.round(3) == merged.label_other.round(3)).all(), name
                aps = merged.drop(columns="label_other")
            columns[arm].append(name)
    return aps.drop(columns="key"), columns


def metrics(aps, multi, model):
    """MAE on every AP; top-1 rate and mean regret on the multi-AP scans, with
    APs tied for the top prediction picked with equal chance."""
    scans = aps[multi]
    by_scan = scans.groupby("scan_id")
    is_top = scans[model] == by_scan[model].transform("max")
    is_best = scans.label == by_scan["label"].transform("max")
    regret = by_scan["label"].transform("max") - scans.label
    weight = is_top / is_top.groupby(scans.scan_id).transform("sum")
    n_scans = scans.scan_id.nunique()
    return {"mae": float((aps[model] - aps.label).abs().mean()),
            "top1_rate": float((weight * is_best).sum() / n_scans),
            "mean_regret_mbps": float((weight * regret).sum() / n_scans)}


def verdict(interval, margin):
    low, high = interval
    if low > 0 or high < 0:
        return "effect"
    if margin is not None and -margin < low and high < margin:
        return "no effect"
    return "unresolved"


def show(report):
    print(f"\nseed means (sd); top-1 and regret over multi-AP scans")
    for arm, e in report["arms"].items():
        print(f"  {arm:10s} " + "   ".join(
            f"{k} {e['mean'][k]:.3f} ({e['sd'][k]:.3f})" for k in METRICS))
    print(f"\ndifference from {report['reference']}: d [interval]; MAE decides")
    for arm, e in report["arms"].items():
        if "difference" not in e:
            continue
        cells = [f"{k} {v['d']:+.3f} [{v['interval'][0]:+.3f}, {v['interval'][1]:+.3f}]"
                 for k, v in e["difference"].items()]
        print(f"  {arm:10s} {e['verdict']:11s} " + "   ".join(cells))


if __name__ == "__main__":
    main()
