#!/usr/bin/env python3
"""The tabular bar the encoder is measured against, on every fold: the trees at
their original grid, the trees under a wider random search, and two tabular
foundation models, all on the aggregate table.

INPUT   the aggregate table (build_datatable.py), and the cache it was built
        from, which holds the channel and transmitter count of every
        discovered AP, labelled or not
OUTPUT  test_predictions.csv, one row per test AP of every fold with a pred_<model>
        column per model, and record.json with each model's choice and
        validation MAE per fold. Every model is fitted twice: on the table's
        features, and with the analytical estimate T-hat added (suffix _that).

PROCESS, per fold
  1. Split by topology exactly as baselines/train.py does.
  2. hist_gbr_grid: baselines/train.py's 18-setting grid, raw or log1p target,
     chosen on validation.
  3. hist_gbr_search: SEARCH_SIZE random settings over a wider space, squared
     or absolute loss, raw or log1p target, chosen on validation; the 3 best
     settings on validation are also averaged with equal weight (hist_gbr_top3,
     for ensemble-vs-ensemble rows).
  4. tabpfn_v2 and tabicl: defaults, raw or log1p target chosen on validation,
     the predictive median taken as the point prediction. Both are ensembles of
     8 views internally. Without T-hat they are fitted again at a second seed
     (suffix _s1), for their seed spread.
  Steps 2-4 run once without and once with T-hat, built before the folds since
  it learns nothing from the data. Every prediction is clipped at 0, as the
  encoder's are.

Run:
  .venv/bin/python3 ~/workspace/wifi-band-2g4/scripts/scratch_v2/tabular_bar.py \
      data/aggregate_v2.csv data/cache_v2 --out results/v2/arms/tabular_bar \
      --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.baselines.train import (assert_no_leakage, feature_columns,  # noqa: E402
                                     impute_features,
                                     load_dataset, prediction_rows, to_xy,
                                     validation_selection_key)
from scripts.common.splits import split_by_topology  # noqa: E402

SEARCH_SIZE = 64
SEARCH_SEED = 0
ESTIMATE_COL = "feat_est_throughput_mbps"
# 802.11n, 20 MHz, one spatial stream, long guard interval: each MCS's PHY rate
# and its minimum receiver sensitivity (IEEE 802.11-2020, Table 19-23).
MCS_RATE_MBPS = (6.5, 13.0, 19.5, 26.0, 39.0, 52.0, 58.5, 65.0)
MCS_SENSITIVITY_DBM = (-82, -79, -77, -74, -70, -66, -65, -64)
MAC_EFFICIENCY = 0.6
GRID = [dict(max_iter=n, learning_rate=lr, min_samples_leaf=leaf,
             l2_regularization=1.0, early_stopping=False)
        for n in (200, 400) for lr in (0.03, 0.06, 0.1) for leaf in (4, 8, 16)]


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = impute_features(load_dataset(args.dataset))
    plain_feats = feature_columns(df)
    df[ESTIMATE_COL] = analytical_estimate(df, co_channel_transmitters(df, args.cache))
    assert_no_leakage(plain_feats + [ESTIMATE_COL])
    search = random_settings(SEARCH_SIZE, np.random.default_rng(SEARCH_SEED))

    folds, record = [], {}
    for fold in ([args.only_fold] if args.only_fold is not None else range(args.folds)):
        # 1. The fold's split, as the tree baselines saw it.
        train, val, test = split_by_topology(df, test_fold=fold, n_folds=args.folds)
        predictions, record[f"fold_{fold}"] = {}, {}
        fold_record = record[f"fold_{fold}"]
        from sklearn.ensemble import HistGradientBoostingRegressor
        def gbr(cfg):
            return HistGradientBoostingRegressor(**cfg, random_state=fold)

        for suffix, feats in (("", plain_feats), ("_that", plain_feats + [ESTIMATE_COL])):
            X_tr, y_tr = to_xy(train, feats)
            X_va, _ = to_xy(val, feats)
            X_te, _ = to_xy(test, feats)

            def pick(name, make, settings):
                """Fit every (setting, target) pair, keep the validation winner's
                test prediction, and return the candidates ranked on validation."""
                start = time.time()
                ranked = []
                for cfg in settings:
                    for is_log in (False, True):
                        model = make(cfg).fit(X_tr, np.log1p(y_tr) if is_log else y_tr)
                        p_va, p_te = (point(model, X, is_log) for X in (X_va, X_te))
                        ranked.append((validation_selection_key(val, p_va), cfg, is_log, p_te))
                ranked.sort(key=lambda c: c[0])
                (mae, _), cfg, is_log, p_te = ranked[0]
                predictions[name + suffix] = p_te
                fold_record[name + suffix] = {
                    "setting": cfg, "is_log_target": is_log, "val_mae_mbps": float(mae),
                    "candidates": len(ranked), "seconds": round(time.time() - start)}
                print(fold, name + suffix, fold_record[name + suffix], flush=True)
                return ranked

            # 2-3. The trees, at the original grid and under the wider search.
            pick("hist_gbr_grid", gbr, GRID)
            ranked = pick("hist_gbr_search", gbr, search)
            settings_in_order = []
            for _, cfg, is_log, p_te in ranked:
                if all(cfg is not other for other, _ in settings_in_order):
                    settings_in_order.append((cfg, p_te))
            predictions["hist_gbr_top3" + suffix] = np.mean(
                [p_te for _, p_te in settings_in_order[:3]], axis=0)

            # 4. The tabular foundation models at their defaults.
            seeds = (0, 1) if suffix == "" else (0,)
            for seed in seeds:
                tag = "" if seed == 0 else f"_s{seed}"
                pick("tabpfn_v2" + tag, lambda cfg: tabpfn(args.device, seed), [{}])
                pick("tabicl" + tag, lambda cfg: tabicl(args.device, seed), [{}])

        folds.append(prediction_rows(test, predictions, fold))
        pd.concat(folds).to_csv(args.out / "test_predictions.csv", index=False)
        (args.out / "record.json").write_text(json.dumps(record, indent=2, default=str))


def co_channel_transmitters(df: pd.DataFrame, cache_dir: Path) -> np.ndarray:
    """For each row, the transmitters of every BSS the scan discovered on the
    row's channel, its own included. The table keeps only labelled APs, so the
    count is read from the cache, which keeps them all."""
    index = np.load(cache_dir / "_index.npz")
    column = index["descriptor_features"].tolist().index("bss_transmitters_log1p")
    counts = {}
    for scan_id in df["scan_id"].unique():
        cached = np.load(cache_dir / f"{scan_id}.npz")
        channels = cached["ap_channels"]
        transmitters = np.round(np.expm1(cached["descriptors"][:, column]))
        for number, channel in enumerate(channels):
            counts[(scan_id, number)] = transmitters[channels == channel].sum()
    return np.array([counts[(s, a)] for s, a in zip(df["scan_id"], df["ap_index"])])


def analytical_estimate(df: pd.DataFrame, contenders: np.ndarray) -> np.ndarray:
    """T-hat = R(RSSI) * max(1 - b_c, 1/(n_c + 1)) per row, in Mbit/s.

    R is the fastest MCS whose sensitivity the AP's mean beacon RSSI meets, times
    the MAC efficiency, and 0 below MCS 0. b_c is the channel's CCA busy fraction,
    and n_c the co-channel transmitters.
    """
    rssi = df["feat_ap_rssi_mean"].to_numpy()
    met = rssi[:, None] >= np.array(MCS_SENSITIVITY_DBM)[None, :]
    rate = np.where(met.any(axis=1),
                    np.array(MCS_RATE_MBPS)[met.sum(axis=1).clip(1) - 1], 0.0)
    airtime = np.maximum(1 - df["feat_chan_cca_busy_frac"].to_numpy(), 1 / (contenders + 1))
    return MAC_EFFICIENCY * rate * airtime


def random_settings(n: int, rng: np.random.Generator) -> list[dict]:
    """Settings for HistGradientBoostingRegressor drawn over a space wider than
    the grid: depth through leaf count and leaf size, shrinkage against rounds,
    and per-split feature subsampling."""
    return [dict(learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))),
                 max_iter=int(rng.choice([200, 400, 800, 1600])),
                 max_leaf_nodes=int(rng.choice([7, 15, 31, 63, 127])),
                 min_samples_leaf=int(rng.choice([2, 4, 8, 16, 32, 64])),
                 l2_regularization=float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0)))),
                 max_features=float(rng.choice([0.5, 0.75, 1.0])),
                 loss=str(rng.choice(["squared_error", "absolute_error"])),
                 early_stopping=False)
            for _ in range(n)]


def point(model, X: np.ndarray, is_log: bool) -> np.ndarray:
    """The model's point prediction in Mbit/s: the median where the model gives a
    distribution, since MAE is minimised by the median; never below 0."""
    if hasattr(model, "is_foundation"):
        p = model.median(X)
    else:
        p = model.predict(X)
    return np.expm1(np.clip(p, 0, 12)) if is_log else np.clip(p, 0, None)


class Foundation:
    """A tabular foundation regressor behind fit/median, so pick() treats it like
    any estimator."""
    is_foundation = True

    def __init__(self, regressor, median_kwargs):
        self.regressor, self.median_kwargs = regressor, median_kwargs

    def fit(self, X, y):
        self.regressor.fit(X, y)
        return self

    def median(self, X):
        return np.asarray(self.regressor.predict(X, **self.median_kwargs))


def tabpfn(device: str, seed: int) -> Foundation:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    return Foundation(TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, device=device, random_state=seed,
        ignore_pretraining_limits=True), {"output_type": "median"})


def tabicl(device: str, seed: int) -> Foundation:
    from tabicl import TabICLRegressor
    return Foundation(TabICLRegressor(device=device, random_state=seed),
                      {"output_type": "median"})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-fold", type=int, default=None)
    parser.add_argument("--device", default="cpu",
                        help="where TabPFN and TabICL run; the trees use the CPU")
    return parser.parse_args()


if __name__ == "__main__":
    main()
