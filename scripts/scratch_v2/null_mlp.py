#!/usr/bin/env python3
"""The tabular side of the fold-0 seed study: the two tree ensembles refitted at
new seeds, and a plain MLP on the same aggregate rows as the null that asks
whether the transformer earns anything over an MLP on hand-made aggregates.

INPUT   the aggregate table (build_datatable.py) and the trees' chosen settings
OUTPUT  one CSV of test rows with a pred_<model>_s<seed> column per fit, and a
        JSON of each fit's validation MAE and the MLP setting chosen

PROCESS
  1. Split fold 0 by topology exactly as baselines/train.py does.
  2. Refit hist_gbr and random_forest at their chosen settings, seeds 0-2.
  3. Choose the MLP's setting, epochs included, on validation at seed 0, then
     fit it at seeds 0-2.

Run:
  .venv/bin/python3 ~/workspace/wifi-band-2g4/scripts/scratch_v2/null_mlp.py \
      data/aggregate_v2.csv results/v2/table/chosen_hparams.json \
      --out results/v2/arms/tabular_seeds
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.baselines.train import (choose_by_validation_error,  # noqa: E402
                                     feature_columns, impute_features,
                                     load_dataset, prediction_rows, to_xy)
from scripts.common.splits import split_by_topology  # noqa: E402

FOLD = 0
SEEDS = (0, 1, 2)
TREE_JOBS = 4
MLP_GRID = [dict(hidden_layer_sizes=h, alpha=a, max_iter=n)
            for h in ((128, 128), (256, 256), (256, 256, 256))
            for a in (1e-4, 1e-3, 1e-2)
            for n in (25, 50, 100, 200)]


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. The fold's split, as the tree baselines saw it.
    df = impute_features(load_dataset(args.dataset))
    feats = feature_columns(df)
    train, val, test = split_by_topology(df, test_fold=FOLD, n_folds=args.folds)
    X_tr, y_tr = to_xy(train, feats)
    X_va, _ = to_xy(val, feats)
    X_te, _ = to_xy(test, feats)
    chosen = json.loads(args.chosen.read_text())[f"fold_{FOLD}"]

    predictions, record = {}, {}
    def keep(name, model, is_log):
        for X, split in ((X_va, "val"), (X_te, "test")):
            p = model.predict(X)
            p = np.expm1(np.clip(p, -5, 12)) if is_log else p
            if split == "test":
                predictions[name] = p
            else:
                record[name] = {"val_mae_mbps": float(np.abs(p - val.label_throughput_mbps).mean())}
        print(name, record[name], flush=True)

    # 2. The trees at their chosen settings, one fit per seed.
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    for name, ctor, extra in (("hist_gbr", HistGradientBoostingRegressor, {}),
                              ("random_forest", RandomForestRegressor,
                               {"n_jobs": TREE_JOBS})):
        cfg = {k: v for k, v in chosen[name].items()
               if k not in ("is_log_target", "val_mae_mbps")}
        is_log = chosen[name]["is_log_target"]
        for seed in SEEDS:
            model = ctor(**cfg, **extra, random_state=seed)
            model.fit(X_tr, np.log1p(y_tr) if is_log else y_tr)
            keep(f"{name}_s{seed}", model, is_log)

    # 3. The MLP: setting chosen on validation at seed 0, then refitted per seed.
    candidates = []
    for cfg in MLP_GRID:
        for is_log in (False, True):
            model = mlp(cfg, SEEDS[0]).fit(X_tr, np.log1p(y_tr) if is_log else y_tr)
            p = model.predict(X_va)
            candidates.append(((cfg, is_log), np.expm1(np.clip(p, -5, 12)) if is_log else p))
    (val_mae, _), (cfg, is_log) = choose_by_validation_error(candidates, val)
    record["mlp_choice"] = {**{k: list(v) if isinstance(v, tuple) else v
                               for k, v in cfg.items()},
                            "is_log_target": is_log, "val_mae_mbps": float(val_mae)}
    print("mlp choice", record["mlp_choice"], flush=True)
    for seed in SEEDS:
        model = mlp(cfg, seed).fit(X_tr, np.log1p(y_tr) if is_log else y_tr)
        keep(f"mlp_s{seed}", model, is_log)

    prediction_rows(test, predictions, FOLD).to_csv(args.out / "test_predictions.csv",
                                                    index=False)
    (args.out / "record.json").write_text(json.dumps(record, indent=2))


def mlp(cfg: dict, seed: int):
    """An MLP on quantile-normalised inputs, trained for the cfg's fixed number
    of epochs; the number is chosen with the rest of cfg on the validation
    topologies."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    return make_pipeline(
        QuantileTransformer(output_distribution="normal", random_state=seed),
        MLPRegressor(**cfg, learning_rate_init=1e-3, batch_size=256,
                     early_stopping=False, tol=0, random_state=seed))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("chosen", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    main()
