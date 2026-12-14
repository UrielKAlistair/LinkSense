# Pipeline

## 1. Simulation

`simulate/run_sweep.py` sweeps topological arrangements of APs and candidate
positions, and gives back the raw observation data everything downstream is
built from. A topology is one deployment of between two and eight APs and a
random number of background stations; a candidate is the client standing
somewhere else in that same deployment. The output is one directory per run:

    t00007              a topology: one deployment of APs and background stations
    t00007__c01         a scan: the candidate standing somewhere in it
    t00007__c01__draw   a run: the scan's observation, the candidate then
                        joining an AP the simulator draws among those it hears

Each scan is simulated once, and the throughput the candidate measures after
joining is the label of the AP it joined: what we train on to predict what an
AP will deliver before the client has associated with it.

    .venv/bin/python3 scripts/simulate/run_sweep.py \
        --binary <path to the built simulator in your ns-3 tree> \
        --out-dir data/runs_v2 --n-topologies 1000 --workers 14

`--binary` is the executable ns-3 builds, not the source. The simulator itself
lives in `sim/my-wifi-test.cc`, one level up from here: symlink that file into
ns-3's `scratch/` directory and build it there, so it stays version-controlled in
this repository while ns-3 compiles it in place.

Everything random is drawn from `--sweep-seed`, left at its default here, and
keyed per topology, so raising `--n-topologies` extends the corpus instead of
redrawing it. A rerun resumes: runs already on disk are left alone.

## 2. Dataset generation

The simulator gives each occupied channel a scanner radio of its own, all of
them listening for the whole window at once. `common/projection.py` projects that
recording down onto what one real sweeping radio would have seen: a single radio
dwelling on channels 1, 6 and 11 in turn, keeping a frame only where it
was tuned to that channel, and done retuning, for the whole transmission.

`tf/cache_dataset.py` consumes the projection. It reads through every CSV the
simulation wrote, adds summary statistics, and stores the result as NumPy arrays
for quick access down the line.

    .venv/bin/python3 scripts/tf/cache_dataset.py data/runs_v2 --out data/cache_v2

That cache is then read a second time to build one aggregate CSV, one row per
scan, for the baseline models that work only from tabular data.

    .venv/bin/python3 scripts/baselines/build_datatable.py data/cache_v2 \
        --out data/aggregate_v2.csv

## 3. Models

`tf/` holds three models over the cached cells. Their architectures are in the
report; what separates them is who reads the grid:

  `JointAPModel`   scores every AP in one pass, the AP rows attending to each
                   other, so each prediction sees its competitors.
  `TargetAPModel`  scores one AP at a time, every cell tagged by its role
                   relative to that AP.
  `BinnedModel`    reads per-dwell aggregates alone, with no frames and no
                   carrier-sense trace.

`baselines/` holds three scikit-learn estimators over the aggregate CSV: ridge
regression, a random forest and a histogram gradient boosting ensemble. Each is
a few lines in `baselines/train.py`.

Each model's training file sits in its own folder, but the train, validation and
test split is done once, in `common/splits.py`.

    .venv/bin/python3 scripts/tf/train.py data/cache_v2 \
        --model joint_ap --out results/joint_ap

    .venv/bin/python3 scripts/baselines/train.py data/aggregate_v2.csv \
        --out-dir results/table

The three `--model` choices are invoked the same way.

Who reads the grid in stage 2 is a second, independent flag. `--grid-reader
native` stacks this repository's encoder blocks; `--grid-reader llm` hands the
cells to a frozen language model under low-rank adapters instead. It combines
with either grid model, so a pretrained backbone can be tried scoring every AP
at once or one AP at a time.

    .venv/bin/python3 scripts/tf/train.py data/cache_v2 \
        --model target_ap --grid-reader llm --out results/llm/target
