# Provenance of the simulated corpora

This file records, for each corpus, the code, tools and commands that produced it
and what a recreation should yield. The raw data live in `data/`, which git does
not track. Where something was not recorded at the time, the entry says so.

## Shared tools

- ns-3.45 release, unpacked at `~/workspace/ns-3.45` (not a git checkout). Each
  corpus's `sim/my-wifi-test.cc` is linked into its `scratch/` folder and built
  there.
- Compiler on 14 Dec 2026: GCC 16.2.1 (Fedora). The compiler used for earlier
  builds was not recorded. ns-3 gives identical output for identical seeds on one
  binary; a rebuild with another compiler or maths library may not be bit-identical.
- The v2 corpus binary was built with ns-3's `release` profile: inferred, since it
  links the unsuffixed libraries (built 17 Nov 2026), carries no debug
  information and no AVX or FMA instructions. The profile was not recorded.
- Python environment: `.venv` at the repository root, Python 3.14.6, packages
  pinned in `requirements.txt`.
- Seeds: one sweep seed per corpus (`--sweep-seed`, default 1234). Each topology's
  `topologySeed`, `candidateSeed` and `rngSeed` are derived from it by
  `random.Random` keyed on a string holding the sweep seed and the topology index,
  so any topology can be regenerated alone.
- Training seeds are fixed in code: `torch.manual_seed(fold)` in `scripts/tf/train.py`,
  `random_state` set to 0 or the fold in the tabular scripts. GPU training is not
  forced deterministic, so neural results reproduce to within seed noise only.

## v1: AP selection, 5 GHz (raw data deleted 14 Dec 2026)

- Purpose: the AP-selection corpus behind `report/v1_report/simulator_v1_ieee.pdf`.
- Simulator: `sim/my-wifi-test.cc` at commit `fa5add2` (15 Sep 2026), the last change
  to the simulator before the throughput-prediction rebuild.
- Built in resumed sweeps into `data/runs`, 14 workers, logs in `logs/`:
  - `sweep.log`: 500 topologies × 3 candidates, 6,675 runs, finished 14 Sep. This
    sweep started before `fa5add2` was committed, so its first 500 topologies ran
    on the code of `0867a29` (14 Sep) or on an uncommitted state between the two.
    `fa5add2` changes the simulator (shadowing draws, removed options), so
    recreating these topologies at `fa5add2` may not reproduce them exactly.
  - `sweep2.log`: extended to 590 × 5, 13,245 runs, finished 16 Sep.
  - `sweep3.log`: extended to 800 × 5, 18,260 runs, finished 17 Sep.
  - The extension to the reported 1,000 topologies × 5 candidates has no log on
    file.
- Command (reconstructed from the script's arguments, not recorded):
  `.venv/bin/python3 scripts/simulate/run_sweep.py --binary <ns-3 binary> --out-dir data/runs --n-topologies 1000 --candidates-per-topology 5 --workers 14`
- Expected: 5,000 scans, of which 7 heard fewer than two APs and are dropped
  (v1 report, Training Data).
- Derived data, also deleted: `data/cache` (projection and cache code of
  `ba49d8b`, 19 Sep) and `data/aggregate.csv` (table builder of `df921f0`, 20 Sep).
- Model results kept in `results/v1000/` and `results/final/`. The commits that
  produced them were not recorded.

## v2: throughput prediction, 2.4 GHz

- Simulator and sweep: `sim/my-wifi-test.cc` and `scripts/simulate/run_sweep.py`
  as committed in "Rebuild the simulator for 2.4 GHz throughput prediction (v2)".
  The binary `~/workspace/ns-3.45/build/scratch/ns3.45-my-wifi-2g4` was built
  8 Dec 2026 19:13:39, 12 s after the last edit to the simulator source, which
  is unchanged since, so the commit matches the binary. The committed
  `run_sweep.py` differs from the one that ran only in its comments and its
  `Run:` path.
- Command, interrupted once and resumed (`logs/sweep_v2_part1.log`, then
  `logs/sweep_v2.log`, finished 9 Dec 01:25; the corpus was written to a
  directory since renamed `data/runs_v2`):
  `.venv/bin/python3 scripts/simulate/run_sweep.py --binary ~/workspace/ns-3.45/build/scratch/ns3.45-my-wifi-2g4 --out-dir data/runs_v2 --n-topologies 1000 --workers 14`
- Expected: 6,790 runs, 0 failures; 5,000 scans, of which 4,858 keep their joined
  AP after projection; 6,444 labelled APs; 19,773 discovered APs. On 15 Dec 2026
  the 1,790 matched replays (`__ap` runs) were deleted, leaving the 5,000 `__draw`
  runs and 4,858 labelled APs; the feature table below predates that. Later
  that day the fading shape changed (m = 1.4 to 1.28) and `data/runs_v2`,
  `data/cache_v2` and `data/aggregate_v2.csv` were deleted; `results/v2/` was
  produced from them and is superseded by the final corpus.
- Feature table: `data/aggregate_v2.csv`, sha256
  `70f1db1ea02e23c19fec95cc419510e3f9bd097542085c7f63785acdb14d9a3d`.
- Model results: `results/v2/`, produced 9–14 Dec 2026 by the training and
  analysis scripts while they were still changing, before they were committed.
  The committed scripts are their final state: results the notes mark as "old
  code" (for example the first encoder seeds) ran on an earlier state and may
  not reproduce exactly.
- Pilots kept beside the corpus, from earlier states of the simulator during its
  design: `data/runs_v2_pilot` (before fading), `runs_v2_fade_pilot`,
  `runs_v2_fade_pilot2` (fading settings).
