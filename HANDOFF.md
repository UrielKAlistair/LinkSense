# Handoff: Wi-Fi throughput prediction

Read this first. It is the single entry point for an agent joining the project:
what the project is, where it stands, what is decided, and what is next. The
code's own rules are in `CLAUDE.md`; design decisions and their reasons are in
`report/design_choices.md`; how each corpus was made is in `PROVENANCE.md`.
State as of 14 Dec 2026.

## 1. The question

A Wi-Fi client listens passively before it associates: one radio sweeps
channels 1, 6 and 11 and records every frame it hears and how busy each channel
is. From that alone, we predict the long-run throughput the client would get
from each access point (AP) it heard. The label is the mean delivered
throughput of a saturated UDP uplink from the client, from association to 20 s.
Choosing an AP is a downstream use, not the task.

Everything is simulated in ns-3.45 (802.11n, 20 MHz, 2.4 GHz). The thesis
question behind the models: does a large pretrained language model, adapted
to this numeric task, beat small purpose-built models and tabular baselines?

## 2. Versions

- **v1** (Sept 2026, 5 GHz): AP selection. Report in
  `report/v1_report/simulator_v1_ieee.pdf`; results in `results/v1000/` and
  `results/final/`. Raw data deleted.
- **A 5 GHz throughput attempt** (Nov–early Dec 2026) came between v1 and v2.
  Its design was revised with the user and replaced by v2; it is not reported
  and its data, notes and history are gone. What it taught is in section 7.
- **v2** (Dec 2026, 2.4 GHz, all-UDP background traffic): the current corpus.
  Everything below is about v2 unless it says otherwise.

## 3. The v2 corpus

- Design (full entries with reasons in `report/design_choices.md`, "Simulator
  v2"): TGax residential floor of 10 m rooms, 2–8 APs, Poisson stations per room
  with gamma-distributed means; TGax path loss, powers 20/15 dBm, gains
  0/−2 dBi; time-correlated Nakagami fading (m = 1.28, Doppler 0.2 Hz); every
  background station one UDP flow, up or down, with exponential on/off sessions
  and log-normal offered load; every nuisance parameter drawn per topology.
- Scan: 3 channels × 110 ms dwells, 18 passes in 6 s, join at 8 s.
- Counts: 1,000 topologies, 5,000 scans, one run each (0 failures); 4,858 scans
  kept (142, or 2.8%, never heard the AP they joined), each one labelled AP;
  19,773 discovered APs. Labels: mean 33.0, median 36.4, sd 19.1, max 58.3
  Mbit/s; 5.9% exactly zero. Every scan labels only the AP it joined: the
  matched replays once run in one topology in ten were deleted on 15 Dec 2026
  (decided by the user), and `data/aggregate_v2.csv` and `data/cache_v2` still
  hold their 1,586 extra labels until they are rebuilt from the final corpus.
- Data: `data/runs_v2` (raw), `data/cache_v2` (per-scan arrays),
  `data/aggregate_v2.csv` (one row per labelled AP, 32 aggregate features).
  `data/` is not in git.
- No replicate runs: the label's noise floor on v2 is **unmeasured**. Every
  "how close to the floor" statement on v2 is open until it is measured.
- Declared gaps: SNR far higher than in real deployments (median ~57 dB on the first 20
  deployments, an estimate, vs ~28 dB measured); no microwave or Bluetooth; 802.11n only.

## 4. Protocol (decided 14 Dec 2026)

- Every model is trained, selected and scored on **one held-out set of test
  topologies**: once the corpus is final, one random split of all its
  topologies with a fixed seed, 75% training and 12.5% each validation and
  test (decided 15 Dec 2026). Only these numbers are reported. Five-fold means
  are not part of the protocol. The results so far use the fold-0 split of
  `scripts/common/splits.py` on the first 1,000 topologies (203 test
  topologies, 986 scans, 1,298 labelled APs) and are all redone on the final
  split.
- MAE (Mbit/s) is the yardstick and picks epochs and hyperparameters on
  validation. It is not the training loss and not "the objective".
- Gaps between models get intervals from a paired bootstrap over test
  topologies (`scripts/scratch_v2/paired_bootstrap.py`). A gap inside the
  interval is not a win.
- Fold 0 is the easiest split by labels, so its MAEs are optimistic in absolute
  terms; comparisons between models on it are fair. The final split replaces
  it.

## 5. Results so far (test MAE on the held-out topologies, Mbit/s)

All measured on the laptop, one seed unless stated; files under `results/v2/`.

| Model | MAE | Source |
|---|---|---|
| Ridge | 6.99 | `table/results.csv` |
| Random forest | 4.67 | `table/results.csv` |
| hist_gbr (lightly tuned) | 4.55 | `table/results.csv` |
| Cell-grid encoder (0.35M params) | 4.46 | `joint_ap/` |
| Llama-3.2-1B + LoRA | 4.70 | `llm_joint/` |
| hist_gbr, 64-setting random search | 4.48 | `arms/tabular_bar/` |
| TabICL | 4.22 | `arms/tabular_bar/` |
| TabPFN v2 | 4.19 | `arms/tabular_bar/` |

- Paired bootstrap against the encoder (`paired_bootstrap_fold0.json`, 95%
  intervals of the other model's MAE minus the encoder's): ridge +2.53
  [+2.18, +2.89], random forest +0.21 [+0.04, +0.37], 1B LLM +0.24 [+0.06,
  +0.42], hist_gbr +0.09 [−0.08, +0.27]. So the encoder beats ridge, the
  forest and the 1B LLM on this test set, and ties hist_gbr. One seed each, so
  seed variance is not in these intervals. `results/v2/REVIEW.md` is the
  adversarial review of these rows; its F1 predates the encoder and LLM
  prediction files and is stale on that point.
- TabPFN and TabICL (in-context tabular foundation models, each an 8-view
  ensemble internally) beat one encoder seed by about 0.27 (no fold-0
  interval computed; on all five folds the gap held). Encoder seed
  ensembles (3–4 seeds) reach about 4.23–4.26, and against TabPFN that gap is
  unresolved.
- Other measured findings on v2 (`results/v2/regime_analysis/log.txt`,
  untuned trees, five folds): RSSI and channel features are each weak alone
  (10.2, 8.6) and strong together (4.5); error peaks for labels of 1–30 Mbit/s;
  offered load is the one regime that does not transfer when held out (11.4
  vs 5.2); the learning curve is still falling at the full corpus (5.66 at 5%
  to 4.45 at 100%); of the label's three factors, airtime share explains the
  most log-variance (0.72), delivery 0.25, PHY rate 0.08.
- The research notes also hold five-fold numbers (for example TabPFN 4.20 vs
  encoder 4.53 pooled). They are outside the protocol and are not reported.

## 6. The plan (set by the user on 14 Dec 2026)

1. Rebuild the simulator on PARAM Rudra and pilot about 10 topologies.
2. Simulate the whole corpus afresh: the fading shape changed to m = 1.28 on
   15 Dec 2026, and the laptop corpus (runs, cache, aggregate table) was
   deleted that day at the user's word. 15,000 labelled APs in total, two scans per
   topology (about 7,750 topologies at 1.94 kept scans each, estimated). Then draw the final split, 75/12.5/12.5 of all topologies with a fixed seed, and write it over `splits/test_v2.txt` and
   `splits/validation_v2.txt` (which now hold the 203 + 203 fold-0 topologies
   of the first 1,000); the training code does not read them yet.
3. A separate noise-floor job with sessions redrawn, after the split:
   `run_sweep.py --replicate splits/test_v2.txt --out-dir data/floor_v2`, which
   runs every scan of the test topologies as its `__draw` plus 4 futures
   (about 290 topologies, 7,300 runs, estimated). The smoke test on t00007 reproduced the corpus's
   `__draw` run exactly on the laptop.
4. Retrain every model on the bigger training set and the same test set:
   ridge, forest, hist_gbr, tuned GBDT, TabPFN, TabICL, the encoder,
   Llama-3.2-1B and **Llama-2-7B** (NetLLM's backbone; approved). Save per-AP
   test predictions for the paired bootstrap.
   Training grows to about 12,400 rows, past TabPFN v2's ~10k limit: declare
   a subsample or use a version with a higher limit.
5. Declare the v2 results.

Rules for PARAM: read the `param-rudra` skill before any command; every command
runs over the SSH connection the user opens; give a compute estimate and get a
yes for each job. Draft Slurm scripts are in `scripts/cluster/`; they still
use pre-v2 names (`ns3.45-my-wifi-test`, `data/runs`, `aggregate.csv`) and
list Qwen backbones only, so update them before use.

## 7. What the 5 GHz attempt taught (still holds)

Its data are deleted, so these cannot be rechecked; treat them as priors.

- Sample regimes per topology rather than tuning them: a regressor is judged
  on coverage.
- Contention is the hard part: errors peak at mid throughputs, and offered load
  is the regime that fails to transfer. Transport (TCP vs UDP) and traffic
  direction changed little, which is why v2 is all-UDP.
- What sets a newcomer's throughput is the number of backlogged transmitters
  on the channel, not the busy fraction alone.
- The label factors as airtime × PHY rate × delivery; airtime is the hardest.
- Trees tie the transformer there too; the user reports ties as they are.
- Replicates with sessions redrawn gave a floor of about 1.2–1.7 Mbit/s MAE
  there. It is not a v2 number.
- Prior art: Bojovic et al. (2011, 2012) trained a network on a few passive
  pre-association features to predict per-AP throughput (one AP per channel,
  TCP downloads, random split); Patro's WiSe (2013) fits a product of airtime
  and rate terms on real homes. What is left to claim: contention among
  several backlogged transmitters, uplink, held-out deployments, varied
  contender traffic, a replicate floor. No public real dataset pairs sniffed
  frames with client throughput.

## 8. Decided, and not to be reopened

- The client always offers saturated UDP uplink; the label is the long-run
  average; no mobility or roaming.
- Background traffic is all UDP; TCP is shelved, not rejected.
- 802.11n at 2.4 GHz, not 802.11ax.
- Never change the simulator so a model wins; changes are for fidelity only.
- Matched-size custom models (to set against the LLMs) are the user's to
  design: propose, never run.
- Rejected leads, never to propose again: the airtime-oracle experiment;
  hidden stations or demand- vs contention-limited contenders as where a model
  class wins (that is feature engineering); generic ML-flaw findings as
  literature insights.

## 9. Open questions

- The noise floor on v2 (plan step 3).
- The −88 dBm floor for drawing the target AP tests the downlink direction;
  whether it should test the uplink is open.
- A real-data check (asking the authors of public captures, or a monitor-mode
  capture of our own) has not started.
- Older open items in the research notes (the G1 rule reading, the margin m,
  the remaining GPU-hour budget) date from before the 14 Dec plan; ask the
  user whether they still stand before acting on them.

## 10. NetLLM side study (adaptive bitrate)

A control on NetLLM's own task (Wu et al., SIGCOMM 2024: Llama-2-7B + LoRA for
adaptive-bitrate streaming). NetLLM's released code picks its checkpoint on the
test traces, and 42 of its 100 test traces duplicate training traces. On 500
fresh, unseen FCC traces the released 7B scores QoE 0.914 against GENET 0.856
(+0.058; trace bootstrap +0.011 to +0.107, stratum bootstrap −0.000 to
+0.123), but the best small model's seed spread
(sd 0.059) covers that gap: a 7B advantage over small models is not
established. The clean retrain was abandoned on 10 Dec; do not propose it
again. Notes: `research/netllm-abr/` (its `REPORT.md` and `LOG.md` stop at
8 Dec); code and the fresh-trace results: `~/workspace/netllm_control/`
(`fcc_fresh/review_results.md`).

## 11. Where things live

The repository is `~/workspace/wifi-ap-selection`, branch `master`; it holds
the code and, outside git, `data/`, `results/`, `research/` and `logs/`.

- `sim/my-wifi-test.cc`: the simulator. Build it in `~/workspace/ns-3.45`
  (scratch binary `ns3.45-my-wifi-2g4`).
- `scripts/simulate/` sweep; `scripts/common/` parsing, projection, splits,
  metrics; `scripts/baselines/` table and tabular models; `scripts/tf/` the
  encoder and LLM training; `scripts/scratch_v2/` analyses (tabular bar,
  bootstrap, oracles, floor tools); `scripts/cluster/` Slurm drafts;
  `scripts/tests/` consistency checks, each run on its own.
- `results/v2/`: every v2 result, with `REVIEW.md`.
- `research/next-directions/`: the December literature and experiment notes.
  Start with `REPORT_literature_2026-12-10.md`. They predate the 14 Dec
  protocol and plan.
- `report/v2summary/summary_2page.tex`: the user's 2-page summary for the
  professor. The user writes it; do not edit it.
- `logs/`: sweep and training logs.

## 12. Environment notes

- The repository's `.venv` was built for Python 3.14, which the system has
  since replaced with 3.15: it does not run until it is rebuilt.
- The laptop GPU has 8 GB; long jobs belong on PARAM.
