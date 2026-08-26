# Split-protocol sensitivity in sEMG gesture recognition

[![tests](https://github.com/gunaydinbugra/emg-split-protocols/actions/workflows/tests.yml/badge.svg)](https://github.com/gunaydinbugra/emg-split-protocols/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

**A model that looks like it has solved this dataset — 99.1% accuracy — drops
to 49.6% the moment it is asked to label a subject it has never seen. This
repository measures how much of a headline sEMG accuracy number survives once
the confounds in a typical evaluation are removed one at a time.**

Surface EMG papers routinely report accuracies above 95%. Most of that number
answers a question a deployed system never gets asked — "can you recognise a
window from a recording you have mostly already seen?" — rather than the one
that matters for a new user. This repository runs one pipeline under four
partitioning protocols on
[FORS-EMG](https://www.kaggle.com/datasets/ummerummanchaity/fors-emg-a-novel-semg-dataset)
(19 subjects, 12 gestures, 5 trials, 8 channels, 985 Hz) and reports all four
numbers side by side, with the property each one actually establishes. The
dominant effect turns out to be cross-subject generalisation, not the
random-split leakage this project originally set out to measure — see
Results below for both, in the order the data actually supports.

![protocol ladder, onset confound removed](figures/fors_emg_drop_onset/protocol_ladder.png)

## The four protocols

| Protocol | What is held out | The question it answers |
|---|---|---|
| `random` | 15% of windows, shuffled | Can the model label a window from a recording it has already seen most of? |
| `time_blocked` | A contiguous time block within each recording | Can it label the *later* part of a recording it was trained on? |
| `trial_holdout` | Entire repetitions of a gesture | Can it label an independently repeated attempt by the same subject? |
| `subject_holdout` | Entire subjects | Can it label a user it has never seen? |

Only the last of these speaks to deployment on a new user. Only the last two
break the confound between class identity and recording identity. `random` is
included as a leakage reference — measured on the same data rather than
asserted.

## Results

19 subjects, 12 gestures, 5 trials, LDA and a 3×64 MLP, 5 folds per protocol.
Two runs: the baseline, and the same experiment with `--drop-onset 0.2`,
which removes a confound explained below. Every number in this section is in
the committed CSVs —
[`results/fors_emg/summary.csv`](results/fors_emg/summary.csv) and
[`results/drop_onset_check/fors_emg/summary.csv`](results/drop_onset_check/fors_emg/summary.csv),
computed from the corresponding `folds.csv`.

### The headline: cross-subject generalisation collapses

With the onset confound removed, MLP's ladder is:

| protocol | MLP (onset dropped) |
|---|---|
| `random` | 0.9913 |
| `time_blocked` | 0.9679 |
| `trial_holdout` | 0.9224 |
| `subject_holdout` | 0.4962 |

A model that looks like it has essentially solved this dataset — 99.1% on
windows drawn from recordings it has already mostly seen — drops to 49.6% the
moment it has to label a subject it has never seen. Twelve gestures puts
chance at ≈8.3%, so 0.496 is well above guessing, but it is nowhere near
0.991: roughly half of what the headline number promised does not transfer to
a new user. **This is the dominant effect in this dataset** — the 0.9913 →
0.4962 drop is more than 20 times the size of the 0.9913 → 0.9679 gap between
`random` and `time_blocked` that the random-split leakage story below is
about. Only `subject_holdout` speaks to whether a system built this way would
work on someone new; the other three protocols, however carefully split,
structurally cannot answer that question, because none of them ever tests on
a subject absent from training.

### The secondary finding: random-split leakage, smaller than the raw baseline suggested

![protocol ladder, baseline (onset included)](figures/fors_emg/protocol_ladder.png)

Before the onset confound (below) was found and controlled for, the baseline
run looked like this:

| protocol | LDA | MLP |
|---|---|---|
| `random` | 0.5836 | 0.9445 |
| `time_blocked` | 0.5774 | 0.8611 |
| `trial_holdout` | 0.5765 | 0.8455 |
| `subject_holdout` | 0.4864 | 0.4790 |

Both ladders still descend — `subject_holdout` is the hardest question for
both models here too. But the two models tell different stories about *why*
`random` looks easy, and this is where the leakage this project set out to
measure actually shows up:

**LDA barely responds to the split protocol.** Its first three numbers span
0.5765–0.5836, a 0.7-point range — the model can't really tell `random` from
`time_blocked` from `trial_holdout`. Only `subject_holdout` moves it, down to
0.4864. **MLP shows a large, structured drop at every step** — 0.9445 →
0.8611 → 0.8455 → 0.4790.

This is not a coincidence and it's the reason this repository runs both
models rather than one. Random-split leakage works by letting a model
memorise near-duplicate neighbouring windows and recall them at test time.
LDA is linear and high-bias — it fits a global decision boundary and has no
mechanism to memorise individual training points, so it can't exploit that
leakage even when it's there. The MLP can. **An LDA-only run would have
reported an almost-flat ladder and made this repository's leakage claim look
like it doesn't hold on real data — when in fact the leakage is present, just
invisible to a model that can't exploit it.** The gap between the two models'
`random`-vs-`time_blocked` drop (0.7 points for LDA, 8.3 points for MLP) is
itself evidence for the memorisation mechanism.

That 8.3-point MLP gap is the baseline number, though — measured before the
onset confound below was controlled for. Once it is, the same gap shrinks to
2.3 points (0.9913 → 0.9679, headline table above). The leakage this
repository was built to measure is real, but on this dataset it is a small
effect next to cross-subject collapse, and part of what first looked like
leakage was actually the onset artefact below.

### `time_blocked`'s per-fold numbers, and the onset finding

The `time_blocked` mean hides real structure. Per fold (fold 0 = the first
1/5 of every recording, fold 4 = the last):

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| LDA | 0.311 | 0.644 | 0.651 | 0.643 | 0.638 |
| MLP | 0.448 | 0.958 | 0.975 | 0.971 | 0.953 |

Fold 0 collapses relative to every other fold, for both models, before and
after the `time_blocked` fold-tiling bug fix — so it isn't a tiling artefact.
Full per-fold values: [`results/fors_emg/time_blocked_folds.csv`](results/fors_emg/time_blocked_folds.csv).

`--drop-onset 0.2` discards the leading 20% of every recording before
windowing (identically across classes) to test this directly. Result, same
19 subjects / 5 folds, onset dropped
([`results/drop_onset_check/fors_emg/summary.csv`](results/drop_onset_check/fors_emg/summary.csv)):

| protocol | LDA (baseline → onset dropped) | MLP (baseline → onset dropped) |
|---|---|---|
| `random` | 0.5836 → 0.6481 | 0.9445 → 0.9913 |
| `time_blocked` | 0.5774 → 0.6434 | 0.8611 → 0.9679 |
| `trial_holdout` | 0.5765 → 0.6393 | 0.8455 → 0.9224 |
| `subject_holdout` | 0.4864 → 0.5452 | 0.4790 → 0.4962 |

**Reporting this honestly, in the direction it actually came out:** dropping
the onset raised accuracy on *every* protocol for *both* models — not just
`time_blocked`'s fold 0. `time_blocked`'s per-fold std collapses from 0.149 to
0.008 (LDA) and from 0.231 to 0.022 (MLP); fold 0 stops being an outlier
(LDA 0.311 → 0.645, in line with the other folds). MLP's `random`-vs-
`time_blocked` gap — the leakage number the secondary finding above rests
on — shrinks from 8.3 points to 2.3 points once the onset is removed, purely
because `time_blocked`'s fold 0 was previously testing on a disproportionately
noisy region that no other fold or protocol was as exposed to. Note that
`subject_holdout` moves comparatively little (0.4790 → 0.4962 for MLP) — the
headline cross-subject collapse is not an onset artefact; it persists almost
unchanged whether or not the onset is included.

This points to the first ~20% of each 8-second FORS-EMG recording being a
genuinely noisier ramp-up period for every protocol, not a `time_blocked`-
specific effect. **That is the opposite direction from my own 16-class sEMG
study, where discarding a fixed lead-in made results worse, not better** —
likely because that acquisition protocol's lead-in carried a real calibration
reference rather than transition noise. The two datasets were not recorded
the same way; this result should not be read as a general rule about EMG
lead-ins, only as what this specific archive does. `--drop-onset` is off by
default and was not tuned — 0.2 was chosen as one fold's width under this
repo's default `--folds 5`, before either run.

**Why the onset-dropped run finished much faster, checked rather than
assumed.** The first pass at this comparison ran ~8× faster with the onset
dropped than without, despite removing only 20% of the windows — too large a
gap to hand-wave as machine noise, so it was checked directly instead of
reported as-is:

- **Window counts are correct.** `results/fors_emg/run.json` records 182,400
  windows, `results/drop_onset_check/fors_emg/run.json` records 144,780 — a
  20.6% reduction, matching `--drop-onset 0.2` exactly. The fraction isn't
  the bug.
- **The MLP's optimiser needs far fewer iterations on the cleaner data.**
  Timing one held-out fold's fit directly: 262 iterations to converge on the
  baseline windows vs. 103 on the onset-dropped windows — the same
  ~2.5× gap that shows up in accuracy and per-fold variance is *also* what
  the optimiser sees. That's a third, independent line of evidence for the
  same conclusion, not a separate anomaly.
- **One of 20 baseline MLP fits hadn't fully converged at the original
  `max_iter=300`** (a single `ConvergenceWarning`, from `time_blocked` fold 1
  specifically) — so `max_iter` was raised to 1000 and both full experiments
  were rerun, sequentially rather than in parallel, to keep CPU contention
  out of the comparison. Both runs now finish with zero
  `ConvergenceWarning`s. Every accuracy in the tables above is from this
  rerun; none moved by more than 0.0001 from the `max_iter=300` numbers,
  since only one fit out of forty (20 folds × 2 conditions) was affected.
  The runtime gap **widened** to 34.9× under the higher cap (5.5 h vs. 9.4
  min) — exactly what a genuine convergence-speed difference predicts, since
  the extra iteration budget is spent almost entirely on the harder
  (noisier) baseline data. A bug or scheduling artefact would not have
  behaved this way.

### Autocorrelation

Lag-1 autocorrelation of the raw signal, the reason a random split leaks at
all: median 0.558 (range −0.21 to 0.94). See
[`figures/fors_emg/autocorrelation.png`](figures/fors_emg/autocorrelation.png).

**Where 0.558 sits — a hypothesis this repository does not test.** FORS-EMG is
raw sEMG: the electrode signal itself, sampled directly. Some sEMG acquisition
setups instead sample an already-rectified, low-pass-filtered envelope, with
that processing done in analog hardware or firmware before the signal ever
reaches software — a slowly-varying signal by construction, and lag-1
autocorrelations above 0.99 are typical for that kind of front-end. If
random-split leakage scales with autocorrelation the way it should (a random
split leaks because adjacent windows are near-duplicates, and that's exactly
what high autocorrelation means), then FORS-EMG's 0.558 likely sits toward the
*low* end of the leakage-risk range for sEMG acquisition generally, and the
2.3-point MLP leakage measured here is plausibly a **floor**, not a typical
value — an envelope-sampled dataset could leak considerably more under a
random split. This repository doesn't include an envelope-based dataset, so
this is a hypothesis worth flagging for future work, not a claim this repo
has evidence for.

The negative tail — some channels down to −0.21 — is unexplained here. It
could be electrode noise, a filtering artefact specific to certain channels,
or an electrode-placement effect; I don't know which, and haven't
investigated it. Stated plainly rather than guessed at.

## Quick start

No download needed for a first run — a synthetic generator with known
properties (controllable autocorrelation, controllable between-subject shift)
ships with the repo, and exists purely as an apparatus check: it confirms the
measuring pipeline responds the way it should before pointing it at real
recordings. It is not a claim about EMG.

```bash
pip install -r requirements.txt
python scripts/run_experiment.py --dataset synthetic
python scripts/make_figures.py --results results/synthetic
pytest -q
```

Expected output — accuracy falls monotonically as the question gets harder:

```
SVM — what each number answers:

  0.9962  can label seen most of this recording already
  0.9416  can label later part of a seen recording
  0.8799  can label an independently repeated attempt
  0.4625  can label a user the model has never seen
```

## Real data: FORS-EMG

Downloaded manually — see [`data/README.md`](data/README.md). `data/` is
gitignored; nothing here fetches anything over the network.

```bash
python scripts/inspect_data.py data/fors-emg              # check the layout first
python scripts/run_experiment.py --dataset fors_emg --root data/fors-emg --models lda mlp --folds 5
python scripts/run_experiment.py --dataset fors_emg --root data/fors-emg --models lda mlp --folds 5 --drop-onset 0.2
python scripts/make_figures.py --results results/fors_emg
```

The loader in `src/data/public.py` has been verified against a downloaded
copy of the archive (2026-08-20) and corrected — subject and orientation live
in directory names (`Subject<N>/<orientation>/`), not the filename.
`scripts/inspect_data.py` is the tool for re-checking this if a future
archive revision changes the layout.

**Orientation labels.** The archive's three orientation folders are
`pronation`, `supination`, and `rest`. arXiv:2409.07484's own abstract uses
that same word — "twelve hand gestures in three forearm orientations —
supination, rest, and pronation" — so `rest` is almost certainly the
anatomical-neutral middle position in the standard supination/neutral/
pronation forearm-rotation triad used elsewhere in the EMG literature (e.g.
Kohn, Smart & Jakobi, "Voluntary activation and twitch potentiation of the
elbow flexors across supinated, neutral, and pronated forearm orientations,"
*Physiological Reports* 6(1), 2018). The loader keeps the archive's own label
(`rest`) rather than relabelling it — that interpretation belongs here, in a
place a reader can check, not silently inside the parsing code. Results above
use all three orientations pooled (`orientation=None`).

## Method

- **Features** — six classical time-domain descriptors per channel (MAV, RMS,
  waveform length, zero crossings, slope sign changes, variance) over 200 ms
  windows at 50 ms steps. Deliberately conventional: the claim under test
  concerns evaluation, not representation.
- **Models** — LDA and a 3×64 MLP are run by default (`--models lda mlp`).
  RBF-SVM is implemented and available (`--models svm`) but not run on the
  full dataset here — it scales roughly quadratically and this is 182k
  windows; a small subset is fine (`--max-subjects`), the full run is not.
  LDA and MLP alone are enough to make the point: see Results above for why a
  low-capacity model is itself part of the finding, not a weaker substitute
  for a stronger one. MLP `max_iter=1000`; both full runs converge under this
  cap with zero `ConvergenceWarning`s (see Results for why an earlier,
  lower cap mattered).
- **Standardisation** — fitted on the training partition inside every fold.
  Fitting before splitting leaks test statistics and shrinks the gap being
  measured.
- **Window integrity** — windows are the unit of partitioning, never raw
  samples, so no window can appear on both sides of a split.
- **Permutation control** — `--permutations 200` retrains on shuffled training
  labels to build an empirical null. A sanity check for one fixed dataset, not
  a population-level significance test.
- **Split audit** — every fold reports how many subjects, recordings and trials
  it shares between train and test. A protocol claiming to hold out subjects
  and sharing one is producing a number that is not what it claims.

## Layout

```
src/splits.py          the four protocols + the audit  ← the point of the repo
src/features.py        windowing, time-domain features, autocorrelation
src/evaluate.py        models, metrics, permutation null
src/data/base.py       Recording: (signal, subject, gesture, trial, fs)
src/data/synthetic.py  generator with known autocorrelation and subject shift
src/data/public.py     FORS-EMG loader
scripts/               run_experiment, make_figures, inspect_data, check_monotonic
tests/                 leakage assertions + FORS-EMG path-parsing tests
```

CI runs the tests on Python 3.10 and 3.12, executes the synthetic apparatus
check end to end — not the real-data experiment, which needs the dataset
present locally and isn't downloaded by CI — and then runs
`scripts/check_monotonic.py`, which fails the build if accuracy stops falling
as the held-out question gets harder, so the ladder claim is asserted on
every push rather than left to the reader's trust in a figure.

`tests/test_splits.py` is where the correctness claims live. It asserts that
`subject_holdout` shares no subject, that `trial_holdout` shares no trial *and
does* share subjects (which is what distinguishes it), that `time_blocked`'s
folds exactly tile every recording with no window left untested or tested
twice, that every fold covers every gesture, and that `trial_holdout` raises
rather than degrades on single-trial data. `tests/test_public_data.py` pins
the FORS-EMG path-parsing rules down so a future archive-format change is
caught there instead of silently returning zero recordings.

## Limitations

- One dataset. FORS-EMG's ladder is real, but it's one dataset, one
  acquisition protocol, one set of gestures — this is not a claim that the
  effect size generalises to other sEMG archives.
- One feature family. Six classical time-domain descriptors, fixed. A learned
  representation might respond differently to the protocol change; this repo
  does not test that.
- Subject-held-out accuracy uses no calibration or domain adaptation. It is
  the uncalibrated floor, not the best achievable cross-user performance.
- The onset finding (see Results) is specific to this archive's acquisition
  protocol and should not be generalised to "discard the lead-in" as a rule.
- The envelope-vs-raw autocorrelation hypothesis (see Autocorrelation) is
  untested here — no envelope-sampled dataset is included — and should not be
  read as a result.
- A synthetic result is a property of the generator, not of EMG.

## Background

The motivation comes from a limitation in my own work: in a 16-class sEMG study
each class was represented by a single recording, so class identity was fully
confounded with recording identity and only a within-recording temporal
hold-out was possible. FORS-EMG's repeated trials across many subjects make
the rest of the ladder measurable.

## Citing the data

If you use the dataset, cite the original authors:

Rumman, U., Ferdousi, A., Hossain, M. S., Islam, M. J., Ahmad, S., Reaz,
M. B. I., & Islam, M. R. (2024). *FORS-EMG: A Novel sEMG Dataset for Hand
Gesture Recognition Across Multiple Forearm Orientations.* arXiv:2409.07484

## Licence

MIT — see [LICENSE](LICENSE). The dataset carries its own licence.
