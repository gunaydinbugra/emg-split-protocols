# Split-protocol sensitivity in sEMG gesture recognition

[![tests](https://github.com/gunaydinbugra/emg-split-protocols/actions/workflows/tests.yml/badge.svg)](https://github.com/gunaydinbugra/emg-split-protocols/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

**The same model, on the same data, reports very different accuracy depending on
how you divide train from test. This repository measures how much.**

Surface EMG papers routinely report accuracies above 95%. Many do not state how
the data was partitioned. That omission matters more than it looks, because
sEMG envelopes are heavily autocorrelated: adjacent analysis windows overlap in
content, so a randomly shuffled test set is partly made of near-copies of the
training set.

This repository runs one pipeline under four partitioning protocols and reports
all four numbers side by side, with the property each one actually establishes.

![protocol ladder](figures/synthetic/protocol_ladder.png)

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

## Quick start

No download needed for the first run. A synthetic generator with known
properties (controllable autocorrelation, controllable between-subject shift)
ships with the repo:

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

The synthetic data is not a claim about EMG. It is a test that the measuring
apparatus responds the way it should before it is pointed at real recordings.

## Real datasets

Two public datasets, downloaded manually — see [`data/README.md`](data/README.md).

| Dataset | Channels | Subjects | Gestures | Trials | `fs` |
|---|---|---|---|---|---|
| [FORS-EMG](https://www.kaggle.com/datasets/ummerummanchaity/fors-emg-a-novel-semg-dataset) (Rumman et al., 2024) | 8 | 19 | 12 | 5 | 985 Hz |
| [Ozdemir et al., 2022](https://data.mendeley.com/datasets/ckwc76xr2z/2) | 4 | 40 | 10 | 5 | 2 kHz |

```bash
python scripts/inspect_data.py data/fors-emg        # check the layout first
python scripts/run_experiment.py --dataset fors_emg --root data/fors-emg
python scripts/run_experiment.py --dataset mendeley_semg --root data/mendeley
```

> The loaders in `src/data/public.py` are written against each dataset's
> published description. FORS-EMG's has been verified against a downloaded
> copy (2026-08-20) and corrected — subject/orientation live in directory
> names, not the filename. Mendeley's is not yet verified. `inspect_data.py`
> prints the tree and a file preview so the filename patterns can be checked.

**FORS-EMG orientation labels.** The archive's three orientation folders are
`pronation`, `supination`, and `rest`. arXiv:2409.07484's own abstract uses
that same word — "twelve hand gestures in three forearm orientations —
supination, rest, and pronation" — so `rest` is almost certainly the
anatomical-neutral middle position in the standard supination/neutral/
pronation forearm-rotation triad used elsewhere in the EMG literature (e.g.
Kohn, Smart & Jakobi, "Voluntary activation and twitch potentiation of the
elbow flexors across supinated, neutral, and pronated forearm orientations,"
*Physiological Reports* 6(1), 2018). The
loader keeps the archive's own label (`rest`) rather than relabelling it —
that interpretation belongs here, in a place a reader can check, not silently
inside the parsing code.

## Method

- **Features** — six classical time-domain descriptors per channel (MAV, RMS,
  waveform length, zero crossings, slope sign changes, variance) over 200 ms
  windows at 50 ms steps. Deliberately conventional: the claim under test
  concerns evaluation, not representation.
- **Models** — LDA, RBF-SVM, and a 3×64 MLP. Three models rather than one, so
  the effect can be seen to be a property of the protocol and not of one
  classifier.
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
src/data/public.py     FORS-EMG and Mendeley loaders
scripts/               run_experiment, make_figures, inspect_data, check_monotonic
tests/test_splits.py   leakage assertions
```

CI runs the tests on Python 3.10 and 3.12, executes the synthetic experiment
end to end, and then runs `scripts/check_monotonic.py`, which fails the build if
accuracy stops falling as the held-out question gets harder — the headline claim
is asserted on every push rather than left to the reader's trust in a figure.

`tests/test_splits.py` is where the correctness claims live. It asserts that
`subject_holdout` shares no subject, that `trial_holdout` shares no trial *and
does* share subjects (which is what distinguishes it), that the time-blocked
held-out block is contiguous, that every fold covers every gesture, and that
`trial_holdout` raises rather than degrades on single-trial data.

## Limitations

- Feature set is fixed and classical. A learned representation might respond
  differently to the protocol change; this repo does not test that.
- `trial_holdout` on the Mendeley set is approximate — cycles are recovered by
  splitting each recording into five contiguous segments, since the published
  files concatenate them. Flagged in `meta["trial_is_approximate"]`.
- Subject-held-out accuracy here uses no calibration or domain adaptation. It
  is the uncalibrated floor, not the best achievable cross-user performance.
- A synthetic result is a property of the generator, not of EMG.

## Background

The motivation comes from a limitation in my own work: in a 16-class sEMG study
each class was represented by a single recording, so class identity was fully
confounded with recording identity and only a within-recording temporal
hold-out was possible. Public datasets with repeated trials across many
subjects make the rest of the ladder measurable.

## Citing the data

If you use the datasets, cite the original authors:

- Rumman, U., Ferdousi, A., Hossain, M. S., Islam, M. J., Ahmad, S., Reaz,
  M. B. I., & Islam, M. R. (2024). *FORS-EMG: A Novel sEMG Dataset for Hand
  Gesture Recognition Across Multiple Forearm Orientations.* arXiv:2409.07484
- Ozdemir, M. A., Kisa, D. H., Guren, O., & Akan, A. (2022). *Dataset for
  multi-channel surface electromyography (sEMG) signals of hand gestures.*
  Data in Brief, 41, 107921.

## Licence

MIT — see [LICENSE](LICENSE). The datasets carry their own licences.
