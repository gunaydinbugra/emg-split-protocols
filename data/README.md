# Datasets

Nothing in this repository downloads data. FORS-EMG is fetched manually and
not committed — `data/` is gitignored.

## FORS-EMG

8 channels, 19 subjects, 12 gestures, 5 trials, three forearm orientations,
985 Hz.

<https://www.kaggle.com/datasets/ummerummanchaity/fors-emg-a-novel-semg-dataset>

Requires a Kaggle account. Either download the archive from the browser, or:

```bash
pip install kaggle          # then place kaggle.json in ~/.kaggle/
kaggle datasets download -d ummerummanchaity/fors-emg-a-novel-semg-dataset \
  -p data/fors-emg --unzip
```

## Before the first real run

```bash
python scripts/inspect_data.py data/fors-emg
```

This prints the directory tree and a preview of one file. The loader in
`src/data/public.py` has been verified against a downloaded copy of the
archive — subject and orientation come from directory names
(`Subject<N>/<orientation>/`), not the filename. If a future archive revision
changes the layout, `inspect_data.py` is the tool for checking what changed
before touching `_parse_fors_path`.
