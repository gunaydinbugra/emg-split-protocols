# Datasets

Nothing in this repository downloads data. Both sets are fetched manually and
neither is committed — `data/` is gitignored.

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

## Ozdemir et al. (2022)

4 channels, 40 subjects, 10 gestures, 5 cycles, 2 kHz. No account needed.

<https://data.mendeley.com/datasets/ckwc76xr2z/2>

Unpack into `data/mendeley/`.

## Before the first real run

```bash
python scripts/inspect_data.py data/fors-emg
```

This prints the directory tree and a preview of one file. The loaders in
`src/data/public.py` are written from each dataset's published description
rather than a verified copy, so if the filename patterns do not match, fix
them there — `_FORS_PAT` for FORS-EMG, the two regexes in
`load_mendeley_semg` for the other.
