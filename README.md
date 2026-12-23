# Human activity recognition on PAMAP2: sampling rate, synchronisation and filtering

How low can the sampling rate of wearable sensors go before classical classifiers
stop recognising activities? This project compares ways to handle missing values,
downsample, align heart rate with inertial signals and filter, on the PAMAP2 dataset.

**Result.** 20 Hz with one-vs-rest logistic regression keeps the macro-F1 of 100 Hz
in leave-one-subject-out validation on 6 subjects, for one fifth of the data and an
11 kB model. On two unseen subjects the score is 0.87 for one and 0.58 for the other,
the only left-handed participant: the report explains why.

## Installation

Python 3.13 was used.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, clone into a folder with a short path: matplotlib may fail to load otherwise.

## Training

```bash
python main.py --config configs/config.yaml
```

The first run downloads PAMAP2 from the UCI repository (about 690 MB) into `data/`.
If the download fails, put the archive there by hand as `data/raw/pamap2.zip`.
The script tunes the retained model on the six development subjects, trains it and
saves it with its preprocessing in `models/best_model.pkl`.

## Inference example

```bash
python test.py --input samples/subject105_sample.dat.gz
```

The sample holds 10 s of raw signal per activity from a subject never used for
training. Neither the dataset nor training is needed: the saved model is included.
The script prints the predicted activity, its score and the true label per window.

## Experiments and tests

```bash
python run_experiments.py               # everything, about 25 minutes on 16 cores
python run_experiments.py --only e2 e6  # selected studies
python -m src.exploration --protocol-dir data/raw/PAMAP2_Dataset/Protocol --dev-subjects 101 102 103 104 106 107
pytest
```

| Name | Study |
|---|---|
| `tune` | hyperparameters, chosen inside each outer fold |
| `e1` | missing values |
| `e2`, `confusions` | sampling rate and anti-aliasing |
| `e3` | heart-rate alignment |
| `e4` | filtering |
| `e5` | different training and test rates |
| `e6` | minimum rate and costs |
| `importance` | permutation importance |
| `e7` | K-means, exploratory |
| `final_test`, `diagnosis` | the two test subjects (needs `main.py` first) |
| `sample`, `figures` | inference sample and figures |

## Structure

```
main.py, test.py, run_experiments.py   entry points
configs/config.yaml                    paths, settings, grids, selection criterion
src/data.py                            download, reading, continuous segments
src/preprocessing.py                   gaps, filters, resampling, heart-rate alignment
src/features.py                        windows and features
src/model.py, src/train.py             classifiers, grouped tuning, final training
src/evaluate.py                        metrics and paired comparisons
src/experiments.py, src/plots.py       studies E1 to E7 and figures
src/exploration.py, src/inference.py   raw data checks, prediction on raw files
tests/                                 pytest checks of the methodological rules
results/                               tables and figures produced by the code
report/, slides/                       report and presentation
```

## Data

Reiss, A. (2012). PAMAP2 Physical Activity Monitoring. UCI Machine Learning
Repository. https://doi.org/10.24432/C5NW2H
