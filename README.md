# Golden AI Epoch — Radar Bird-Group Classification (TNO AI Cup 2026)

Classification of avian radar tracks from a Robin Radar MAX system at Eemshaven
into **nine groups**: Birds of Prey, Clutter, Cormorants, Ducks, Geese, Gulls,
Pigeons, Songbirds, Waders.

Each track is a sequence of 1 Hz detections (position, altitude, radar
cross-section). The task is multi-class probability assignment per track,
scored by **macro-averaged mAP** (mean average precision across the nine
classes, so minority classes count as much as common ones).

---

## TL;DR

- **Weights / artifacts:** see [Model artifacts](#model-artifacts) below.

---

## Why this problem is hard

The classifier cannot see wingbeats. At 1 Hz the Nyquist limit is 0.5 Hz, and
every bird's wingbeat frequency is well above that, so direct flap-rate
extraction is impossible. Discrimination instead relies on:

- **Median RCS** as a body-size proxy (separates the size extremes — Songbirds
  vs Geese — across a ~20 dB range).
- **Airspeed**, not groundspeed. Wind at Eemshaven adds ±5–10 m/s of bias, so
  groundspeed is unreliable; airspeed sorts the birds into three speed tiers.
- **Trajectory geometry** (sinuosity, turn-rate structure) — raptors thermal in
  tight circles, pigeons fly dead straight.
- **RCS time-series statistics** (variance, CV, autocorrelation at 5–30 s lags)
  that capture flap-glide vs continuous-flapping flight modes.

Two structural challenges shaped the whole design:

1. **Distribution shift across seasons.** Train and test cover different months.
   Any feature that encodes the calendar (migration heading, tide state, raw
   wind, spatial sector) leaks the recording session rather than the bird, so
   we validate with **Leave-One-Date-Out (LODO)** and explicitly screen
   features for temporal stability.
2. **Severe class imbalance.** Minority classes (Cormorants, Ducks) have very
   few tracks but count fully in macro-mAP. We correct the output-space label
   shift with **post-hoc ecological priors** rather than touching the features.

---

## Architecture

The pipeline has four stages: **features → models → ecological prior → ensemble.**

### 1. Feature engineering (`src/features/`)

| Module | Produces |
|---|---|
| `kinematics.py` | Speed tiers (airspeed + wind-residualized groundspeed), trajectory shape (sinuosity, fractal dimension, turn-rate stats), altitude behaviour, climb/accel statistics |
| `rcs.py` | RCS body-size summaries (residualized percentiles) and dynamics (CV, spectral entropy, autocorrelation — flap-glide detectors) |
| `weather.py` | Wind fields used **only** to residualize kinematics, not fed raw to the model |
| `tidal.py` | Tidal context (built but **excluded** from the model — calendar proxy) |
| `privileged.py` | Radar's own size/flock estimates (privileged side-information) |
| `build_features.py` | Orchestrates the above into versioned `train/test_features.csv` |
| `post_process.py` | Feature-set assembly / cleanup |

Wind enters the model only **indirectly**: kinematic features are residualized
against wind so a training-set bird and a test-set bird of the same species look
similar in feature space regardless of the day's weather. This matters
especially for TabPFN, whose similarity kernel treats every feature as an axis.

**Feature selection.** A separate audit toolkit scores every candidate feature
on three axes — class separability (Kruskal–Wallis), temporal stability
(within-date vs within-class variance, plus train/test KS shift), and
redundancy (correlation clustering) — then selects a TabPFN-sized set of
~40–50 orthogonal features. The count matters: tree models tolerate redundant
columns, but TabPFN's attention budget is diluted by them.

### 2. Base models (`src/models/`)

- **Gradient-boosted trees:** `lgbm.py`, `catboost.py`, `xgb.py`
- **In-context transformer:** `tabpfn_normal.py`, plus `tabpfn_ensemble.py` and
  `tabpfn_pseudo.py` (pseudo-label variant)
- **Auxiliary:** `flock_size_regressor.py` (predicts flock size as a feature),
  `tabebm.py`
- **Combiner:** `ensemble.py`

TabPFN and LightGBM are deliberately diverse: GBMs make greedy axis-aligned
splits; TabPFN does global attention-based in-context learning. Their errors
decorrelate, which is what makes the ensemble pay off.

### 3. Ecological priors (`src/models/ecological_priors.py`)

A **post-hoc, output-space** correction. The model is trained as a pure "flight
physics engine" — it learns *how a bird flies* — and the prior reweights the
predicted probabilities toward plausible seasonal class composition (*how many
of each bird are actually aloft*). Because this is applied after the model, it
never contaminates feature selection or importance metrics.

### 4. Ensemble (`src/models/ensemble.py`)

Base-model probabilities are combined by **rank-averaging** (each model's
per-class probabilities converted to ranks, then blended), which is robust to
the different calibration of trees vs transformer. The ecological prior is
applied to the blended output.

### Validation (`src/utils/cv.py`)

All evaluation is **Leave-One-Date-Out**: train on all recording dates but one,
predict the held-out date, repeat. We report **fold-averaged** macro-mAP (each
date weighted equally) — the metric that best reflects generalization to unseen
sessions and the number quoted throughout.

---

## Repository layout
golden_ai_epoch/
├── data/                 # raw train.csv / test.csv (not committed; see below)
├── features/             # versioned engineered feature tables
├── audit_report/         # feature-audit outputs (separability, shift, redundancy)
├── selected_features/    # chosen feature sets (JSON)
├── models/               # versioned model outputs + submissions
├── submissions/          # final submission CSVs
├── src/
│   ├── features/         # feature engineering (see table above)
│   ├── models/           # base models, priors, ensemble
│   ├── analysis/         # feature audit / selection toolkit
│   ├── scripts/          # entry-point runners
│   └── utils/            # cv (LODO), correlation_pruning, versioning, logging
├── README.md
└── .gitignore

---

## Reproducing our submission

### Environment
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt  # <!-- ADD a requirements.txt; pin tabpfn version -->
```

### Data
Place the competition `train.csv` and `test.csv` in `data/`. (They are excluded
from the repo via `.gitignore`.)

### Run
```bash
# 1. Build features
python -m src.features.build_features

# 2. Train best model + produce submission   <!-- adjust to your real entry point -->
python -m src.models.tabpfn_normal --lodo --lgbm-sub models/lgbm_v1/5/submission.csv

# 3. Final submission is written to models/<run>/submission_ensemble.csv
```

---

## Model artifacts

> **Note on "model weights" for a TabPFN entry.** TabPFN is a pretrained
> transformer that performs *in-context learning*: it does not learn new weights
> on our data — at inference it conditions on our training rows. The large weight
> file is the public TabPFN v2.5 checkpoint, identical for everyone. The
> reproducible artifact is therefore either (a) a **pickled fitted classifier**
> that embeds our conditioning set + config, or (b) the **public checkpoint
> version + our code + `train.csv`**. Where our entry uses LightGBM/CatBoost/XGB,
> those boosters *are* genuine trained-weight files.


---

## Acknowledgements
Radar data courtesy of TNO / AI Cup 2026. Robin Radar MAX system, Eemshaven.