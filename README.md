# Traffic Volume Prediction

Traffic volume forecasting from weather and time-of-day data, built for MachineHack's [Great Indian Hiring Hackathon 2024](https://machinehack.com/hackathons/the_great_indian_hiring_hackathon_2024/leaderboard) — **placed Top 10** on the leaderboard.

## Table of Contents

- [About The Project](#about-the-project)
- [Approach](#approach)
- [Results](#results)
- [Built With](#built-with)
- [Getting Started](#getting-started)
- [Roadmap](#roadmap)
- [License](#license)

## About The Project

The task: given weather conditions (temperature, rainfall, snowfall, cloud cover) and a timestamp, predict traffic volume. The signal isn't in the raw features so much as in how time is encoded — hour-of-day and day-of-week matter far more to traffic than any linear timestamp value, and naively feeding a linear time feature into a model throws that structure away.

## Architecture

```mermaid
flowchart LR
    A[Raw train/test CSVs\nweather + timestamp + traffic volume] --> B["Clean\ndrop sensor-fault outliers\n(temp / rainfall / snowfall)"]
    B --> C["Engineer cyclical time features\nhour, weekday, day-of-year -> sin/cos pairs\n+ is_weekend, one-hot weather"]
    C --> D["Feature selection\nXGBRegressor + RFECV, 5-fold CV, scored on R2"]
    D --> E["Top-7 selected features\n(all time-derived)"]
    E --> F["Final model\nCatBoostRegressor"]
    F --> G[Leaderboard predictions]
```

This is a standard tabular ML pipeline shape (clean → engineer → select → fit), not a novel architecture — what's specific to this project is which step the real work landed in: feature selection, not model choice. Swapping the final estimator (CatBoost vs. XGBoost vs. anything else) barely moved the needle next to getting the time encoding right.

## Approach

1. **Cleaning** — dropped rows with physically implausible sensor readings (e.g. temperature below freezing-in-Kelvin territory that's clearly a sensor fault, rainfall/snowfall outliers beyond plausible hourly totals).
2. **Cyclical time encoding** — hour-of-day and weekday aren't linear quantities (23:00 is one hour from 00:00, not 23 hours away), so both are encoded as `sin`/`cos` pairs rather than raw integers, alongside day-of-year cyclical features and a binary `is_weekend` flag.
3. **Feature selection via RFECV** — recursive feature elimination with 5-fold cross-validation, scored on R², using an `XGBRegressor` as the estimator. This is doing real work here, not just trimming noise: it's what identifies that the cyclical time features dominate over the raw weather readings for this target.
4. **Final model: CatBoost** — the top-7 RFECV-selected features (all time-derived: month, hour, weekday, and their cyclical encodings, plus day-of-year) are used to train a `CatBoostRegressor`, whose predictions are what's actually submitted to the leaderboard. XGBoost's role here is feature selection and internal validation, not the final prediction model — it's a different, more accurate story than "an XGBoost model," which is what earlier versions of this README (and this profile) said.

## Results

On a held-out 20% split during the RFECV/XGBoost validation step:

- **R² = 0.944**
- **MSE ≈ 225,145**

That's the internal validation number, measured before the CatBoost step — not the same figure as the hackathon's hidden-test-set leaderboard score, which isn't published by MachineHack per-competitor. The **Top 10 placement** is the actual external, verifiable result; the R²/MSE above are reported honestly as internal validation numbers, not conflated with the leaderboard score.

## Built With

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-006ACC?style=flat-square)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=flat-square)](https://catboost.ai/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

## Getting Started

The full pipeline (cleaning → feature engineering → RFECV → CatBoost) is in [`Traffic_Volume_Hackathon.ipynb`](Traffic_Volume_Hackathon.ipynb). It was originally run in Google Colab against `Dataset/Train.csv` / `Dataset/Test.csv`; to run it locally, replace the `google.colab.drive.mount` cell with a direct path to the `Dataset/` folder in this repo and run top to bottom.

```bash
pip install pandas numpy scikit-learn xgboost catboost matplotlib seaborn
```

## Roadmap

- [ ] Report the leaderboard score itself (not just rank), if MachineHack exposes it post-competition
- [ ] Compare CatBoost against the XGBoost model directly on the same held-out split, instead of only using XGBoost for feature selection
- [ ] Turn the notebook into a scripted, reproducible pipeline (the notebook currently assumes a Colab/Drive environment)

## License

No license file is currently included in this repository.
