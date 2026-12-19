# Exoplanet Finder

**How much can three measurements tell us about a possible transit?** A gradient-boosted classifier ranks Kepler signals using only orbital period, transit duration and transit depth. It reached **0.9494 validation ROC-AUC** on 1,569 signals from 987 stars held out of training.

[Walk through the notebook](baseline_classifier.ipynb) · [Run the baseline](baseline.py) · [Inspect the scores](results/validation.json)

![A full orbit and a magnified view of the dip in brightness for Kepler target KIC 2556650](results/folded-transit.png)

*The same observations folded over a 2.85236-day period. The right panel zooms in on the expected transit. These light curves are an exploratory follow-up. The classifier uses catalogue columns only.*

## From the catalogue to a validation score

1. Query the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) for Kepler Q1–Q17 DR24 threshold crossing events (`q1_q17_dr24_tce`). The [five-column snapshot](data/kepler_dr24_tce_baseline.csv) contains 20,367 signals.
2. Keep labelled rows with complete measurements. Of the 15,737 usable signals, 3,600 are planet candidates (`PC`). Astrophysical false positives (`AFP`) and non-transiting phenomena (`NTP`) form the comparison class.
3. Group by Kepler star ID before splitting. Multiple signals can come from one star, so a row-wise split could show the model the same star in training and validation.
4. Fit a histogram-based gradient boosting classifier with 100 iterations, a 0.1 learning rate and seed 42. Rank candidates by the positive-class score.

| Split | Stars | Signals | Use |
| --- | ---: | ---: | --- |
| Training | 7,891 | 12,624 | Fit the model |
| Validation | 987 | 1,569 | Compare predictions with catalogue labels |
| Test | 987 | 1,544 | Reserved for final evaluation |

## Where the baseline makes mistakes

At a 0.5 threshold the model identified 279 of 352 validation candidates, missed 73 and flagged 86 other signals. Precision was **76.44%**, recall **79.26%** and F1 **0.7782**. Average precision across thresholds was **0.7884**.

| Catalogue label | Predicted other | Predicted candidate |
| --- | ---: | ---: |
| Other | 1,131 | 86 |
| Candidate | 73 | 279 |

A high score prioritizes a signal for review. Confirming a planet requires additional evidence. The [light curve introduction](light_curve_basics.ipynb) starts with Kepler-8. The main notebook stitches three observations of KIC 2556650, masks expected transits during detrending, folds by period and computes 2,001 global and 201 local median bins.

## Reproduce the run

Use Python 3.11. The baseline reads the committed snapshot and leaves the test set unscored.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python baseline.py --save-model
python -m unittest discover -s tests -v
jupyter lab
```

The script prints JSON and optionally writes `models/baseline_v1.joblib`. Tests check label mapping, star separation and validation results on the saved snapshot. Run `python baseline.py --refresh` only to replace that snapshot with a new TAP query. Lightkurve and transit timing cells need network access to MAST and the NASA Exoplanet Archive.

**In progress** · Compare catalogue features with light-curve representations, then evaluate the selected approach on the reserved stars.
