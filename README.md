# EPL Match Outcome Prediction

Predicting English Premier League match results (home win / draw / away win) from
**pre-match team form only** — no statistics from the match being predicted.

Built as a university data mining project (AI306, University of Prince Mugrin).

---

## Problem framing

Most football prediction tutorials use shots, possession, and cards to predict the
result of the same match those statistics came from. That is target leakage: those
numbers only exist once the match has been played.

This project fixes the timing. Every feature is computed from each team's **earlier
matches only**, so the model uses nothing that would be unavailable an hour before
kickoff. That makes the task harder and the accuracy lower — but the setup is honest.

---

## Dataset

- Source: Kaggle EPL match data (`premfull2024_25.csv`, included in `data/`)
- **90 matches, 16 August – 27 October 2024** — a partial-season snapshot covering
  roughly the first ten matchweeks, not a full 380-match season
- 188 raw columns, 20 teams
- 80 matches used for modelling after removing rows where either team had no prior
  match history in the file

Class balance after filtering: 33 home wins, 23 draws, 24 away wins.

---

## Pipeline

| Stage | What happens |
|---|---|
| Cleaning | Team names normalised (e.g. `Manchester Utd` → `Manchester United`), dates parsed, target derived from `HomeGoals` / `AwayGoals` |
| Data-quality fix | The away-statistics block was misaligned in the raw CSV; 65 rows were reassigned, bringing goals-for/goals-against alignment to 100% |
| Feature engineering | 21 rolling pre-match features from prior matches: average goals for/against, win and draw rates, shots for/against, form points over the last 5 matches, plus home-minus-away difference features |
| Validation | Chronological 80/20 split (64 train / 16 test) — no random shuffling — plus `TimeSeriesSplit` cross-validation on the training set |
| Models | Decision Tree, Random Forest, KNN, Logistic Regression, each inside a scikit-learn pipeline with median imputation and scaling where required |
| Evaluation | Accuracy, macro precision/recall/F1, weighted F1, confusion matrices. Macro F1 is the headline metric since all three outcomes matter |

---

## Results

Hold-out test set (16 matches):

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.6250** | 0.6571 | 0.6667 | **0.6128** | 0.6263 |
| Random Forest | 0.5000 | 0.5139 | 0.5000 | 0.4683 | 0.4940 |
| KNN | 0.4375 | 0.3667 | 0.4583 | 0.3761 | 0.3974 |
| Decision Tree | 0.3750 | 0.2750 | 0.2917 | 0.2824 | 0.3681 |

Worth noting: **Random Forest won the time-series cross-validation** (0.3779 mean macro
F1) while Logistic Regression came third (0.2495). The ranking flipped on the hold-out
set. With 16 test matches that is exactly what you would expect — the gap between the
two results is a sample-size artefact, not evidence that one model is better.

Feature importance points at goal-difference, shot-difference, and recent-form
variables, which matches football intuition.

---

## Selected figures

**Chronological train/test split.** The first 64 matches train, the last 16 test. No
shuffling, so no future match ever informs a past prediction.

![Chronological train/test split](assets/train_test_timeline.png)

**Engineered feature correlations.** The 21 pre-match features, showing the expected
block structure between home, away, and difference variables.

![Feature correlation heatmap](assets/feature_correlation_heatmap.png)

**Hold-out performance across all four models.**

![Hold-out metrics by model](assets/holdout_all_metrics.png)

**Time-series cross-validation.** Note that the ranking here disagrees with the
hold-out table above — Random Forest leads on CV, Logistic Regression on the test
split. With 16 test matches, that disagreement is expected.

![Time-series CV macro F1](assets/timeseries_cv_macro_f1.png)

**Confusion matrix for the best hold-out model.** Draws were separated well in this
split; away wins were the hardest class.

![Confusion matrix, Logistic Regression](assets/confusion_matrix_logistic_regression.png)

All 28 figures are regenerated into `outputs/plots/` whenever the script runs.

---

## Limitations

Stated plainly, because they matter more than the accuracy number:

- **16 matches in the test set.** Any metric computed on that is noisy. Treat the
  figures above as directional, not as a measured skill level.
- Single partial season. No multi-season data, so form features are built from a
  short history and early-season rows are thin.
- No injuries, lineups, rest days, weather, or betting-market odds — all of which
  carry real signal.
- Shot features are historical averages. They describe past matches, not the one
  being predicted, which is the point, but it limits how much they can say.

---

## Running it

```bash
git clone https://github.com/Ab-w34/epl-match-outcome-prediction.git
cd epl-match-outcome-prediction
pip install -r requirements.txt
python src/epl_match_prediction.py
```

Outputs (25 plots, metric tables, per-model confusion matrices and classification
reports) are written to `outputs/`, which is gitignored.

The script resolves the dataset path automatically and also runs in Google Colab if
you upload the CSV to the file panel.

---

## Repository layout

```
├── assets/                      # figures embedded in this README
├── data/
│   └── premfull2024_25.csv      # dataset (81 KB)
├── notebook/
│   └── epl_match_prediction.ipynb
├── src/
│   └── epl_match_prediction.py
├── requirements.txt
└── README.md
```

---

## Attribution

Team project completed by three students.

My contributions:

- Data cleaning and team-name normalisation, including the away-statistics
  realignment fix
- Feature engineering — the 21 rolling pre-match features and the difference
  variables derived from them
- Validation strategy — chronological train/test split and `TimeSeriesSplit`
  cross-validation
- Evaluation — metric selection, macro-averaged scoring, and confusion-matrix
  analysis

Modelling, exploratory visualisation, and the written report were handled by other
team members.

---

## Tech

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn.
