# NBA Expected Field Goal % (xFG) Model

How likely is a given NBA shot to go in, and which players make more (or fewer) shots than the model expects?

This project builds an **expected field-goal percentage model** from every shot of the **2025-26 NBA regular season** (219,160 attempts), compares logistic regression against XGBoost, explains the model's predictions with SHAP, and uses the predictions to rank players by **shot-making** (points scored above expectation) and **shot quality** (expected points per shot).

![Expected points by shot location](images/xpts_heatmap.png)

---

## Results

Both models were evaluated on **held-out games**: shots are split by game, so no game appears in both training and testing.

| Model | Log loss ↓ | Brier score ↓ | AUC ↑ |
|---|---|---|---|
| League average (baseline) | 0.6921 | 0.2495 | 0.500 |
| Logistic regression | 0.6417 | 0.2261 | 0.659 |
| XGBoost | **0.6358** | **0.2236** | **0.666** |

XGBoost cuts log loss by **8.1%** compared with predicting the league average for every shot, versus 7.3% for logistic regression. The gap between the two models is modest, which suggests most of the signal is in shot location and shot type, and the boosted trees mainly add value by capturing non-linear effects such as the steep drop-off in FG% just outside the rim. An AUC near 0.67 is expected for location-only shot models: whether a shot goes in also depends on defender pressure and shooter skill, which this model deliberately leaves out.

![Calibration on held-out games](images/calibration.png)

Calibration matters as much as AUC here: if the model says a shot is a 40% look, it should go in about 40% of the time. Otherwise the player rankings built on it are not meaningful.

### What drives make probability

![SHAP feature importance](images/shap_importance.png)

---

## Player rankings

The model **does not know who is shooting**. It only sees where and how the shot was taken. Any difference between a player's actual points and their expected points is therefore a measure of their **shot-making skill**.

**Top 10 shot-makers, 2025-26** (minimum 300 field-goal attempts)

| Player | FGA | Points | Expected points | Points above expected / 100 shots | Expected points / shot |
|---|---|---|---|---|---|
| Luke Kennard | 443 | 589 | 469.6 | **+26.9** | 1.06 |
| Nikola Jokić | 1,132 | 1,400 | 1,167.5 | **+20.5** | 1.03 |
| Cam Spencer | 556 | 672 | 559.4 | **+20.3** | 1.01 |
| Kevin Durant | 1,375 | 1,618 | 1,351.0 | **+19.4** | 0.98 |
| Luka Garza | 357 | 467 | 399.9 | **+18.8** | 1.12 |
| Shai Gilgeous-Alexander | 1,321 | 1,577 | 1,350.6 | **+17.1** | 1.02 |
| Isaiah Joe | 542 | 675 | 587.0 | **+16.2** | 1.08 |
| Sam Merrill | 484 | 604 | 525.8 | **+16.2** | 1.09 |
| Rui Hachimura | 597 | 730 | 638.3 | **+15.4** | 1.07 |
| T.J. McConnell | 450 | 500 | 431.5 | **+15.2** | 0.96 |

---

## Key findings

1. **Volume stars create the most total value.** Kevin Durant (+267 points above expected), Nikola Jokić (+232) and Shai Gilgeous-Alexander (+226) each beat the model by over 200 points while taking more than 1,100 shots. That is far more total value than any role player in the top 10.
2. **Shot-making and shot selection are different skills.** Durant (0.98) and T.J. McConnell (0.96) take *below-average* quality shots, often contested mid-range jumpers, and still rank in the top 10 because they convert them. Luka Garza (1.12) gets high-value looks near the rim and also beats expectation.
3. **Specialist shooters top the per-shot list.** Luke Kennard, Cam Spencer, Isaiah Joe and Sam Merrill rank among the best per shot. Low volume makes their numbers noisier, but the pattern matches their reputations as elite spot-up shooters.
4. **The court map shows modern NBA shot selection.** Expected points are highest at the rim and in the corner threes, and lowest in the long mid-range.

---

## Method

**Data:** Every field-goal attempt from the 2025-26 regular season, from the NBA Stats API via [`nba_api`](https://github.com/swar/nba_api). It was pulled team by team, because the league-wide endpoint caps the number of rows it returns.

**Features**
- Shot distance and angle, computed from court coordinates
- 2PT vs 3PT
- Shot type (layup, dunk, step-back, pull-up, etc.), with rare types grouped as "Other"
- Court zone
- Period, overtime flag, and seconds left in the period
- Heaves beyond 40 feet removed

**Modeling**
- Train/test split **by game** (`GroupShuffleSplit`) to prevent leakage
- Logistic regression (standardized numeric + one-hot categorical) as an interpretable baseline
- XGBoost with native categorical support and early stopping on a validation set
- Metrics: log loss, Brier score, AUC, and a calibration curve

**Player rankings:** Every shot gets an *out-of-fold* prediction from 5-fold `GroupKFold` by game, so a player's own shots are never used to train the model that grades them. Expected points = xFG × shot value (2 or 3).

---

## Limitations and next steps

- **No defender data.** The biggest missing factor is how closely the shot was contested. Next step: merge the public 2015-16 SportVU player-tracking data (25 frames/sec for all 10 players) to add closest-defender distance and measure how much it improves the model.
- **No shot clock or game state** (score margin, home/away). These can be added by merging play-by-play data.
- **Small samples are noisy.** Players near the 300-shot minimum can rank high from variance. Adding confidence intervals (e.g., via bootstrapping) would help.
- **Field goals only.** Free throws and and-ones are not counted in shot value.

---

## Project structure

```
nba-xfg-model/
├── data/                  # downloaded data (not committed)
├── images/                # plots used in this README
├── notebooks/
│   ├── 01_explore.ipynb   # data checks and FG% by distance
│   └── 02_model.ipynb     # models, rankings, SHAP, heat map
├── src/
│   ├── fetch_shots.py     # downloads the season's shots
│   └── features.py        # feature engineering
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/TODO-your-username/nba-xfg-model.git
cd nba-xfg-model
python -m venv .venv
# Mac/Linux: source .venv/bin/activate   |   Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/fetch_shots.py
```

Then run `notebooks/01_explore.ipynb` and `notebooks/02_model.ipynb` in order.

**Tools:** Python, pandas, scikit-learn, XGBoost, SHAP, matplotlib