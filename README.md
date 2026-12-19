# Credit Card Fraud Detection: a time-aware, cost-aware rebuild

**Live demo:** https://credit-card-fraud-detection-sayooj.streamlit.app

A fraud detection project on the public ULB / Worldline credit card dataset (European cardholders, September 2013). It is a rebuild of an earlier accuracy-based version, redone the way a bank would evaluate it: train on earlier transactions, test on later ones, judge with metrics that suit rare fraud, and tie the alert threshold to money.

**Files:** `credit_card_fraud_detection.ipynb` (full analysis with outputs), `app.py` (Streamlit demo), `model/` (trained model), `results/metrics.json`, `sql/` (queries and build script), `bi/` (scored data and Power BI guide).

## What this project does differently

| Typical tutorial | This project |
|---|---|
| Random train/test split | **Time-based split**: first 60% of transactions train, next 20% validate, last 20% test |
| Reports accuracy | Reports **PR-AUC, precision and recall**; accuracy is shown only to explain why it misleads |
| Alert threshold fixed at 0.5 | Threshold analysed through a **cost model** (missed fraud amount plus a review cost per false alarm) |
| One model | Logistic Regression, Random Forest, LightGBM and an unsupervised Isolation Forest |
| No checks after training | **Stability across time windows** and **SHAP** explanations |
| Single point estimates | **Bootstrap confidence intervals** and a **review-cost sensitivity** table |
| Notebook only | **SQL queries**, a **Power BI guide** and a **Streamlit app** that guards against scoring training data |

## Data

- 284,807 transactions over two days, 492 flagged as fraud. After removing 1,081 exact duplicate rows: **283,726 transactions, 473 frauds (0.167%)**.
- Features `V1` to `V28` are PCA-anonymised. `Time` and `Amount` are the only original columns.
- A model that always predicts "genuine" scores **99.83% accuracy**, which is why accuracy is not used here.
- The dataset is not stored in this repository. Download `creditcard.csv` from [Zenodo](https://zenodo.org/records/7395559) (or [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)) and place it in `data/`.

| Split | Transactions | Frauds | Period (hours from start) |
|---|---|---|---|
| Train | 170,235 | 342 | 0 to 33.4 |
| Validation | 56,745 | 57 | 33.4 to 40.3 |
| Test | 56,746 | 74 | 40.3 to 48.0 |

## Results (unseen test period)

| Model | PR-AUC (validation) | PR-AUC (test) | ROC-AUC (test) |
|---|---|---|---|
| Logistic Regression | 0.753 | 0.744 | 0.981 |
| Random Forest | 0.754 | 0.804 | 0.943 |
| **LightGBM** | **0.777** | 0.780 | 0.982 |
| Isolation Forest (no labels) | n/a | 0.043 | n/a |

A random model would score about 0.001 PR-AUC. The three supervised models are close, and with only 57 validation frauds the ranking between them is not statistically solid. LightGBM was chosen on validation PR-AUC.

**Alert threshold and cost** (missed fraud costs its `Amount`; each false alarm costs an assumed review cost of 5, in the dataset's currency units):

| Setting | Alerts | Frauds caught (of 74) | False alarms | Precision | Recall | Total cost |
|---|---|---|---|---|---|---|
| No model | 0 | 0 | 0 | n/a | 0% | 7,728 |
| Threshold 0.5 | 96 | 59 | 37 | 61% | 80% | 2,583 (66.6% lower) |
| Threshold 0.795 (tuned on validation) | 64 | 54 | 10 | 84% | 73% | 2,772 (64.1% lower) |

- Both settings cut the estimated cost by about two thirds compared with having no model.
- The threshold tuned on validation did **not** beat 0.5 on the test period. The cost curve is flat over a wide range of thresholds (see `images/03_cost_vs_threshold.png`), so the choice is really a trade-off between fewer false alarms and fewer missed frauds, not a single correct answer.
- A first LightGBM run with default settings failed on this imbalanced data (validation PR-AUC about 0.09). Smaller trees, a larger minimum leaf size and L2 regularisation fixed it. The settings were chosen on the validation period only.


**How certain are these numbers?** With only 74 frauds in the test period, the figures carry wide uncertainty. 95% bootstrap intervals (1,000 resamples) at threshold 0.795:

| Measure | Estimate | 95% interval |
|---|---|---|
| PR-AUC | 0.78 | 0.69 to 0.86 |
| Recall | 73% | 64% to 83% |
| Precision | 84% | 75% to 92% |
| Cost saving vs no model | 64% | 33% to 91% |

**What if the review-cost assumption is wrong?** The threshold was re-tuned on validation for each review cost and judged on the test period:

| Review cost | Tuned threshold | Alerts | Frauds caught | False alarms | Saving (tuned) | Saving (fixed 0.5) |
|---|---|---|---|---|---|---|
| 1 | 0.015 | 953 | 62 | 891 | 58% | 68% |
| 2 | 0.795 | 64 | 54 | 10 | 64% | 68% |
| 5 | 0.795 | 64 | 54 | 10 | 64% | 67% |
| 10 | 0.795 | 64 | 54 | 10 | 64% | 64% |
| 20 | 0.795 | 64 | 54 | 10 | 62% | 59% |
| 50 | 0.885 | 60 | 52 | 8 | 59% | 45% |

With the tuned threshold the model saves about 58% to 65% across review costs from 1 to 50. Tuning helps most when reviews are expensive. When reviews are cheap, a validation-tuned threshold can overshoot on this small test set and do worse than a plain 0.5, so the threshold is a trade-off to discuss, not a single right answer.

**Stability over time.** The same model scored on three consecutive windows of the validation and test periods:

| Window | Frauds | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| 1 | 34 | 0.771 | 76% | 79% |
| 2 | 54 | 0.829 | 78% | 89% |
| 3 | 43 | 0.721 | 67% | 78% |

Performance dipped in the last window. With a few dozen frauds per window this is a warning sign to watch, not proof of drift.

**Isolation Forest** trained without labels found 35 of the 74 test frauds in its top 1% most unusual transactions. It is much weaker than the supervised models on known fraud, but it does not depend on labels, so it is useful as a second opinion for new fraud types.

**Explainability.** SHAP ranks `V14`, `V4`, `V8`, `V22` and `V12` as the most influential features, followed by `log_amount`. Because the `V` features are anonymised, most of them cannot be translated into business reasons.

## SQL analysis

`sql/queries.sql` holds six queries (aggregation, CASE expressions, a CTE with window functions). Run `python sql/build_db.py` to load `bi/scored_transactions.csv` into SQLite and print every result. Findings on the unseen test period unless stated:

- **Outcomes:** 54 frauds caught, 20 missed, 10 false alarms. Those 10 false alarms still involve genuine transactions worth about 27,400 in total, so a few large genuine payments get flagged.
- **Small amounts hold most fraud:** transactions under 10 contain 44 of the 74 test frauds, and the model catches 80% of them. The 10 to 50 band has the weakest catch rate (40%, 4 of 10).
- **Hours:** across the whole dataset the fraud rate peaks at hour 2 (about 145 frauds per 10,000 transactions) and hour 4 (about 104), far above most other hours.
- **Fraud value is concentrated:** a single hour (hour 11 from the start) holds about a quarter of all fraud value.
- **Biggest misses:** the two largest missed frauds (about 1,097 and 634) were scored below 0.02, so the model was not close on them. These are worth a manual review in a real setting.

## Power BI dashboard

`bi/POWER_BI_GUIDE.md` gives step-by-step instructions, ready-made DAX measures and a check that the cards match the notebook. The dashboard file itself is not included; build it from the guide and add screenshots here.

## Charts

![EDA](images/01_eda.png)
![Precision-recall curves](images/02_pr_curves.png)
![Cost vs threshold](images/03_cost_vs_threshold.png)
![Stability](images/04_stability.png)
![Cost sensitivity](images/06_cost_sensitivity.png)
![SHAP](images/05_shap_summary.png)

## Run it

```
pip install -r requirements.txt            # enough for the app
streamlit run app.py                       # interactive demo

pip install -r requirements-notebook.txt   # needed to re-run the analysis
# put creditcard.csv in data/
jupyter notebook credit_card_fraud_detection.ipynb     # about 2 minutes
```

The app scores a demo sample (or your own CSV with `Time`, `V1` to `V28` and `Amount`) and lets you move the alert threshold to see precision, recall, false alarms and cost change. If you upload the full `creditcard.csv`, it warns that 80% of the rows come from the period the model was trained on and scores only the unseen test period by default (about 55 of 75 frauds caught, because the raw file still contains the duplicate rows that the notebook removes). Scoring training data would make the model look much better than it is.

```
python sql/build_db.py   # optional: runs the SQL queries (needs bi/scored_transactions.csv)
```

## Limitations

- The data is from 2013 and covers two days, so it does not reflect today's fraud, including online, real-time and new attack types.
- Features are anonymised, so most model decisions cannot be explained in business terms.
- The review cost is an assumption. The currency of `Amount` is not stated in the dataset.
- The test period holds only 74 frauds, so every figure above carries noticeable uncertainty.
- The demo sample in `data/demo_transactions.csv` keeps all test frauds but only about 5% of genuine transactions, so its fraud rate and false-alarm count are not realistic.
- A production system would need monitoring, regular retraining and human review.

## Tools

Python, Pandas, NumPy, Scikit-Learn, LightGBM, SHAP, Matplotlib, Seaborn, Streamlit

## Credits

Dataset: Dal Pozzolo, Caelen, Johnson and Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification* (2015). Provided by Worldline and the Machine Learning Group of ULB.
