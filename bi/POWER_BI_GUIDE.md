# Power BI dashboard guide

Data file: `scored_transactions.csv` (283,726 rows, one per transaction).

| Column | Meaning |
|---|---|
| time_sec | Seconds since the first transaction |
| hour_of_day | Hour of day (0 is the hour of the first transaction) |
| amount | Transaction amount |
| is_fraud | 1 if the transaction was fraud |
| fraud_score | Model score from 0 to 1 |
| period | train, validation or test |
| alert | 1 if the score is at or above the chosen threshold (0.795) |
| outcome | TP caught fraud, FN missed fraud, FP false alarm, TN genuine and not flagged |
| amount_band | Amount group (1_under_10 to 5_1000_plus) |

**Important:** scores for `train` and `validation` rows are in-sample, so model-performance visuals must be filtered to `period = test`. Fraud-pattern visuals (by hour, amount band) can use all rows because they only use the real `is_fraud` label.

## Steps

1. Open Power BI Desktop, choose **Get data > Text/CSV** and load `scored_transactions.csv`. Click **Transform data** and check that `is_fraud` and `alert` are whole numbers, `amount` and `fraud_score` are decimals, then **Close and apply**.
2. **Create a parameter for the review cost:** Modeling > New parameter > Numeric range, name `Review cost`, minimum 1, maximum 50, increment 1, default 5. This creates a measure `Review cost Value`.
3. Create these measures (Modeling > New measure):

```
Transactions = COUNTROWS(transactions)
Frauds = SUM(transactions[is_fraud])
Alerts = SUM(transactions[alert])
Frauds Caught = CALCULATE(COUNTROWS(transactions), transactions[outcome] = "TP")
Frauds Missed = CALCULATE(COUNTROWS(transactions), transactions[outcome] = "FN")
False Alarms = CALCULATE(COUNTROWS(transactions), transactions[outcome] = "FP")
Precision = DIVIDE([Frauds Caught], [Alerts])
Recall = DIVIDE([Frauds Caught], [Frauds Caught] + [Frauds Missed])
Fraud Rate per 10k = DIVIDE([Frauds], [Transactions]) * 10000
Missed Fraud Value = CALCULATE(SUM(transactions[amount]), transactions[outcome] = "FN")
Total Cost = [Missed Fraud Value] + [False Alarms] * 'Review cost'[Review cost Value]
No Model Cost = CALCULATE(SUM(transactions[amount]), transactions[is_fraud] = 1)
Saving % = 1 - DIVIDE([Total Cost], [No Model Cost])
```

4. **Page 1, Model performance (filter the page to period = test):** cards for Frauds Caught, Frauds Missed, False Alarms, Precision, Recall and Saving %; a donut chart of `outcome`; the `Review cost` slicer so viewers can change the assumption.
5. **Page 2, Fraud patterns (all periods):** a column chart of `Fraud Rate per 10k` by `hour_of_day`; a bar chart of `Frauds` by `amount_band`; a table of the 10 highest `fraud_score` alerts (Top N filter on `fraud_score`, with `alert` = 1 and `period` = test).
6. **Page 3, What the model misses (period = test):** `Frauds Missed` and `Missed Fraud Value` by `amount_band`, plus a table of missed frauds sorted by `amount`.
7. Add a text box on each page stating the threshold (0.795), the review-cost assumption, and that the dataset is from 2013.
8. Save as `fraud_dashboard.pbix`, take screenshots of each page for the README, and publish to the Power BI service only if you have an account that allows public sharing.

## Checks against the notebook (test period)

Frauds Caught 54, Frauds Missed 20, False Alarms 10, Precision 84%, Recall 73%. If your cards show these numbers, the dashboard is wired correctly.
