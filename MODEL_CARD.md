# Model Card: Malligai Fibernet Customer Churn Predictor

## 1. What the model does
This model predicts which Malligai Fibernet (MFN) broadband customers are likely to discontinue their subscription (`churned = 1`) in the following month. Its goal is to help Ms. Revathi's retention team prioritize proactive phone calls with retention offers before customers leave. The recommended model is **Balanced Logistic Regression** (`LogisticRegression(max_iter=1000, class_weight="balanced")`) wrapped in a `scikit-learn` preprocessing `Pipeline`.

## 2. Data
The dataset (`data/customers.csv`) contains 621 raw customer records from 3 urban town areas and 4 rural blocks around Madurai. After applying the 8 cleaning rules in `prep.py` (stripping spaces, standardizing case, parsing fees, dropping 5 missing/invalid `churned` labels, removing 12 duplicate `customer_id` rows, and dropping 4 rows with empty or non-positive `tenure_months`), 600 clean customer records remain with an overall churn rate of **26.3%** (158 churners) and **31** missing `avg_speed_mbps` values.

Data is split using a stratified 75/25 split (`random_state=42`): **450 training rows** and **150 testing rows** (40 churners). Features used are 6 numeric columns (`tenure_months`, `monthly_fee`, `avg_speed_mbps`, `outages_last_3m`, `support_calls_last_3m`, `late_payments_last_6m`) and 2 categorical columns (`plan`, `payment_mode`). Missing speeds are imputed using the **training median only** inside the `Pipeline`, followed by `StandardScaler` and `OneHotEncoder(handle_unknown="ignore")`. `customer_id`, `area`, and `area_type` are excluded by company policy so offers do not depend on location, and `final_bill_raised` is excluded because it causes data leakage.

## 3. Results
All models were evaluated on the held-out 150-row test set (`[[TN, FP], [FN, TP]]`):

| Model | Accuracy | Precision | Recall | F1 | Confusion `[[TN, FP], [FN, TP]]` |
| --- | --- | --- | --- | --- | --- |
| `baseline` (`DummyClassifier`) | 0.733 | 0.000 | 0.000 | 0.000 | `[[110, 0], [40, 0]]` |
| `logistic` | 0.800 | 0.750 | 0.375 | 0.500 | `[[105, 5], [25, 15]]` |
| `logistic_balanced` (Recommended) | 0.680 | 0.429 | 0.600 | 0.500 | `[[78, 32], [16, 24]]` |
| `tree` (`max_depth=4`) | 0.747 | 0.571 | 0.200 | 0.296 | `[[104, 6], [32, 8]]` |
| `leakage` (`logistic` + `final_bill_raised`) | 0.993 | 1.000 | 0.975 | 0.987 | `[[110, 0], [1, 39]]` |

* **5-fold Cross-Validation F1 (`logistic_balanced`, training rows only)**: **0.527 ± 0.055**.
* **Business relevance & model choice**: A retention phone call costs about **₹50**, whereas losing a customer costs roughly **₹8,388 per year** (₹699 × 12). Although `baseline` achieves 73.3% accuracy by predicting zero churners and standard `logistic` achieves 80.0% accuracy, they catch only **0/40** and **15/40** churners respectively. `logistic_balanced` catches **24/40** churners (**recall = 0.600**) while trading off 32 false-positive calls (32 × ₹50 = ₹1,600) to avoid missing 9 extra leavers (9 × ₹8,388 = ₹75,492 potential saved revenue).
* **Data leakage warning**: Adding `final_bill_raised` artificially inflates test accuracy to **0.993** (F1 **0.987**). A final bill is generated only when an account closes, so it is unavailable ahead of time when MFN needs to make a retention call. It must never be used in production.

## 4. Fairness check
Evaluating `logistic_balanced` across `area_type` on the 150 test customers (without passing `area_type` as a feature):

| Group | Customers | Actual Churn % | Predicted Churn % | Recall |
| --- | --- | --- | --- | --- |
| Rural | 68 | 26.5% | 36.8% | 0.500 |
| Urban | 82 | 26.8% | 37.8% | 0.682 |

Even though `area_type` is excluded from training features, Rural recall (**0.500**) is notably lower than Urban recall (**0.682**) despite nearly identical actual churn rates (26.5% vs. 26.8%). This disparity can occur through proxy features—for example, differences in `payment_mode` (Cash vs. AutoPay), `avg_speed_mbps`, outage patterns, or missing router speed reports in rural blocks. MFN should monitor per-area recall regularly, improve rural router speed reporting, and ensure retention outreach campaigns also cover rural blocks fairly.

## 5. Limitations and safe use
* **Small dataset**: Only 600 clean rows (150 test rows) are available, so metrics have natural variance (CV F1 ± 0.055).
* **Missing telemetry**: 31 customers lack `avg_speed_mbps`, and customer satisfaction/competitor pricing data is absent.
* **What the model must NOT be used for**: This model must **never** be used to automatically disconnect customers, deny service, increase prices, charge deposits, or penalize customers based on `area_type` or `payment_mode`. Predictions are advisory only and must be reviewed by support staff for friendly retention outreach.
