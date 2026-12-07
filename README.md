# AI-Model-Development-and-Building-Tuwaiq
# Customer Next-Month Spending — Supervised Learning Projects

Two projects on the same e-commerce data, comparing the standard scikit-learn algorithms:

| Project | Task | Target | Notebook |
|---|---|---|---|
| High-Spender Prediction | Classification | `high_spender_next_month` (October net spend > 250 SAR) | `Classification_Project.ipynb` |
| Next-Month Spend Prediction | Regression | `october_net_spend` (SAR) | `Regression_Project.ipynb` |

## Data
- `customer_profiles_challenge.csv` — 420 customers (city, loyalty tier, age, income, app sessions, ...)
- `customer_transactions_challenge.csv` — 4,887 orders (date, category, subtotal, discount, refund, status, ...)

Features come from June–September 2026 behaviour plus the profile; the target comes from October orders only (no October information in X).

## Method
EDA and data-quality report → cleaning → net-spend definition → feature engineering (RFM, order values, discounts, returns, time windows, profile) → leakage audit → 80/20 split → scikit-learn Pipelines (imputation, scaling, one-hot) → GridSearchCV (5-fold) → test-set evaluation + repeated-CV stability check.

## Classification results (84 test customers)
Models: Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, SVC, Naive Bayes.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.714 | 0.730 | 0.659 | 0.692 | 0.796 |
| SVC | 0.702 | 0.722 | 0.634 | 0.675 | 0.789 |
| KNN | 0.702 | 0.722 | 0.634 | 0.675 | 0.769 |
| Naive Bayes | 0.679 | 0.750 | 0.512 | 0.609 | 0.769 |
| Gradient Boosting | 0.702 | 0.711 | 0.659 | 0.684 | 0.762 |
| Random Forest | 0.690 | 0.703 | 0.634 | 0.667 | 0.762 |
| Decision Tree | 0.655 | 0.714 | 0.488 | 0.580 | 0.705 |

**Best: Logistic Regression** — the signal is mostly linear and the dataset is small, so a regularised linear model beats flexible ones.

## Regression results (84 test customers)
Models: Linear Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, SVR.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **SVR** | 168.6 | 237.4 | 0.498 |
| Gradient Boosting | 202.2 | 255.0 | 0.421 |
| Random Forest | 204.9 | 272.5 | 0.339 |
| Linear Regression | 214.3 | 280.3 | 0.300 |
| KNN | 209.6 | 281.2 | 0.296 |
| Decision Tree | 210.2 | 283.9 | 0.282 |

**Best: SVR** — its epsilon-insensitive loss is robust to a few very large spenders. Repeated-CV R² is about 0.31, so the test R² is on the optimistic side.

## Conclusion
Past spending is the main predictor in both tasks. Simple, regularised models win on this small dataset; differences between the top models are within CV noise. Limitation: loyalty tier, tickets and sessions are assumed to be measured at the cutoff date.

## Run
Put the two CSV files next to the notebooks, then:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```
Run all cells (or open in Google Colab).
