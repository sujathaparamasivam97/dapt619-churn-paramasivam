# Customer churn: Sujatha Paramasivam

DAPT 619 · Fall 2026 homework. Instructions: `class-material/HW_instructions.md` in the course repo.

## How to run

```bash
git clone https://github.com/sujathaparamasivam97/dapt619-churn-paramasivam.git
cd dapt619-churn-paramasivam
conda create -n churn python=3.12
conda activate churn
pip install -r requirements.txt
pytest -v
python src/app.py
```

Expected: the tests in `tests/test_raw_data.py` that check for the problems below **fail** on the raw file (one per issue); every test in `tests/test_cleaning.py` passes.

These 7 raw-data tests are expected to fail:
`test_customer_id_unique`, `test_age_is_plausible`, `test_monthly_charges_positive`, `test_total_charges_not_missing`, `test_category_labels[contract_type]`, `test_category_labels[payment_method]`, `test_cancellation_reason_does_not_leak_churn`.

The saved model (`models/churn_model.joblib`) is committed, so the app runs without retraining. To retrain: `python src/train.py`.

## 1. Data issues

The raw file has 3,020 rows and 15 columns. `clean()` in `src/cleaning.py` fixes issues 1–6 and returns 3,000 rows; issue 7 is handled in `src/train.py`. The raw file is never edited.

| # | Problem | Rows affected | How you found it | What you did about it, and why |
|---|---|---|---|---|
| 1 | Exact duplicate rows | 20 extra rows (40 rows share a `customer_id`) | `test_customer_id_unique` fails: 3,020 rows but only 3,000 unique IDs, and the repeated rows are identical | **Dropped the duplicates.** They are the same customer counted twice, which would overweight those customers in churn rates and in training. |
| 2 | `age` = 0 | 35 | `test_age_is_plausible` fails: minimum age is 0, while every other age is 18–80 | **Set to missing, then filled with the median age (49).** A 0 is a placeholder, not a real age. Only age is wrong; the rest of each row is valid, so filling keeps 35 customers' churn information instead of deleting it. The median is not pulled by extreme values. |
| 3 | Negative `monthly_charges` | 4 | `test_monthly_charges_positive` fails; for these rows `total_charges ÷ tenure_months` ≈ the positive amount (e.g. −67.09 vs 70.53) | **Took the absolute value.** The totals show the amount is right and only the sign is wrong, so flipping it recovers the true value. |
| 4 | `contract_type` written as "month-to-month" | 40 | `test_category_labels[contract_type]` fails: 4 labels instead of 3 | **Mapped to "Month-to-month".** Same category, different capitalization; left as is, these 40 customers would show up as a separate group. |
| 5 | `payment_method` "Electronic check " with a trailing space | 31 | `test_category_labels[payment_method]` fails: 5 labels instead of 4 | **Stripped spaces from every text column.** Same category; whitespace is a typing artifact. Done before removing duplicates so near-identical rows are caught. |
| 6 | Missing `total_charges` | 42 | `test_total_charges_not_missing` fails; every missing value has `tenure_months` = 0 | **Filled with 0.** These are brand-new customers who have not been billed yet, so 0 is the true value, not a guess. |
| 7 | `cancellation_reason` leaks the target | 877 (all churners) | `test_cancellation_reason_does_not_leak_churn` fails: the reason is filled for exactly the customers who churned and blank for everyone else | **Kept for exploring, dropped from the model's features.** A cancellation reason only exists after a customer leaves, so the retention team will never have it when they need a prediction. A model that used it would look perfect and be useless. |

Final `pytest -v` output:

```
pytest -v --tb=no

tests/test_cleaning.py::test_clean_removes_duplicate_rows PASSED         [  5%]
tests/test_cleaning.py::test_clean_fixes_impossible_age PASSED           [ 10%]
tests/test_cleaning.py::test_clean_makes_monthly_charges_positive PASSED [ 15%]
tests/test_cleaning.py::test_clean_standardizes_labels PASSED            [ 20%]
tests/test_cleaning.py::test_clean_fills_total_charges_for_new_customers PASSED [ 25%]
tests/test_cleaning.py::test_clean_does_not_change_its_input PASSED      [ 30%]
tests/test_raw_data.py::test_churn_is_binary PASSED                      [ 35%]
tests/test_raw_data.py::test_customer_id_unique FAILED                   [ 40%]
tests/test_raw_data.py::test_age_is_plausible FAILED                     [ 45%]
tests/test_raw_data.py::test_monthly_charges_positive FAILED             [ 50%]
tests/test_raw_data.py::test_total_charges_not_missing FAILED            [ 55%]
tests/test_raw_data.py::test_category_labels[gender-allowed0] PASSED     [ 60%]
tests/test_raw_data.py::test_category_labels[contract_type-allowed1] FAILED [ 65%]
tests/test_raw_data.py::test_category_labels[payment_method-allowed2] FAILED [ 70%]
tests/test_raw_data.py::test_category_labels[paperless_billing-allowed3] PASSED [ 75%]
tests/test_raw_data.py::test_category_labels[internet_service-allowed4] PASSED [ 80%]
tests/test_raw_data.py::test_category_labels[phone_service-allowed5] PASSED [ 85%]
tests/test_raw_data.py::test_category_labels[online_security-allowed6] PASSED [ 90%]
tests/test_raw_data.py::test_category_labels[tech_support-allowed7] PASSED [ 95%]
tests/test_raw_data.py::test_cancellation_reason_does_not_leak_churn FAILED [100%]

=========================== short test summary info ============================
FAILED tests/test_raw_data.py::test_customer_id_unique - AssertionError: 40 r...
FAILED tests/test_raw_data.py::test_age_is_plausible - AssertionError: 35 row...
FAILED tests/test_raw_data.py::test_monthly_charges_positive - AssertionError...
FAILED tests/test_raw_data.py::test_total_charges_not_missing - AssertionErro...
FAILED tests/test_raw_data.py::test_category_labels[contract_type-allowed1]
FAILED tests/test_raw_data.py::test_category_labels[payment_method-allowed2]
FAILED tests/test_raw_data.py::test_cancellation_reason_does_not_leak_churn
========================= 7 failed, 13 passed in 0.59s =========================
```

## 2. What drives churn?

All tables come from `src/explore.py` on the cleaned data (3,000 customers, overall churn rate 29%).

**Churn rate by contract type**

| contract_type | customers | churn_rate |
|---|---|---|
| Month-to-month | 1,638 | 0.439 |
| One year | 742 | 0.148 |
| Two year | 620 | 0.069 |

Month-to-month customers churn at 44%, about 6 times the rate of two-year customers (7%).

**My question: are new month-to-month customers the riskiest group?** (churn rate by contract type × tenure band)

| contract_type | tenure_band | customers | churn_rate |
|---|---|---|---|
| Month-to-month | 0-11 months | 287 | 0.711 |
| Month-to-month | 12-23 months | 260 | 0.423 |
| One year | 0-11 months | 122 | 0.393 |
| Month-to-month | 24+ months | 1,091 | 0.371 |
| Two year | 0-11 months | 98 | 0.173 |
| One year | 12-23 months | 131 | 0.137 |
| One year | 24+ months | 489 | 0.090 |
| Two year | 12-23 months | 103 | 0.078 |
| Two year | 24+ months | 419 | 0.043 |

Yes. Month-to-month customers in their first year churn at 71%, the highest of all nine groups, while two-year customers with 24+ months churn at 4%. Risk falls with both a longer contract and a longer tenure. **For the retention team:** focus offers on month-to-month customers in their first year, for example a discount to move to a one-year contract.

**Lazy query and `.explain()`**

The contract-type query, rewritten lazily from `pl.scan_csv("data/raw/churn_raw.csv")`:

```
SORT BY [descending: [true]] [col("churn_rate")]
  AGGREGATE[maintain_order: false]
    [len().alias("customers"), col("churn").mean().round().alias("churn_rate")] BY [col("contract_type")]
    FROM
     WITH_COLUMNS:
     [col("contract_type").str.strip_chars([null]).str.to_lowercase()] 
      simple π 2/2 ["contract_type", "churn"]
        UNIQUE[maintain_order: false, keep_strategy: Any] BY Some(["customer_id"])
          simple π 3/3 ["contract_type", "churn", ... 1 other column]
            Csv SCAN [data/raw/churn_raw.csv]
            PROJECT 3/15 COLUMNS
            ESTIMATED ROWS: 2478
```

**What Polars optimized:** Polars applied *projection pushdown*: because the query only uses `customer_id`, `contract_type` and `churn`, it reads just 3 of the 15 columns from the CSV (`PROJECT 3/15 COLUMNS`) instead of loading all of them.

## 3. Predicting churn

Features: all columns except `customer_id`, `churn` and `cancellation_reason` (leakage, see issue 7); text columns one-hot encoded with `.to_dummies()`, giving 26 feature columns. 3-fold stratified cross-validation, `shuffle=True`, `random_state=314`, scoring = ROC AUC. All three models ran locally.

| Model | Mean AUC (± std, 3 folds) | Time |
|---|---|---|
| Logistic regression (with StandardScaler) | 0.832 ± 0.002 | 0.10 s |
| HistGradientBoostingClassifier | 0.809 ± 0.004 | 0.60 s |
| TabICLClassifier | 0.839 ± 0.006 | 165.95 s |

**Which model would I put in front of the retention team?** Logistic regression. TabICL had the highest AUC (0.839), but its lead over logistic regression (0.832) is only 0.007, about the size of the fold-to-fold variation, while it took 166 seconds instead of 0.1 seconds, needs PyTorch plus a downloaded pretrained model, and works as a black box. Logistic regression is explainable: each feature has a weight, so the team can see *why* a customer is flagged (for example, a month-to-month contract and a short tenure raise the risk) and choose the right retention offer. It retrains in a fraction of a second whenever new data arrives, runs cheaply on any laptop or server, and is very stable across folds (± 0.002). Gradient boosting was both slower and less accurate here, so it offers no advantage. The selected model is saved with its feature columns in `models/churn_model.joblib`.

## 4. The app

`python src/app.py` opens a Gradio app at `http://127.0.0.1:7860`. The retention team enters a customer's details and gets a churn probability from the saved logistic regression model. If monthly charges are zero, negative or empty, the app shows a clear error message instead of crashing (`raise gr.Error(...)`).

**A prediction** (new month-to-month, fiber optic customer paying $85 a month):

![Prediction](screenshots/prediction.png)

**Bad input** (monthly charges = −50):

![Error message](screenshots/error.png)
