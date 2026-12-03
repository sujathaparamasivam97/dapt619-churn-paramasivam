"""Part 3: predict churn. Run from the repo root:  python src/train.py"""
import time

import joblib
import polars.selectors as cs
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier  # if tabicl won't install, see the Google Colab note in Part 3
from cleaning import clean, load_raw

SEED = 314

df = clean(load_raw())

# step 1: build the features X (a pandas DataFrame of numbers) and the target y
#         - customer_id is just a label, churn is the answer
#         - cancellation_reason is dropped: it is only known AFTER a customer churns (target leakage)
X = (
    df.drop("customer_id", "churn", "cancellation_reason")
    .to_dummies(columns=cs.string())  # one 0/1 column per text label
    .to_pandas()
)
y = df["churn"].to_pandas()
assert X.isna().sum().sum() == 0, "models can't use missing values"
print(f"X: {X.shape[0]} rows x {X.shape[1]} feature columns")

# step 2: set up 3-fold stratified cross-validation with shuffle=True and random_state=SEED
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

# step 3: for each of the three models, run cross_val_score(..., scoring="roc_auc"),
#         and print the mean and standard deviation of the AUC and how long it took
models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
    "TabICL": TabICLClassifier(random_state=SEED),
}

print(f"\n{'Model':<22}{'Mean AUC':>10}{'Std':>8}{'Time (s)':>10}")
for name, model in models.items():
    start = time.perf_counter()
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    seconds = time.perf_counter() - start
    print(f"{name:<22}{scores.mean():>10.3f}{scores.std():>8.3f}{seconds:>10.2f}")

# step 4: fit the model you picked on all of X and y, and save it together with its feature columns,
#         so the app can line up a new customer's columns with the ones the model was trained on
chosen = models["Logistic regression"]
chosen.fit(X, y)
joblib.dump({"model": chosen, "columns": list(X.columns)}, "models/churn_model.joblib")
print("\nSaved models/churn_model.joblib (Logistic regression)")