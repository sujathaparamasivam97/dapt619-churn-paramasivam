"""What should the raw data look like? Run from the repo root:  pytest -v tests/test_raw_data.py"""
import polars as pl
import pytest
from cleaning import load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# example 1: a test that passes
def test_churn_is_binary(raw):
    assert set(raw["churn"].unique()) <= {0, 1}


# example 2: a test that fails, and says how badly in its message
def test_customer_id_unique(raw):
    n = raw["customer_id"].is_duplicated().sum()
    assert n == 0, f"{n} rows share a customer_id"


# step 1: ages are plausible
def test_age_is_plausible(raw):
    n = raw.filter((pl.col("age") < 18) | (pl.col("age") > 100)).height
    assert n == 0, f"{n} rows have an age outside 18-100"


# step 2: charges make sense
def test_monthly_charges_positive(raw):
    n = raw.filter(pl.col("monthly_charges") <= 0).height
    assert n == 0, f"{n} rows have zero or negative monthly_charges"


def test_total_charges_not_missing(raw):
    n = raw["total_charges"].null_count()
    assert n == 0, f"{n} rows are missing total_charges"


# step 3: category columns only contain the labels you expect
EXPECTED_LABELS = {
    "gender": {"Male", "Female"},
    "contract_type": {"Month-to-month", "One year", "Two year"},
    "payment_method": {"Electronic check", "Mailed check", "Credit card", "Bank transfer"},
    "paperless_billing": {"Yes", "No"},
    "internet_service": {"Fiber optic", "DSL", "No"},
    "phone_service": {"Yes", "No"},
    "online_security": {"Yes", "No", "No internet service"},
    "tech_support": {"Yes", "No", "No internet service"},
}


@pytest.mark.parametrize("column, allowed", EXPECTED_LABELS.items())
def test_category_labels(raw, column, allowed):
    found = set(raw[column].drop_nulls().unique().to_list())
    unexpected = found - allowed
    assert not unexpected, f"{column} has unexpected labels: {unexpected}"


# step 4: your own idea -- no column should give away the answer (target leakage)
def test_cancellation_reason_does_not_leak_churn(raw):
    has_reason = raw["cancellation_reason"].is_not_null()
    churned = raw["churn"] == 1
    n_rows = raw.height
    n_match = (has_reason == churned).sum()
    assert n_match < n_rows, (
        "cancellation_reason is filled in for exactly the customers who churned: "
        "it is only known after churn, so it leaks the target"
    )