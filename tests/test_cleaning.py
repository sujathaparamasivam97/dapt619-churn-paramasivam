"""Tests for clean(). Each uses a tiny hand-made table, so the right answer is obvious."""
import polars as pl
import pytest
from cleaning import clean


@pytest.fixture
def messy():
    return pl.DataFrame({
        "customer_id":     ["C1", "C2", "C2", "C3", "C4"],
        "age":             [30, 40, 40, 0, 50],
        "tenure_months":   [10, 5, 5, 0, 20],
        "contract_type":   ["Month-to-month", "month-to-month", "month-to-month", "One year", "Two year"],
        "payment_method":  ["Electronic check ", "Credit card", "Credit card", "Mailed check", "Bank transfer"],
        "monthly_charges": [50.0, -70.0, -70.0, 20.0, 80.0],
        "total_charges":   [500.0, 350.0, 350.0, None, 1600.0],
        "churn":           [0, 1, 1, 0, 1],
    })


def test_clean_removes_duplicate_rows(messy):
    result = clean(messy)
    assert result.height == 4
    assert result["customer_id"].is_duplicated().sum() == 0


def test_clean_fixes_impossible_age(messy):
    result = clean(messy)
    # real ages after dropping the duplicate: 30, 40, 50 -> median 40
    age_c3 = result.filter(pl.col("customer_id") == "C3")["age"].item()
    assert age_c3 == 40


def test_clean_makes_monthly_charges_positive(messy):
    result = clean(messy)
    assert (result["monthly_charges"] > 0).all()
    assert result.filter(pl.col("customer_id") == "C2")["monthly_charges"].item() == 70.0


def test_clean_standardizes_labels(messy):
    result = clean(messy)
    assert set(result["contract_type"]) == {"Month-to-month", "One year", "Two year"}
    assert "Electronic check" in set(result["payment_method"])


def test_clean_fills_total_charges_for_new_customers(messy):
    result = clean(messy)
    assert result["total_charges"].null_count() == 0
    assert result.filter(pl.col("customer_id") == "C3")["total_charges"].item() == 0.0


def test_clean_does_not_change_its_input(messy):
    before = messy.clone()
    clean(messy)
    assert messy.equals(before)