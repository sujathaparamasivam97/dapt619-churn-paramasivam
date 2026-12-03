import polars as pl


def load_raw(path="data/raw/churn_raw.csv"):
    return pl.read_csv(path)


CONTRACT_LABELS = {
    "month-to-month": "Month-to-month",
    "one year": "One year",
    "two year": "Two year",
}


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """Return a cleaned copy of the raw data. Never modify the raw file."""
    # step 1: one transformation per data problem in your README's issues table

    # #5 trailing spaces ("Electronic check "): strip spaces from every text column
    df = df.with_columns(pl.col(pl.String).str.strip_chars())

    # #4 inconsistent capitalization ("month-to-month"): map to one spelling
    df = df.with_columns(
        pl.col("contract_type").str.to_lowercase().replace(CONTRACT_LABELS)
    )

    # #1 exact duplicate rows: keep the first copy
    df = df.unique(maintain_order=True)

    # #2 impossible ages (0): treat as missing, then fill with the median real age
    df = df.with_columns(
        pl.when(pl.col("age").is_between(18, 100))
        .then(pl.col("age"))
        .otherwise(None)
        .alias("age")
    )
    df = df.with_columns(pl.col("age").fill_null(pl.col("age").median()).cast(pl.Int64))

    # #3 negative monthly_charges: the sign is wrong, the amount is right
    df = df.with_columns(pl.col("monthly_charges").abs())

    # #6 missing total_charges for brand-new customers (tenure 0): nothing billed yet
    df = df.with_columns(
        pl.when(pl.col("total_charges").is_null() & (pl.col("tenure_months") == 0))
        .then(0.0)
        .otherwise(pl.col("total_charges"))
        .alias("total_charges")
    )

    # #7 cancellation_reason leaks the target: kept here for exploring (Part 2),
    #    but left out of the model's features in train.py
    return df