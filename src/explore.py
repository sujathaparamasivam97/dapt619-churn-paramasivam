"""Part 2: what drives churn? Run from the repo root:  python src/explore.py"""
import polars as pl
from cleaning import clean, load_raw

df = clean(load_raw())

# step 1: churn rate by contract type (number of customers and churn rate per contract type)
by_contract = (
    df.group_by("contract_type")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").mean().round(3).alias("churn_rate"),
    )
    .sort("churn_rate", descending=True)
)
print("Churn rate by contract type")
print(by_contract)

# step 2: your own question for the retention team (combining two columns is a good idea)
# Question: are new month-to-month customers the riskiest group?
#           churn rate by contract type x tenure band
by_contract_tenure = (
    df.with_columns(
        pl.when(pl.col("tenure_months") < 12).then(pl.lit("0-11 months"))
        .when(pl.col("tenure_months") < 24).then(pl.lit("12-23 months"))
        .otherwise(pl.lit("24+ months"))
        .alias("tenure_band")
    )
    .group_by("contract_type", "tenure_band")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").mean().round(3).alias("churn_rate"),
    )
    .sort("churn_rate", descending=True)
)
print("\nChurn rate by contract type and tenure band")
print(by_contract_tenure)

# step 3: one of your queries as a lazy query: start from pl.scan_csv("data/raw/churn_raw.csv"),
#         then print(q.explain())
q = (
    pl.scan_csv("data/raw/churn_raw.csv")
    .unique(subset="customer_id")
    .with_columns(pl.col("contract_type").str.strip_chars().str.to_lowercase())
    .group_by("contract_type")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").mean().round(3).alias("churn_rate"),
    )
    .sort("churn_rate", descending=True)
)
print("\nLazy query plan")
print(q.explain())
print(q.collect())