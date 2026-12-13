import numpy as np
import pandas as pd
from pathlib import Path

# ------------------------------------
# Load data
# ------------------------------------

wti_options = pd.read_csv("final/data/wti_vanilla_options.csv")

date_cols = ["Trade Date", "Last Trade Date", "Expiry Date"]

for col in date_cols:
    if col in wti_options.columns:
        wti_options[col] = pd.to_datetime(wti_options[col], errors="coerce")


# ------------------------------------
# Load futures Mname mapping
# ------------------------------------

futures_mapping = pd.read_csv(
    "final/data/wti_futures_full_cleaned.csv",
    usecols=["Trade Date", "Contract Year", "Contract Month", "Mname"]
)

futures_mapping["Trade Date"] = pd.to_datetime(
    futures_mapping["Trade Date"], errors="coerce"
)

futures_mapping = futures_mapping.rename(
    columns={"Mname": "Futures Mname"}
)


# ------------------------------------
# Map options to underlying futures Mname
# ------------------------------------

wti_options = wti_options.merge(
    futures_mapping,
    on=["Trade Date", "Contract Year", "Contract Month"],
    how="left",
    validate="many_to_one"
)


# ------------------------------------
# Inspect mapping
# ------------------------------------

print(wti_options["Futures Mname"].value_counts(dropna=False))

print(
    wti_options[
        ["Trade Date", "Contract Year", "Contract Month",
         "Mname", "Futures Mname"]
    ].drop_duplicates().head(30)
)


# ------------------------------------
# 1. Select liquid and status ok
# ------------------------------------

wti_options_filtered = wti_options.loc[
    (wti_options["Is Liquid"]) &
    (wti_options["Deam Status"] == 0) &
    (wti_options["Arb Status"] != 2) &
    (wti_options["Scale Status"] != 2)
].copy()

print(f"Observations after quality filtering: "
      f"{len(wti_options_filtered):,}")


# ------------------------------------
# 2. Select underlying futures contracts
# ------------------------------------

selected_contracts = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3"
]

wti_options_filtered = wti_options_filtered.loc[
    wti_options_filtered["Futures Mname"].isin(selected_contracts)
].copy()

print(f"\nObservations after contract selection: "
      f"{len(wti_options_filtered):,}")

print(
    wti_options_filtered["Futures Mname"]
    .value_counts()
    .reindex(selected_contracts, fill_value=0)
)


# ------------------------------------
# 3. Keep OTM and approximately ATM options
# ------------------------------------

atm = (
    wti_options_filtered["Bachelier Delta (Undisc.)"]
    .abs()
    .between(0.45, 0.55)
)

wti_options_filtered = wti_options_filtered.loc[
    wti_options_filtered["Is OTM"] | atm
].copy()

print(f"\nObservations after moneyness filtering: "
      f"{len(wti_options_filtered):,}")


# ------------------------------------
# 4. Assign delta buckets
# ------------------------------------

delta = wti_options_filtered["Bachelier Delta (Undisc.)"]

bucket_targets = {
    -4: -0.10,
    -3: -0.20,
    -2: -0.30,
    -1: -0.40,
     0:  0.50,
     1:  0.40,
     2:  0.30,
     3:  0.20,
     4:  0.10,
}

wti_options_filtered["Delta Bucket"] = pd.Series(
    pd.NA,
    index=wti_options_filtered.index,
    dtype="Int64"
)

wti_options_filtered["Delta Distance"] = np.nan

atm = delta.abs().between(0.45, 0.55)

wti_options_filtered.loc[atm, "Delta Bucket"] = 0

wti_options_filtered.loc[atm, "Delta Distance"] = (
    delta.loc[atm].abs() - 0.50
).abs()

for bucket, target in bucket_targets.items():

    if bucket == 0:
        continue

    distance = (delta - target).abs()

    mask = (
        wti_options_filtered["Delta Bucket"].isna()
        & wti_options_filtered["Is OTM"]
        & distance.le(0.05 + 1e-12)
    )

    wti_options_filtered.loc[mask, "Delta Bucket"] = bucket

    wti_options_filtered.loc[mask, "Delta Distance"] = (
        distance.loc[mask]
    )

wti_options_filtered = wti_options_filtered.dropna(
    subset=["Delta Bucket"]
).copy()

wti_options_filtered["Delta Bucket"] = (
    wti_options_filtered["Delta Bucket"].astype(int)
)

print("\nObservations by delta bucket before selection:")

print(
    wti_options_filtered["Delta Bucket"]
    .value_counts()
    .sort_index()
)


# ------------------------------------
# 5. Select one option per delta bucket
# ------------------------------------

group_cols = [
    "Trade Date",
    "Futures Mname",
    "Delta Bucket"
]

wti_options_filtered = (
    wti_options_filtered
    .sort_values("Delta Distance", kind="stable")
    .drop_duplicates(subset=group_cols, keep="first")
    .sort_values(group_cols)
    .reset_index(drop=True)
)

print(f"\nSelected options: {len(wti_options_filtered):,}")

assert not wti_options_filtered.duplicated(
    subset=group_cols
).any()

assert (
    wti_options_filtered
    .groupby(["Trade Date", "Futures Mname"])
    .size()
    .le(9)
    .all()
)


# ------------------------------------
# 6. Inspect selected options
# ------------------------------------

original_option_dates = pd.DatetimeIndex(
    wti_options["Trade Date"].dropna().unique()
).sort_values()

options_per_contract = (
    wti_options_filtered
    .groupby(["Trade Date", "Futures Mname"])
    .size()
    .unstack("Futures Mname", fill_value=0)
    .reindex(
        index=original_option_dates,
        columns=selected_contracts,
        fill_value=0
    )
)

summary = pd.DataFrame({
    "Mean": options_per_contract.mean(),
    "Min": options_per_contract.min(),
    "Max": options_per_contract.max(),
    "Days with 9 options": (options_per_contract == 9).sum(),
    "Days with 0 options": (options_per_contract == 0).sum(),
    "Total options": options_per_contract.sum(),
})

print("\nOptions per trading date and contract:")
print(summary.round(2))

print("\nSelected options by delta bucket:")
print(
    wti_options_filtered["Delta Bucket"]
    .value_counts()
    .reindex(range(-4, 5), fill_value=0)
)

print(f"\nTrading dates: "
      f"{wti_options_filtered['Trade Date'].nunique():,}")

print(f"Total selected options: "
      f"{len(wti_options_filtered):,}")


# ------------------------------------
# 7. Save filtered options
# ------------------------------------

output_path = Path(
    "final/data/wti_vanilla_options_filtered.csv"
)

wti_options_filtered.to_csv(
    output_path,
    index=False,
    date_format="%Y-%m-%d"
)