import numpy as np
import pandas as pd

# ------------------------------------
# Load data
# ------------------------------------

wti_futures = pd.read_csv("final/data/wti_futures_full_cleaned.csv")

date_cols = ["Trade Date", "Expiry Date"]

for col in date_cols:
    if col in wti_futures.columns:
        wti_futures[col] = pd.to_datetime(wti_futures[col], errors="coerce")


# ------------------------------------
# Save original dates
# ------------------------------------

original_dates = pd.DatetimeIndex(
    wti_futures["Trade Date"].dropna().unique()
).sort_values()

pd.DataFrame({"Trade Date": original_dates}).to_csv(
    "final/data/wti_original_trade_dates.csv",
    index=False,
    date_format="%Y-%m-%d",
)


# ------------------------------------
# Select Mnames and filter by volume
# ------------------------------------

selected_mnames = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3", "Y1", "Y2"
]

volume_threshold = 100

wti_futures_filtered = wti_futures.loc[
    wti_futures["Mname"].isin(selected_mnames)
].copy()

low_volume = wti_futures_filtered["Volume"] < volume_threshold

wti_futures_filtered.loc[low_volume, "Settlement Price"] = np.nan

wti_futures_filtered = wti_futures_filtered.sort_values(
    ["Trade Date", "Measurement ID"]
)

wti_futures_filtered.to_csv(
    "final/data/wti_futures_filtered.csv",
    index=False,
    date_format="%Y-%m-%d",
)


# ------------------------------------
# Summary
# ------------------------------------

print(f"Original dates: {len(original_dates)}")
print(f"Retained dates: {wti_futures_filtered['Trade Date'].nunique()}")
print(f"Total observations: {len(wti_futures_filtered)}")
print(f"Observations with volume < {volume_threshold}: {low_volume.sum()}")
print(f"Missing settlement prices after filtering: {wti_futures_filtered['Settlement Price'].isna().sum()}")

volume_summary = (
    wti_futures_filtered
    .assign(low_volume=lambda df: df["Volume"] < volume_threshold)
    .groupby("Mname")
    .agg(
        Total=("Volume", "size"),
        Excluded=("low_volume", "sum")
    )
)

volume_summary["Excluded (%)"] = (
    100 * volume_summary["Excluded"] / volume_summary["Total"]
)

volume_summary = volume_summary.sort_values(
    "Excluded", ascending=False
)

print(volume_summary.round(2).to_string())
