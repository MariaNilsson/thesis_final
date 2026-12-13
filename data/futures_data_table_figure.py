import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


futures_path = "final/data/wti_futures_filtered.csv"
wti_futures = pd.read_csv(futures_path, parse_dates=["Trade Date"])
wti_futures["Trade Date"] = pd.to_datetime(wti_futures["Trade Date"])



# ============================================================
# Table of descriptive statistics for the selected sample
# ============================================================

contracts = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "Q1", "Q2", "Q3", "Y1", "Y2"]

df = wti_futures[wti_futures["Mname"].isin(contracts)].copy()

df["Trade Date"] = pd.to_datetime(df["Trade Date"])

df_valid = df.dropna(subset=["Settlement Price"])

summary = (
    df_valid.groupby("Mname")
    .agg(
        Observations=("Settlement Price", "count"),
        Mean_price=("Settlement Price", "mean"),
        Std_price=("Settlement Price", "std"),
        Median_volume=("Volume", "median"),
        Mean_volume=("Volume", "mean"),
        Mean_maturity=("Time to maturity", "mean"),
        Min_maturity=("Time to maturity", "min"),
        Max_maturity=("Time to maturity", "max")
    )
    .reindex(contracts)
)

print(summary.round(4).to_string())



# ============================================================
# 3D plot
# ============================================================

avg_maturity = (
    df_valid.groupby("Mname")["Time to maturity"]
    .mean()
    .reindex(contracts)
)

prices = (
    df.pivot(
        index="Trade Date",
        columns="Mname",
        values="Settlement Price"
    )
    .reindex(columns=contracts)
    .sort_index()
)

dates = mdates.date2num(prices.index.to_pydatetime())

X, Y = np.meshgrid(dates, avg_maturity.to_numpy(), indexing="ij")

Z = np.ma.masked_invalid(prices.to_numpy(dtype=float))

fig = plt.figure(figsize=(12, 7))
ax = fig.add_subplot(111, projection="3d")

surf = ax.plot_surface(
    X, Y, Z,
    cmap="inferno",
    linewidth=0,
    antialiased=True,
    rcount=len(dates),
    ccount=len(contracts),
    vmin=20,
    vmax=120
)

years = range(2009, 2025, 3)
ticks = [
    mdates.date2num(pd.Timestamp(f"{year}-01-01"))
    for year in years
]

ax.set_xticks(ticks)
ax.set_xticklabels([str(year) for year in years])

ax.set_xlabel("Calendar time", labelpad=10, size=8)
ax.set_ylabel("Maturity (years)", labelpad=4, size=8)
ax.set_zlabel("Settlement price (USD/barrel)", labelpad=2, size=8)
ax.tick_params(axis="x", labelsize=8)
ax.tick_params(axis="y", labelsize=8, pad=2)
ax.tick_params(axis="z", labelsize=8)

ax.set_ylim(0, 3)
ax.set_yticks([0, 1, 2, 3])
ax.set_yticklabels([])

x_min, x_max = ax.get_xlim()
z_min, z_max = ax.get_zlim()

for maturity in [0, 1, 2, 3]:
    ax.text(
        x_max + 0.035 * (x_max - x_min),
        maturity,
        z_min - 0.02 * (z_max - z_min),
        str(maturity),
        fontsize=8,
        ha="center",
        va="center",
        clip_on=False
    )

ax.view_init(elev=25, azim=-70)
ax.set_box_aspect((5.5, 1.8, 1.8))

fig.subplots_adjust(left=0.12, right=0.95)

cax = fig.add_axes([0.25, 0.32, 0.008, 0.35])

cbar = fig.colorbar(
    surf,
    cax=cax
)
cbar.ax.yaxis.set_label_position("left")

cbar.set_label("Settlement price (USD/barrel)", size=8)
cbar.ax.tick_params(labelsize=8)

plt.show()