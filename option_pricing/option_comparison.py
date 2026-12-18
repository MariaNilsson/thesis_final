from pathlib import Path
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


# ============================================================
# SETTINGS
# ============================================================

results_dir = Path("final/option_pricing/results")
output_dir = results_dir / "comparison_cubic"
save_outputs = False
show_plots = True
save_plot_data = False

models = [
    ("schwartz_smith", "Schwartz–Smith", "SS", "C9"),
    ("pmpp1_ou_bm_cubic", "OU–BM", "OU–BM", "C0"),
    ("pmpp2_two_ou_cubic", "Two-OU", "Two-OU", "C1"),
    ("pmpp3_three_ou_cubic", "Three-OU", "Three-OU", "C2"),
    ("pmpp4_cir_ou_cubic", "CIR–OU", "CIR–OU", "C3"),
    ("pmpp5_coupled_cubic", "Coupled drift", "Coupled", "C4"),
]
optional_model = "pmpp5_coupled_cubic"

selected_contracts = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "Q1", "Q2", "Q3"]
delta_buckets = list(range(-4, 5))
smile_contracts = ["M1", "M4", "Q1"]
smile_periods = [
    ("2013–2019", "2013-01-01", "2019-12-31"),
    ("2020–2021", "2020-01-01", "2021-12-31"),
    ("2022–2024", "2022-01-01", "2024-12-31"),
]

share_iv_ylim = True
price_rmse_ylim = None
iv_rmse_ylim = None
atm_ylim = None
smile_ylim = None

rmse_figsize = (12, 4)
atm_figsize = (7, 3.5)
smile_figsize = (11, 5.5)
marker_size = 3.0
line_width = 1.25
spine_width = 0.8
normal_unit = r"USD/bbl/$\sqrt{\mathrm{year}}$"

KEY = ["Trade Date", "Futures Mname", "Delta Bucket"]
DATE_COLS = ["Last Trade Date", "Expiry Date"]
NUMERIC_INPUTS = ["Strike Price", "Time to maturity", "Discount Factor",
                  "Futures Price", "Settlement (Deam.)", "Implied Bachelier Volatility"]
INPUTS = DATE_COLS + ["Put/Call"] + NUMERIC_INPUTS
MODEL_PRICE = "Model Option Price"
MODEL_IV = "Model Bachelier Volatility"
PRICE_FLAG = "Valid Option Price"
IV_FLAG = "Valid Implied Volatility"
MARKET_PRICE = "Settlement (Deam.)"
MARKET_IV = "Implied Bachelier Volatility"
EXPORT = "option_level_results.csv"


# ============================================================
# PART I: LOAD AND MATCH OPTION-LEVEL RESULTS
# ============================================================

def find_result(directory):
    path = results_dir / directory / EXPORT
    if path.is_file():
        return path
    if directory != optional_model:
        raise FileNotFoundError(f"Missing required results: {path}\n"
                                "Run that pricing script with save_outputs=True.")
    candidates = sorted(p / EXPORT for p in results_dir.iterdir()
                        if p.is_dir()
                        and (p.name.lower().startswith("pmpp5") or "coupled" in p.name.lower())
                        and not any(s in p.name.lower() for s in ("linear", "fifth"))
                        and (p / EXPORT).is_file())
    if len(candidates) > 1:
        raise ValueError(f"Multiple possible coupled-drift exports: {candidates}. "
                         "Specify the correct directory in models.")
    return candidates[0] if candidates else None


def as_bool(series, path):
    """Handle CSV boolean strings without treating 'False' as True."""
    v = series.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False,
         "1.0": True, "0.0": False}
    )
    if v.isna().any():
        raise ValueError(f"Invalid or missing boolean flag {series.name} in {path}")
    return v.astype(bool)


def load_result(path):
    required = KEY + INPUTS + ["Pricing Futures Price", MODEL_PRICE, MODEL_IV, IV_FLAG]
    header = pd.read_csv(path, nrows=0).columns
    missing = set(required) - set(header)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    cols = required + ([PRICE_FLAG] if PRICE_FLAG in header else [])
    df = pd.read_csv(path, usecols=cols, parse_dates=["Trade Date"] + DATE_COLS)
    df = df.loc[df["Futures Mname"].isin(selected_contracts)].copy()
    if df.empty:
        raise ValueError(f"No selected contracts in {path}")
    if df[KEY + DATE_COLS].isna().any().any() or df.duplicated(KEY).any():
        raise ValueError(f"Missing or duplicated option identifiers in {path}")
    if not df["Delta Bucket"].isin(delta_buckets).all():
        raise ValueError(f"Unexpected delta bucket in {path}")
    if not df["Put/Call"].isin(["C", "P"]).all():
        raise ValueError(f"Unexpected option type in {path}")
    if not np.isfinite(df[NUMERIC_INPUTS].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite market inputs in {path}")
    if not np.allclose(df["Pricing Futures Price"], df["Futures Price"], rtol=0, atol=1e-8):
        raise ValueError(f"{path} was not priced using observed futures. "
                         "Do not mix observed-futures and model-futures runs.")
    for flag in [IV_FLAG, PRICE_FLAG]:
        if flag in df:
            df[flag] = as_bool(df[flag], path)
    finite_price = np.isfinite(df[MODEL_PRICE]) & (df[MODEL_PRICE] >= 0)
    df[PRICE_FLAG] = finite_price & df.get(PRICE_FLAG, True)
    df[IV_FLAG] &= np.isfinite(df[MODEL_IV]) & (df[MODEL_IV] >= 0) & df[PRICE_FLAG]
    return df.set_index(KEY).sort_index()


def check_inputs(reference, other, label):
    for col in DATE_COLS + ["Put/Call"]:
        if not reference[col].equals(other[col]):
            raise ValueError(f"Inconsistent {col} for matching observations: {label}")
    for col in NUMERIC_INPUTS:
        if not np.allclose(reference[col], other[col], rtol=1e-10, atol=1e-10):
            raise ValueError(f"Inconsistent {col} for matching observations: {label}")


def load_common_sample():
    loaded = []
    for directory, label, short_label, colour in models:
        path = find_result(directory)
        if path is None:
            print(f"Skipping {label}: results not yet available (colour {colour} reserved).")
            continue
        df = load_result(path)
        print(f"{label}: {len(df):,} rows, {df[PRICE_FLAG].sum():,} valid prices, "
              f"{df[IV_FLAG].sum():,} valid IVs ({path})")
        loaded.append((label, short_label, colour, df))
    if not loaded:
        raise ValueError("No models loaded.")
    common = loaded[0][3].index
    for _, _, _, df in loaded[1:]:
        common = common.intersection(df.index)
    common = common.sort_values()
    if common.empty:
        raise ValueError("No option observations shared by all models.")
    reference = loaded[0][3].loc[common, INPUTS].copy()
    wide = reference[[MARKET_PRICE, MARKET_IV]].copy()
    price_valid = np.ones(len(common), dtype=bool)
    iv_valid = np.ones(len(common), dtype=bool)
    styles = []
    for label, short_label, colour, df in loaded:
        aligned = df.loc[common]
        check_inputs(reference, aligned, label)
        if len(df) != len(common):
            warnings.warn(f"{label}: {len(df)-len(common):,} observations absent "
                          "from at least one other model; excluded.")
        wide[f"Price | {label}"] = aligned[MODEL_PRICE]
        wide[f"IV | {label}"] = aligned[MODEL_IV]
        price_valid &= aligned[PRICE_FLAG].to_numpy()
        iv_valid &= aligned[IV_FLAG].to_numpy()
        styles.append((label, short_label, colour))
    price_data = wide.loc[price_valid].reset_index()
    iv_data = wide.loc[price_valid & iv_valid].reset_index()
    if price_data.empty or iv_data.empty:
        raise ValueError("No common valid price or implied-volatility observations.")
    print(f"\nCommon matched observations: {len(common):,}")
    print(f"Common valid price sample:   {len(price_data):,}")
    print(f"Common valid IV sample:      {len(iv_data):,}")
    return styles, price_data, iv_data


# ============================================================
# PART II: AGGREGATE ERRORS, ATM VOLATILITIES AND SMILES
# ============================================================

def calculate_statistics(styles, price_data, iv_data):
    labels = [label for label, _, _ in styles]
    overall = pd.DataFrame(index=pd.Index(labels, name="Model"),
                           columns=["Price RMSE", "IV RMSE"], dtype=float)
    by_contract = pd.DataFrame(index=pd.Index(selected_contracts, name="Futures Mname"))
    by_delta = pd.DataFrame(index=pd.Index(delta_buckets, name="Delta Bucket"))
    for label in labels:
        p2 = (price_data[f"Price | {label}"] - price_data[MARKET_PRICE])**2
        v2 = (iv_data[f"IV | {label}"] - iv_data[MARKET_IV])**2
        overall.loc[label] = [np.sqrt(p2.mean()), np.sqrt(v2.mean())]
        by_contract[label] = np.sqrt(v2.groupby(iv_data["Futures Mname"]).mean()).reindex(selected_contracts)
        by_delta[label] = np.sqrt(v2.groupby(iv_data["Delta Bucket"]).mean()).reindex(delta_buckets)
    iv_cols = [MARKET_IV] + [f"IV | {label}" for label in labels]
    names = {MARKET_IV: "Market", **{f"IV | {label}": label for label in labels}}
    atm = iv_data.loc[iv_data["Delta Bucket"].eq(0)].copy()
    atm_term_structure = atm.groupby("Futures Mname")[iv_cols].mean().rename(columns=names).reindex(selected_contracts)
    group_keys = ["Trade Date", "Futures Mname"]
    atm_reference = atm[group_keys + iv_cols].rename(columns={c: c+" | ATM" for c in iv_cols})
    daily = iv_data.merge(atm_reference, on=group_keys, how="inner", validate="many_to_one")
    print(f"IV observations with a common matching ATM quote: {len(daily):,} / {len(iv_data):,}")
    for c in iv_cols:
        daily[names[c]] = daily[c] - daily[c+" | ATM"]
    daily = daily.loc[daily["Futures Mname"].isin(smile_contracts)].copy()
    daily["Period"] = pd.Series(pd.NA, index=daily.index, dtype="string")
    for period, start, end in smile_periods:
        mask = daily["Trade Date"].between(pd.Timestamp(start), pd.Timestamp(end))
        if daily.loc[mask, "Period"].notna().any():
            raise ValueError("Overlapping smile periods.")
        daily.loc[mask, "Period"] = period
    keys = ["Period", "Futures Mname", "Delta Bucket"]
    groups = daily.dropna(subset=["Period"]).groupby(keys)
    index = pd.MultiIndex.from_product([[p[0] for p in smile_periods], smile_contracts, delta_buckets], names=keys)
    smiles = groups[["Market"] + labels].mean().reindex(index)
    smiles["N"] = groups.size().reindex(index, fill_value=0).astype(int)
    atm_smiles = smiles.xs(0, level="Delta Bucket")
    np.testing.assert_allclose(atm_smiles.loc[atm_smiles["N"] > 0, ["Market"]+labels], 0, atol=1e-12)
    print("\nOverall RMSEs (common samples):")
    print(overall.round(4).to_string())
    for frame, name in [(by_contract, "contract IV RMSE"), (by_delta, "delta IV RMSE"),
                        (atm_term_structure, "ATM term structure")]:
        if frame.isna().any().any():
            warnings.warn(f"Some {name} groups are empty; gaps are retained in the plots.")
    if smiles["N"].eq(0).any():
        warnings.warn(f"{smiles['N'].eq(0).sum()} smile cells have no observations; gaps are retained.")
    return overall, by_contract, by_delta, atm_term_structure, smiles


# ============================================================
# PART III: FIGURES
# ============================================================

def style_axes(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(spine_width)
    ax.tick_params(axis="both", labelsize=9, direction="out", color="black")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)


def plot_series(ax, x, y, colour, market=False):
    return ax.plot(x, y, color=colour, marker="o", markersize=marker_size,
                   linewidth=line_width, linestyle="-" if market else "--",
                   zorder=4 if market else 3)[0]


def legend_handles(styles, market=False):
    entries = [("Market", "black", "-")] if market else []
    entries += [(label, colour, "--") for label, _, colour in styles]
    return [Line2D([0], [0], color=c, linestyle=ls, marker="o", markersize=marker_size,
                   linewidth=line_width, label=l) for l, c, ls in entries]


def set_rmse_limits(ax, data, requested=None):
    if requested is not None:
        ax.set_ylim(*requested)
    else:
        values = np.asarray(data, dtype=float)
        finite = values[np.isfinite(values)]
        ax.set_ylim(0, max(1e-9, 1.10*finite.max()) if len(finite) else 1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def plot_rmse(styles, overall, by_contract, by_delta):

    fig = plt.figure(figsize=rmse_figsize)

    # Panel widths and individual horizontal gaps
    gs = fig.add_gridspec(
        1, 7,
        width_ratios=[
            0.55, 0.23,   # Panel (a) and gap
            0.55, 0.07,   # Panel (b) and gap
            1.40, 0.07,   # Panel (c) and gap
            1.30          # Panel (d)
        ],
        wspace=0
    )

    axes = [fig.add_subplot(gs[0, i]) for i in [0, 2, 4, 6]]

    if share_iv_ylim:
        axes[2].sharey(axes[1])
        axes[3].sharey(axes[1])

    labels = [l for l, _, _ in styles]
    colours = [c for _, _, c in styles]
    positions = np.arange(len(labels))

    # Overall RMSE bar charts
    for i, col in enumerate(["Price RMSE", "IV RMSE"]):

        ax = axes[i]

        ax.bar(
            positions,
            overall.loc[labels, col],
            color=colours,
            width=0.45,
            edgecolor="black",
            linewidth=0.45
        )

        ax.set_xticks([])

    # RMSE across contracts and delta buckets
    for label, _, colour in styles:

        plot_series(
            axes[2], selected_contracts,
            by_contract[label], colour
        )

        plot_series(
            axes[3], delta_buckets,
            by_delta[label], colour
        )

    axes[2].set_xticks(
        range(len(selected_contracts)), selected_contracts
    )
    axes[3].set_xticks(delta_buckets)

    # Axis labels
    axes[0].set_xlabel("Overall price RMSE", size=10)
    axes[1].set_xlabel("Overall IV RMSE", size=10)
    axes[2].set_xlabel("Futures contract", size=10)
    axes[3].set_xlabel("Delta bucket", size=10)

    axes[0].set_ylabel("RMSE (USD/bbl)", size=10)
    axes[1].set_ylabel(f"RMSE ({normal_unit})", labelpad=3, size=10)

    # Panel titles and formatting
    titles = ["(a)", "(b)", "(c)", "(d)"]

    for ax, title in zip(axes, titles):
        style_axes(ax)
        ax.set_title(title, fontsize=11, pad=6)

    # Axis limits
    set_rmse_limits(
        axes[0], overall["Price RMSE"], price_rmse_ylim
    )

    iv_groups = [
        overall["IV RMSE"].to_numpy(),
        by_contract.to_numpy().ravel(),
        by_delta.to_numpy().ravel()
    ]

    if share_iv_ylim:

        set_rmse_limits(
            axes[1],
            np.concatenate(iv_groups),
            iv_rmse_ylim
        )

        for ax in axes[2:]:
            ax.tick_params(labelleft=False)

    else:

        for ax, data in zip(axes[1:], iv_groups):
            set_rmse_limits(ax, data, iv_rmse_ylim)

        for ax in axes[2:]:
            ax.set_ylabel(f"RMSE ({normal_unit})")

    # Common legend
    fig.legend(
        handles=legend_handles(styles),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=len(styles),
        frameon=False,
        fontsize=10
    )

    # Figure margins
    fig.subplots_adjust(
        left=0.055,
        right=0.99,
        top=0.90,
        bottom=0.22
    )

    return fig


def plot_atm(styles, atm):
    fig, ax = plt.subplots(figsize=atm_figsize)
    plot_series(ax, selected_contracts, atm["Market"], "black", market=True)
    for label, _, colour in styles:
        plot_series(ax, selected_contracts, atm[label], colour)
    ax.set_xlabel("Futures contract", size=10)
    ax.set_ylabel(f"ATM volatility ({normal_unit})", size=10)
    ax.set_xticks(range(len(selected_contracts)), selected_contracts)
    if atm_ylim is not None:
        ax.set_ylim(*atm_ylim)
    style_axes(ax)
    ax.legend(handles=legend_handles(styles, market=True),
              loc="center left", bbox_to_anchor=(1.02, 0.5),
              ncol=1, frameon=False, fontsize=10)

    fig.tight_layout()
    return fig


def plot_smiles(styles, smiles):
    fig, axes = plt.subplots(len(smile_periods), len(smile_contracts), figsize=smile_figsize,
                             sharex=True, sharey=True, squeeze=False)
    for i, (period, _, _) in enumerate(smile_periods):
        for j, contract in enumerate(smile_contracts):
            ax = axes[i, j]
            panel = smiles.loc[(period, contract)]
            ax.axhline(0, color="0.5", linewidth=0.7, zorder=1)
            plot_series(ax, panel.index, panel["Market"], "black", market=True)
            for label, _, colour in styles:
                plot_series(ax, panel.index, panel[label], colour)
            style_axes(ax)
            ax.set_xticks(delta_buckets)
            ax.tick_params(labelbottom=(i == len(smile_periods)-1), labelleft=(j == 0))
            if i == 0:
                ax.set_title(contract, fontsize=12)
            if j == len(smile_contracts)-1:
                ax.annotate(period, xy=(1, 0.5), xycoords="axes fraction", xytext=(12, 0),
                            textcoords="offset points", ha="left", va="center", rotation=270,
                            fontsize=11, annotation_clip=False)
            if panel["N"].sum() == 0:
                ax.text(0.5, 0.5, "No observations", ha="center", va="center", transform=ax.transAxes)
    if smile_ylim is not None:
        axes[0, 0].set_ylim(*smile_ylim)
    fig.supxlabel("Delta bucket", y=0.075, fontsize=11)
    fig.supylabel(f"Volatility less ATM ({normal_unit})", x=0.03, fontsize=11)
    fig.legend(handles=legend_handles(styles, market=True), loc="lower center",
               bbox_to_anchor=(0.5, 0.02), ncol=len(styles)+1, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.92, top=0.95, bottom=0.15, wspace=0.09, hspace=0.13)
    return fig


# ============================================================
# PART IV: SAVE AND DISPLAY
# ============================================================

def main():
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_dir.resolve()}")
    if save_outputs or save_plot_data:
        output_dir.mkdir(parents=True, exist_ok=True)
    with plt.style.context("default"):
        plt.rcParams.update({"font.size": 10, "axes.edgecolor": "black", "pdf.fonttype": 42})
        styles, price_data, iv_data = load_common_sample()
        overall, by_contract, by_delta, atm, smiles = calculate_statistics(styles, price_data, iv_data)
        figures = {
            "option_pricing_rmse_comparison.pdf": plot_rmse(styles, overall, by_contract, by_delta),
            "average_atm_term_structure_comparison.pdf": plot_atm(styles, atm),
            "average_smiles_by_period_comparison.pdf": plot_smiles(styles, smiles),
        }
        if save_outputs:
            for filename, fig in figures.items():
                fig.savefig(output_dir / filename, bbox_inches="tight", pad_inches=0.08)
            print(f"\nFigures saved to {output_dir}")
        if save_plot_data:
            for filename, df in {
                "overall_rmse.csv": overall, "iv_rmse_by_contract.csv": by_contract,
                "iv_rmse_by_delta.csv": by_delta, "atm_term_structure.csv": atm,
                "smiles_by_period.csv": smiles,
            }.items():
                df.to_csv(output_dir / filename)
            counts = pd.DataFrame({"Price N": [len(price_data)], "IV N": [len(iv_data)]})
            counts.to_csv(output_dir / "sample_counts.csv", index=False)
            print(f"Plot data saved to {output_dir}")
        if show_plots:
            plt.show()
        else:
            for fig in figures.values():
                plt.close(fig)


if __name__ == "__main__":
    main()
