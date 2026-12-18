import numpy as np
import pandas as pd


# ============================================================
# Prepare data for the extended Kalman filter
# ============================================================

def prepare_pmpp_data(
    df,
    original_dates,
    date_col="Trade Date",
    contract_col="Mname",
    maturity_col="Time to maturity",
    price_col="Settlement Price",
    initial_dt=1.0 / 252.0,
    normalize=True,
):
    """
    Prepare filtered WTI futures data for the PMPP extended Kalman filter.
    The input DataFrame should already be filtered to the desired date range and Mname contracts.
    Missing futures prices are allowed.
    If normalize=True, all available futures prices are divided by the overall mean futures price in the selected sample.

    Returns
    -------
    y : ndarray, shape (K, p)
        Observed futures prices, possibly normalized. Missing prices are NaN.
    tau : ndarray, shape (K, p)
        Time to maturity in years for each contract and date.
    dates : DatetimeIndex, shape (K, )
        Observation dates.
    contracts : ndarray, shape (p, )
        Mname contract labels in the standard Mname ordering.
    price_scale : float
        Price normalization factor.
        Equal to the overall sample mean if normalize=True, otherwise equal to 1.
    dt : ndarray, shape (K, )
        Time steps in trading years between consecutive observations.
    """

    data = df.copy()

    # --------------------------------------------------------
    # Dates
    # --------------------------------------------------------

    data[date_col] = pd.to_datetime(data[date_col])

    # --------------------------------------------------------
    # Standard Mname ordering
    # --------------------------------------------------------

    mname_order = [
        "M1", "M2", "M3", "M4", "M5", "M6", "M7",
        "Q1", "Q2", "Q3",
        "Y1", "Y2", "Y3",
    ]

    present_contracts = set(data[contract_col].dropna().unique())
    unknown_contracts = (present_contracts - set(mname_order))
    if unknown_contracts:
        raise ValueError(f"Unknown Mname values detected: {sorted(unknown_contracts)}")

    contracts = [mname for mname in mname_order if mname in present_contracts]

    # --------------------------------------------------------
    # Checks
    # --------------------------------------------------------

    for col in [price_col, maturity_col]:
        data[col] = pd.to_numeric(data[col], errors="raise")

        # Allow NaN, but reject infinite values.
        if not np.isfinite(data[col].dropna().to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values in {col!r}.")

    # --------------------------------------------------------
    # Futures prices
    # --------------------------------------------------------

    price_df = (
        data
        .pivot(
            index=date_col,
            columns=contract_col,
            values=price_col,
        )
        .sort_index()
        .reindex(
            columns=contracts
        )
    )

    # --------------------------------------------------------
    # Time to maturity
    # --------------------------------------------------------

    tau_df = (
        data
        .pivot(
            index=date_col,
            columns=contract_col,
            values=maturity_col,
        )
        .sort_index()
        .reindex(
            columns=contracts
        )
    )

    # --------------------------------------------------------
    # Checks
    # --------------------------------------------------------

    observed = price_df.notna()

    if not observed.any().any():
        raise ValueError("No observed futures prices in the selected sample.")

    # Every observed price must have a valid maturity.
    if (observed & tau_df.isna()).any().any():
        bad_dates = tau_df.index[
            (observed & tau_df.isna()).any(axis=1)
        ]
        raise ValueError(
            "Missing time-to-maturity values for observed prices.\n"
            f"First problematic dates: {list(bad_dates[:10])}"
        )

    if ((tau_df <= 0) & observed).any().any():
        raise ValueError("Observed contracts must have strictly positive time to maturity.")

    # Number of unique maturities among observed contracts per date
    observed_tau = tau_df.where(observed)
    n_unique = observed_tau.nunique(axis=1)
    n_observed = observed.sum(axis=1)

    duplicate_dates = tau_df.loc[n_unique < n_observed]

    if not duplicate_dates.empty:
        raise ValueError(
            "Some dates contain duplicate time-to-maturity values among observed contracts.\n"
            f"First problematic dates: {list(duplicate_dates.index[:10])}"
        )

    # --------------------------------------------------------
    # Normalize futures prices
    # --------------------------------------------------------

    if normalize:
        price_scale = float(data[price_col].mean())
        if (
            not np.isfinite(price_scale)
            or price_scale == 0.0
        ):
            raise ValueError("Invalid price normalization scale.")
        price_df = price_df / price_scale
    else:
        price_scale = 1.0

    # --------------------------------------------------------
    # Convert to arrays
    # --------------------------------------------------------

    y = price_df.to_numpy(dtype=float)

    tau = tau_df.to_numpy(dtype=float)

    dates = pd.DatetimeIndex(price_df.index)

    contracts = np.asarray(contracts)

    # --------------------------------------------------------
    # Time steps in trading years
    # --------------------------------------------------------

    reference_dates = pd.DatetimeIndex(original_dates["Trade Date"])

    reference_dates = reference_dates.unique().sort_values()

    # Position of each retained date in the original calendar
    positions = reference_dates.get_indexer(dates)

    if np.any(positions < 0):
        raise ValueError("Some observation dates are absent from the original trading calendar.")

    dt = np.zeros(len(dates), dtype=float)

    # Transition from the initial distribution to the first observation
    dt[0] = initial_dt

    # Transitions between successive retained observations
    dt[1:] = np.diff(positions) / 252.0

    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("All time steps must be finite and strictly positive.")

    return y, tau, dates, contracts, price_scale, dt