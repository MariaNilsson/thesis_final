import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Load filtered latent states
# --------------------------------------------------

selected_mnames = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3", "Y1", "Y2",
]

start_date = pd.Timestamp("2009-01-01")
end_date = pd.Timestamp("2024-12-31")

period_tag = f"{start_date.year}-{end_date.year}"
contract_tag = "-".join(selected_mnames)
run_tag = f"{period_tag}_{contract_tag}"

linear_path = Path(f"final/pmpp2_two_ou/results/ekf_results_{run_tag}_linear.csv")
cubic_path = Path(f"final/pmpp2_two_ou/results/ekf_results_{run_tag}_cubic.csv")
fifth_path = Path(f"final/pmpp2_two_ou/results/ekf_results_{run_tag}_fifth.csv")

states_linear = pd.read_csv(linear_path, parse_dates=["Trade Date"])
states_cubic = pd.read_csv(cubic_path, parse_dates=["Trade Date"])
states_fifth = pd.read_csv(fifth_path, parse_dates=["Trade Date"])

# Adjust column names if necessary
factor_cols = ["X1_filtered", "X2_filtered"]

z_linear = states_linear[factor_cols].sum(axis=1, skipna=False).dropna()
z_cubic = states_cubic[factor_cols].sum(axis=1, skipna=False).dropna()
z_fifth = states_fifth[factor_cols].sum(axis=1, skipna=False).dropna()

# --------------------------------------------------
# 2. Estimated polynomial map parameters
# --------------------------------------------------

# Cubic map
delta_3 = 0.9197055554912614
beta_3 = 2.304015527914138

# Fifth-degree map
delta_5 = -1.0290511763557255
beta_5 = 3.0274973536566083
b_5 = 0.5371252155795614
a_5 = 0.963211299142294

# --------------------------------------------------
# 3. Polynomial maps
# --------------------------------------------------

def phi_linear(z):
    return z


def phi_cubic(z):
    return delta_3 + z + beta_3**2 * z**3


def phi_fifth(z):
    return (
        delta_5
        + z
        + beta_5**2 * ((z - b_5)**3 + b_5**3)
        + a_5**2 * z**5
    )


# --------------------------------------------------
# 4. First derivatives
# --------------------------------------------------

def dphi_linear(z):
    return np.ones_like(z)


def dphi_cubic(z):
    return 1 + 3 * beta_3**2 * z**2


def dphi_fifth(z):
    return (
        1
        + 3 * beta_5**2 * (z - b_5)**2
        + 5 * a_5**2 * z**4
    )


# --------------------------------------------------
# 5. Empirically relevant state ranges
# --------------------------------------------------

ranges = {
    "Linear": np.percentile(z_linear, [1, 99]),
    "Cubic": np.percentile(z_cubic, [1, 99]),
    "Fifth-degree": np.percentile(z_fifth, [1, 99])
}

# Common plotting interval with a small margin
z_min = min(r[0] for r in ranges.values())
z_max = max(r[1] for r in ranges.values())

margin = 0.10 * (z_max - z_min)

z = np.linspace(-0.85, 1.8, 1500)

# --------------------------------------------------
# 6. Plot settings
# --------------------------------------------------

colors = {
    "Linear": "tab:blue",
    "Cubic": "tab:orange",
    "Fifth-degree": "tab:green"
}

maps = {
    "Linear": phi_linear,
    "Cubic": phi_cubic,
    "Fifth-degree": phi_fifth
}

derivatives = {
    "Linear": dphi_linear,
    "Cubic": dphi_cubic,
    "Fifth-degree": dphi_fifth
}

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4),
    sharex=True
)

# --------------------------------------------------
# 7. Plot polynomial maps and derivatives
# --------------------------------------------------

for ax, functions in zip(axes, [maps, derivatives]):

    for name, function in functions.items():

        lower, upper = ranges[name]

        # Dashed lines for 1st and 99th percentiles
        ax.axvline(
            lower,
            color=colors[name],
            linestyle="--",
            linewidth=0.8,
            alpha=0.6
        )
        ax.axvline(
            upper,
            color=colors[name],
            linestyle="--",
            linewidth=0.8,
            alpha=0.6
        )

        # Polynomial map or derivative
        ax.plot(
            z,
            function(z),
            color=colors[name],
            linewidth=1.5,
            label=name
        )

    ax.set_xlabel(r"Latent factor sum $z$", fontsize=11)
    ax.grid(alpha=0.2)

    ax.set_xlim(-0.85, 1.8)
    ax.axvline(0, color="grey", linewidth=0.5)

axes[0].set_title("Polynomial maps", fontsize=11)
axes[0].set_ylabel(r"$\Phi(z)$", fontsize=11)

axes[1].set_title("First derivatives", fontsize=11)
axes[1].set_ylabel(r"$\Phi'(z)$", fontsize=11)

# Shared legend
handles, labels = axes[0].get_legend_handles_labels()

fig.tight_layout()


plt.show()

# --------------------------------------------------
# 8. Print empirical intervals
# --------------------------------------------------

for name, (lower, upper) in ranges.items():
    print(f"{name:15s}: [{lower:.4f}, {upper:.4f}]")