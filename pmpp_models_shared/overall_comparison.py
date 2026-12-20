import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --------------------------------------------------
# RMSE across sub-periods
# --------------------------------------------------

periods = [
    "2009–2013",
    "2014–2019",
    "2020–2021",
    "2022–2024",
    "Overall"
]

rmse_periods = {
    "Schwartz–Smith": [0.55119, 0.40281, 0.50903, 0.54807, 0.49397],    # correct values
    "OU–BM":         [1.03234, 0.41533, 0.45674, 0.52092, 0.68934],     # correct values
    "Two OU":        [0.50697, 0.42516, 0.41630, 0.47355, 0.46005],     # correct values
    "Three OU":      [0.21014, 0.14134, 0.16821, 0.17766, 0.17527],     # correct values
    "CIR–OU":        [0.52333, 0.41006, 0.49339, 0.53511, 0.48199],     # correct values
    "Coupled drift": [0.47995, 0.43409, 0.41678, 0.47231, 0.45389]      # correct values
}

# --------------------------------------------------
# RMSE across rolling contracts
# --------------------------------------------------

contracts = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3", "Y1", "Y2"
]

rmse_contracts = {
    "Schwartz–Smith": [ # correct values
        0.857755, 0.440337, 0.233975, 0.236810, 0.324518, 0.395340,
        0.437244, 0.473585, 0.465795, 0.426739, 0.318212, 0.842287
    ],
    "OU–BM": [ # correct values
        0.96411, 0.59856, 0.48162, 0.50259, 0.56473, 0.61405,
        0.64508, 0.67893, 0.68152, 0.67968, 0.65814, 0.99885
    ],
    "Two OU": [ # correct values
        0.82044, 0.39638, 0.22480, 0.26254, 0.34359, 0.39778,
        0.42120, 0.42211, 0.38620, 0.36585, 0.34549, 0.74464
    ],
    "Three OU": [ # correct values
        0.27501, 0.12728, 0.17966, 0.17423, 0.15235, 0.13113,
        0.11587, 0.13093, 0.17175, 0.20199, 0.16549, 0.21385
    ],
    "CIR–OU": [ # correct values
        0.88312, 0.43110, 0.20738, 0.23055, 0.33232, 0.40480,
        0.44249, 0.45980, 0.42331, 0.37185, 0.31726, 0.79033
    ],
    "Coupled drift": [ # correct values
        0.80398, 0.39191, 0.22390, 0.25777, 0.33742, 0.39264,
        0.41761, 0.42229, 0.38951, 0.36301, 0.33078, 0.73538
    ]
}

# --------------------------------------------------
# Model colours and line styles
# --------------------------------------------------

colors = {
    "Schwartz–Smith": "C9",
    "OU–BM":         "C0",
    "Two OU":        "C1",
    "Three OU":      "C2",
    "CIR–OU":        "C3",
    "Coupled drift": "C4"
}

linestyles = {
    model: "-" if model == "Schwartz–Smith" else "-"
    for model in colors
}

# --------------------------------------------------
# Figure settings
# --------------------------------------------------

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10
})

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(13, 4),
    sharey=True,
    gridspec_kw={"width_ratios": [1, 1]}
)

# --------------------------------------------------
# Panel (a): RMSE across sub-periods
# --------------------------------------------------

x = np.arange(len(periods), dtype=float)
x[-1] += 0.3

n_models = len(rmse_periods)
width = 0.12

for i, (model, values) in enumerate(rmse_periods.items()):

    offset = (i - (n_models - 1) / 2) * width

    ax1.bar(
        x + offset,
        values,
        width=width * 0.80,
        color=colors[model],
        edgecolor="black",
        linewidth=0.3,
        #alpha=0.85
    )

ax1.axvline(
    (x[-2] + x[-1]) / 2,
    color="grey",
    linestyle="--",
    linewidth=0.8
)

ax1.set_xticks(x)
ax1.set_xticklabels(periods)
ax1.set_ylabel("RMSE (USD/barrel)")
ax1.set_xlabel("Sub-period")

# --------------------------------------------------
# Panel (b): RMSE across rolling contracts
# --------------------------------------------------

x_contracts = np.arange(len(contracts))

for model, values in rmse_contracts.items():

    ax2.plot(
        x_contracts,
        values,
        color=colors[model],
        linestyle=linestyles[model],
        linewidth=1.5,
        marker="o",
        markersize=3.5
    )

ax2.set_xticks(x_contracts)
ax2.set_xticklabels(contracts)
ax2.set_xlabel("Rolling futures contract")
ax2.tick_params(axis="y", labelleft=True)

# --------------------------------------------------
# Common axis formatting
# --------------------------------------------------

for ax in (ax1, ax2):

    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")


# --------------------------------------------------
# Shared legend
# --------------------------------------------------

handles = [
    Line2D(
        [0], [0],
        color=colors[model],
        linestyle=linestyles[model],
        linewidth=2,
        marker="o",
        markersize=4,
        label=model
    )
    for model in colors
]

fig.legend(
    handles=handles,
    loc="upper center",
   # bbox_to_anchor=(0.5, 0.98),
    ncol=6,
    frameon=False
)

# --------------------------------------------------
# Layout and export
# --------------------------------------------------

fig.subplots_adjust(
    top=0.9,
    bottom=0.15,
    wspace=0.15
)


plt.show()









# --------------------------------------------------
# KS statistics across rolling contracts
# --------------------------------------------------

contracts = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3", "Y1", "Y2"
]

ks_contracts = {
    "Schwartz–Smith": [ # correct values
        0.125734, 0.123952, 0.120852, 0.118557, 0.115951, 0.113501,
        0.110499, 0.101846, 0.091631, 0.084107, 0.066744, 0.054263
    ],
    "OU–BM": [ # correct values
        0.07394, 0.07965, 0.08382, 0.08231, 0.08369, 0.08322,
        0.08294, 0.08378, 0.08250, 0.08408, 0.08016, 0.07391
    ],
    "Two OU": [ # correct values
        0.02536, 0.02792, 0.02843, 0.03026, 0.03352, 0.03518,
        0.03733, 0.04297, 0.04824, 0.05740, 0.05993, 0.06474
    ],
    "Three OU": [ # correct values
        0.04273, 0.04732, 0.05184, 0.05124, 0.05585, 0.05624,
        0.05808, 0.06135, 0.06504, 0.07206, 0.07544, 0.07704
    ],
    "CIR–OU": [ # correct values
        0.08599, 0.08564, 0.08528, 0.08585, 0.08492, 0.08562,
        0.08552, 0.08395, 0.07820, 0.07738, 0.06825, 0.05230
    ],
    "Coupled drift": [ # correct values
        0.03379, 0.03666, 0.03767, 0.03972, 0.04284, 0.04447,
        0.04636, 0.04984, 0.05394, 0.05939, 0.05788, 0.05525
    ]
}

# --------------------------------------------------
# Model colours
# --------------------------------------------------

colors = {
    "Schwartz–Smith": "C9",
    "OU–BM":         "C0",
    "Two OU":        "C1",
    "Three OU":      "C2",
    "CIR–OU":        "C3",
    "Coupled drift": "C4"
}

# --------------------------------------------------
# Figure settings
# --------------------------------------------------

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10
})

fig, ax = plt.subplots(figsize=(7.5, 3.8))

x_contracts = np.arange(len(contracts))

# --------------------------------------------------
# Plot KS statistics
# --------------------------------------------------

for model, values in ks_contracts.items():

    ax.plot(
        x_contracts,
        values,
        color=colors[model],
        linestyle="-",
        linewidth=1.5,
        marker="o",
        markersize=3.5,
        label=model
    )

# --------------------------------------------------
# Axis formatting
# --------------------------------------------------

ax.set_xticks(x_contracts)
ax.set_xticklabels(contracts)
ax.set_xlabel("Rolling futures contract")
ax.set_ylabel("KS statistic")

ax.set_ylim(bottom=0)

ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)

# Full rectangular border
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(0.8)
    spine.set_color("black")

# --------------------------------------------------
# Legend
# --------------------------------------------------

fig.legend(
    loc="center right",
    #bbox_to_anchor=(0.5, 0.02),
    ncol=1,
    frameon=False
)

# --------------------------------------------------
# Layout and export
# --------------------------------------------------

fig.subplots_adjust(
    top=0.95,
    bottom=0.15,
    right=0.77,
)

# fig.savefig("ks_model_comparison.pdf", bbox_inches="tight")

plt.show()










import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# Rolling futures contracts
# --------------------------------------------------

contracts = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3", "Y1", "Y2"
]

x_contracts = np.arange(len(contracts))

# --------------------------------------------------
# Raw KS statistics
# --------------------------------------------------

ks_maps = {
    "Linear": {
        "OU–BM": [
            0.05318, 0.05903, 0.06318, 0.06180, 0.06345, 0.06340,
            0.06361, 0.06574, 0.06642, 0.07109, 0.07196, 0.07097
        ],
        "Two OU": [
            0.05171, 0.05769, 0.06188, 0.06061, 0.06230, 0.06223,
            0.06248, 0.06490, 0.06536, 0.07006, 0.07026, 0.06606
        ],
        "Three OU": [
            0.05609, 0.05664, 0.05997, 0.05850, 0.05952, 0.05981,
            0.06045, 0.06353, 0.06445, 0.06972, 0.07049, 0.06534
        ],
        "CIR–OU": [
            0.04905, 0.05481, 0.05889, 0.05725, 0.06094, 0.06017,
            0.06094, 0.06175, 0.06269, 0.06883, 0.06422, 0.05437
        ],
        "Coupled drift": [
            0.04593, 0.05245, 0.05698, 0.05582, 0.05894, 0.05901,
            0.05990, 0.06199, 0.06392, 0.06874, 0.06931, 0.06435
        ]
    },

    "Cubic": {
        "OU–BM": [
            0.07394, 0.07965, 0.08382, 0.08231, 0.08369, 0.08322,
            0.08294, 0.08378, 0.08250, 0.08408, 0.08016, 0.07391
        ],
        "Two OU": [
            0.02536, 0.02792, 0.02843, 0.03026, 0.03352, 0.03518,
            0.03733, 0.04297, 0.04824, 0.05740, 0.05993, 0.06474
        ],
        "Three OU": [
            0.04273, 0.04732, 0.05184, 0.05124, 0.05585, 0.05624,
            0.05808, 0.06135, 0.06504, 0.07206, 0.07544, 0.07704
        ],
        "CIR–OU": [
            0.08599, 0.08564, 0.08528, 0.08585, 0.08492, 0.08562,
            0.08552, 0.08395, 0.07820, 0.07738, 0.06825, 0.05230
        ],
        "Coupled drift": [
            0.03379, 0.03666, 0.03767, 0.03972, 0.04284, 0.04447,
            0.04636, 0.04984, 0.05394, 0.05939, 0.05788, 0.05525
        ]
    },

    "Fifth-degree": {
        "OU–BM": [
            0.06482, 0.06982, 0.07390, 0.07241, 0.07337, 0.07300,
            0.07268, 0.07392, 0.07284, 0.07468, 0.07252, 0.06641
        ],
        "Two OU": [
            0.02873, 0.02898, 0.02954, 0.03239, 0.03492, 0.03822,
            0.04005, 0.04503, 0.05043, 0.06017, 0.06457, 0.07308
        ],
        "Three OU": [
            0.05263, 0.05813, 0.06236, 0.06131, 0.06361, 0.06407,
            0.06481, 0.06841, 0.07001, 0.07634, 0.07828, 0.07895
        ],
        "CIR–OU": [
            0.03363, 0.03767, 0.04084, 0.04299, 0.04586, 0.04845,
            0.04996, 0.05431, 0.05893, 0.06555, 0.06180, 0.05581
        ],
        "Coupled drift": [
            0.03863, 0.04052, 0.04141, 0.04312, 0.04532, 0.04682,
            0.04867, 0.05098, 0.05502, 0.06137, 0.06113, 0.06648
        ]
    }
}

# --------------------------------------------------
# Convert values to NumPy arrays
# --------------------------------------------------

ks_maps = {
    degree: {
        model: np.asarray(values)
        for model, values in model_data.items()
    }
    for degree, model_data in ks_maps.items()
}

# --------------------------------------------------
# Model colours
# --------------------------------------------------

colors = {
    "OU–BM":         "C0",
    "Two OU":        "C1",
    "Three OU":      "C2",
    "CIR–OU":        "C3",
    "Coupled drift": "C4"
}

models = list(colors.keys())

# --------------------------------------------------
# Common figure settings
# --------------------------------------------------

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10
})

# --------------------------------------------------
# Common axis formatting
# --------------------------------------------------

def format_axis(ax):

    ax.set_xticks(x_contracts)
    ax.set_xticklabels(contracts)
    ax.set_xlabel("Rolling futures contract")

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    ax.tick_params(axis="y", labelleft=True)

    # Full rectangular border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")



# --------------------------------------------------
# Calculate KS differences relative to the cubic map
# --------------------------------------------------

ks_differences = {
    degree: {
        model: np.asarray(ks_maps[degree][model])
        - np.asarray(ks_maps["Cubic"][model])
        for model in models
    }
    for degree in ["Linear", "Fifth-degree"]
}

# --------------------------------------------------
# Figure settings
# --------------------------------------------------

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 4),
    sharey=True
)

panel_titles = {
    "Linear": "Linear − Cubic",
    "Fifth-degree": "Fifth-degree − Cubic"
}

# --------------------------------------------------
# Plot KS differences
# --------------------------------------------------

for ax, degree in zip(axes, ["Linear", "Fifth-degree"]):

    for model in models:

        ax.plot(
            x_contracts,
            ks_differences[degree][model],
            color=colors[model],
            linestyle="-",
            linewidth=1.5,
            marker="o",
            markersize=3.5,
            label=model
        )

    # Reference line at zero
    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=0.8,
        alpha=0.6
    )

    # --------------------------------------------------
    # Axis formatting
    # --------------------------------------------------

    ax.set_title(panel_titles[degree])

    ax.set_xticks(x_contracts)
    ax.set_xticklabels(contracts)

    ax.set_xlabel("Rolling futures contract")

    ax.tick_params(axis="y", labelleft=True)

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    # Full rectangular border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")

# --------------------------------------------------
# Common y-axis limits
# --------------------------------------------------

axes[0].set_ylim(-0.06, 0.04)
axes[0].set_yticks(np.arange(-0.06, 0.041, 0.02))
axes[0].set_ylabel("Difference in KS statistic")

# --------------------------------------------------
# Common legend on the right
# --------------------------------------------------

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="center right",
    bbox_to_anchor=(0.99, 0.53),
    ncol=1,
    frameon=False
)

# --------------------------------------------------
# Layout and export
# --------------------------------------------------

fig.subplots_adjust(
    left=0.08,
    right=0.87,
    top=0.91,
    bottom=0.15,
    wspace=0.15
)

# fig.savefig(
#     "ks_polynomial_map_differences.pdf",
#     bbox_inches="tight"
# )

plt.show()





# --------------------------------------------------
# Figure settings
# --------------------------------------------------

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 4),
    sharey=True
)

# --------------------------------------------------
# Plot KS statistics in levels
# --------------------------------------------------

for ax, degree in zip(axes, ["Linear", "Fifth-degree"]):

    for model in models:

        ax.plot(
            x_contracts,
            ks_maps[degree][model],
            color=colors[model],
            linestyle="-",
            linewidth=1.5,
            marker="o",
            markersize=3.5,
            label=model
        )

    # --------------------------------------------------
    # Axis formatting
    # --------------------------------------------------

    ax.set_title(degree)

    ax.set_xticks(x_contracts)
    ax.set_xticklabels(contracts)

    ax.set_xlabel("Rolling futures contract")

    ax.tick_params(axis="y", labelleft=True)

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    # Full rectangular border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")

# --------------------------------------------------
# Common y-axis limits
# --------------------------------------------------

axes[0].set_ylim(0.018, 0.082)
axes[0].set_yticks(np.arange(0.01, 0.081, 0.01))
axes[0].set_ylabel("KS statistic")

# --------------------------------------------------
# Common legend on the right
# --------------------------------------------------

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="center right",
    bbox_to_anchor=(0.99, 0.53),
    ncol=1,
    frameon=False
)

# --------------------------------------------------
# Layout and export
# --------------------------------------------------

fig.subplots_adjust(
    left=0.08,
    right=0.87,
    top=0.91,
    bottom=0.15,
    wspace=0.15
)

# fig.savefig(
#     "ks_polynomial_map_levels.pdf",
#     bbox_inches="tight"
# )

plt.show()