from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import norm
from scipy.special import roots_hermitenorm


# ============================================================
# SETTINGS
# ============================================================

run_tag = "2009-2024_M1-M2-M3-M4-M5-M6-M7-Q1-Q2-Q3-Y1-Y2_cubic"
results_dir = Path("final/pmpp2_two_ou/results")
states_path = results_dir / f"ekf_results_{run_tag}.csv"
parameters_path = results_dir / f"parameters_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"
options_path = Path("final/data/wti_vanilla_options_filtered.csv")
output_dir = Path("final/option_pricing/results/pmpp2_two_ou_cubic/appendix")

contract = "Q1"
periods = [
    ("2013–2019", "2013-01-01", "2019-12-31"),
    ("2020–2021", "2020-01-01", "2021-12-31"),
    ("2022–2024", "2022-01-01", "2024-12-31"),
]

selected_dates = ["2014-07-01", "2020-12-31", "2023-01-30"]
colours = ["C0", "C1", "C2"]
centre_prices = True
tau_gap = 3 / 252
show_plots = True
save_moments = False
figsize = (12, 4.0)
line_width = 1.2
marker_size = 3.5
spine_width = 0.8
plot_std_range = 3.5
price_density_std_range = 4.0
density_evaluation_std_range = 7.0
n_grid = 1601


# ============================================================
# PART I: LOAD CALIBRATION AND Q1 MATURITIES
# ============================================================

def load_inputs():
    states = pd.read_csv(states_path, parse_dates=["Trade Date"])
    if states["Trade Date"].isna().any() or states["Trade Date"].duplicated().any():
        raise ValueError("Invalid or duplicated filtered-state dates.")
    params = pd.read_csv(parameters_path)
    if params["parameter"].duplicated().any():
        raise ValueError("Duplicated parameter names.")
    p = params.set_index("parameter")["estimate"].astype(float)

    if summary_path.is_file():
        scale = float(pd.read_csv(summary_path)["price_scale"].iloc[0])
    else:
        print("Fit summary unavailable; recovering price_scale from the state file.")
        needed = ["implied_spot_price", "spot_normalized"]
        if not set(needed).issubset(states.columns):
            raise FileNotFoundError(f"Missing fit summary: {summary_path}")
        nonzero = states["spot_normalized"].abs() > 1e-10
        ratios = (states.loc[nonzero, needed[0]] / states.loc[nonzero, needed[1]]).to_numpy()
        if not len(ratios) or not np.isfinite(ratios).all():
            raise ValueError("Cannot recover price scale.")
        scale = float(np.median(ratios))
        np.testing.assert_allclose(ratios, scale, rtol=1e-9, atol=1e-9)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid price normalization factor.")
    cols = ["Trade Date", "Futures Mname", "Time to maturity", "Time to maturity in business days", "Last Trade Date", "Expiry Date"]
    opt = pd.read_csv(options_path, usecols=cols,
                      parse_dates=["Trade Date", "Last Trade Date", "Expiry Date"])
    q = opt.loc[opt["Futures Mname"].eq(contract)].drop(columns="Futures Mname").drop_duplicates()
    if q.empty or q["Trade Date"].duplicated().any():
        raise ValueError("No contract observations or inconsistent maturity across strikes on a date.")
    if q.isna().any().any() or not (q["Trade Date"] < q["Last Trade Date"]).all() or not (q["Last Trade Date"] < q["Expiry Date"]).all():
        raise ValueError("Invalid option or futures expiry dates.")
    np.testing.assert_allclose(q["Time to maturity"], q["Time to maturity in business days"]/252, rtol=0, atol=1e-12)
    q = q.merge(states[["Trade Date", "X1_filtered", "X2_filtered"]], on="Trade Date", how="left", validate="one_to_one").sort_values("Trade Date")
    if not np.isfinite(q[["X1_filtered", "X2_filtered", "Time to maturity"]]).all().all() or not (q["Time to maturity"] > 0).all():
        raise ValueError("Missing states or invalid maturities.")
    return q, p, scale

# ============================================================
# PART II: RISK-NEUTRAL CONDITIONAL DISTRIBUTIONS
# ============================================================
def calculate_moments(data, p, scale):
    k1, k2, mu, sigma1, sigma2, rho, delta, gamma = (float(p[k]) for k in
        ["kappa_1", "kappa_2", "mu_1_q", "sigma_1", "sigma_2", "rho", "delta", "gamma"])
    if not np.isfinite([k1,k2,mu,sigma1,sigma2,rho,delta,gamma]).all() or not (0 < k1 < k2 and sigma1 > 0 and sigma2 > 0 and abs(rho) < 1 and gamma > 0):
        raise ValueError("Invalid cubic two-OU parameters.")

    def covariance(tau):
        v1 = sigma1**2 * (-np.expm1(-2*k1*tau))/(2*k1)
        v2 = sigma2**2 * (-np.expm1(-2*k2*tau))/(2*k2)
        c12 = rho*sigma1*sigma2*(-np.expm1(-(k1+k2)*tau))/(k1+k2)
        return v1, v2, c12

    tau = data["Time to maturity"].to_numpy()
    tau_f = tau + tau_gap
    x1, x2 = data["X1_filtered"].to_numpy(), data["X2_filtered"].to_numpy()
    a1, a2 = np.exp(-k1*tau_gap), np.exp(-k2*tau_gap)
    b = mu*(-np.expm1(-k1*tau_gap))
    m1 = mu + (x1-mu)*np.exp(-k1*tau)
    m2 = x2*np.exp(-k2*tau)
    v1, v2, c12 = covariance(tau)
    m = b+a1*m1+a2*m2
    s2 = a1*a1*v1+a2*a2*v2+2*a1*a2*c12
    v1g,v2g,cg = covariance(tau_gap)
    q_gap = v1g+v2g+2*cg
    B = 1+3*gamma*q_gap
    if not np.all(s2 > 0) or not q_gap > 0:
        raise ValueError("Nonpositive conditional variance.")
    def g(y):
        return scale*(delta+B*y+gamma*y**3)
    def g_prime(y):
        return scale*(B+3*gamma*y*y)

    F = scale*(delta+B*m+gamma*(m**3+3*m*s2))
    mT = mu+(x1-mu)*np.exp(-k1*tau_f)+x2*np.exp(-k2*tau_f)
    v1T,v2T,cT = covariance(tau_f)
    qT = v1T+v2T+2*cT
    np.testing.assert_allclose(m,mT,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(s2+q_gap,qT,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(F,scale*(delta+mT+gamma*(mT**3+3*mT*qT)),rtol=1e-10,atol=1e-10)
    data = data.assign(conditional_Y_mean=m, conditional_Y_std=np.sqrt(s2), futures_mean=F,
                       futures_maturity_years=tau_f)
    return data, g, g_prime, q_gap


def select_cases(data):
    if selected_dates is not None and len(selected_dates) != len(periods):
        raise ValueError("Supply exactly one date per subperiod.")
    cases = []
    for i, (label, start, end) in enumerate(periods):
        group = data.loc[data["Trade Date"].between(pd.Timestamp(start),pd.Timestamp(end))].copy()
        if group.empty:
            raise ValueError(f"Empty period: {label}")
        median = group["conditional_Y_mean"].median()
        if selected_dates is None:
            row = group.loc[(group["conditional_Y_mean"]-median).abs().idxmin()].copy()
        else:
            match = group.loc[group["Trade Date"].eq(pd.Timestamp(selected_dates[i]))]
            if len(match) != 1:
                raise ValueError(f"Date {selected_dates[i]} not in the {label} {contract} sample.")
            row = match.iloc[0].copy()
        row["Period"] = label
        row["period_median_Y_mean"] = median
        row["period_n_dates"] = len(group)
        cases.append(row)
    return pd.DataFrame(cases).reset_index(drop=True)


def add_price_moments(cases, g):
    nodes, weights = roots_hermitenorm(32)
    weights /= np.sqrt(2*np.pi)
    m = cases["conditional_Y_mean"].to_numpy()[:,None]
    s = cases["conditional_Y_std"].to_numpy()[:,None]
    f = g(m+s*nodes)
    mean = f @ weights
    np.testing.assert_allclose(mean,cases["futures_mean"],rtol=1e-11,atol=1e-10)
    d = f-mean[:,None]
    var = d**2 @ weights
    return cases.assign(futures_std=np.sqrt(var),
                        futures_skewness=(d**3 @ weights)/var**1.5,
                        futures_excess_kurtosis=(d**4 @ weights)/var**2-3)

# ============================================================
# PART III: FIGURE
# ============================================================
def plot_distributions(cases, g, g_prime):
    fig, axes = plt.subplots(1,3,figsize=figsize)
    means = cases["conditional_Y_mean"].to_numpy()
    stds = cases["conditional_Y_std"].to_numpy()
    fmeans = cases["futures_mean"].to_numpy()
    ymin = min(0.,np.min(means-plot_std_range*stds))
    ymax = max(0.,np.max(means+plot_std_range*stds))
    y_grid = np.linspace(ymin,ymax,n_grid)
    pad = 0.025*(ymax-ymin)
    for ax in axes[:2]:
        ax.set_xlim(ymin-pad,ymax+pad)
        ax.axvline(0,color="0.55",ls=":",lw=.8,zorder=1)
    axes[1].plot(y_grid,g(y_grid),color="black",lw=line_width,zorder=2)
    handles = []
    for i, row in cases.iterrows():
        c = colours[i]
        m,s,F = means[i],stds[i],fmeans[i]
        axes[0].plot(y_grid,norm.pdf(y_grid,loc=m,scale=s),color=c,lw=line_width)
        axes[0].axvline(m,color=c,ls="--",lw=.7,alpha=.8)
        points = norm.ppf([0.01, 0.5, 0.99], loc=m, scale=s)
        axes[1].axvline(
            points[0], color=c, ls="--", lw=.7, alpha=.7
        )
        axes[1].axvline(points[2], color=c, ls="--", lw=.7, alpha=.7)


        yy = np.linspace(m-density_evaluation_std_range*s,m+density_evaluation_std_range*s,n_grid)
        ff = g(yy)
        axes[2].plot(ff-F if centre_prices else ff,
                     norm.pdf(yy,loc=m,scale=s)/g_prime(yy),color=c,lw=line_width)
        handles.append(Line2D([0],[0],color=c,lw=line_width,
            label=f"{row['Trade Date']:%Y-%m-%d}"))
    if centre_prices:
        bound = price_density_std_range * cases["futures_std"].max()
        axes[2].set_xlim(-bound,bound)
        axes[2].axvline(0,color="0.55",ls=":",lw=.8,zorder=1)
    else:
        std = cases["futures_std"].to_numpy()
        axes[2].set_xlim(np.min(fmeans-price_density_std_range*std),
                         np.max(fmeans+price_density_std_range*std))
    axes[0].set(xlabel=r"$m(U,T)$",ylabel="Density",title=r"(a) Conditional distribution of $m(U,T)$")
    axes[1].set(xlabel=r"$m(U,T)$",ylabel="$F(U,T)$ (USD/bbl)",title="(b) Cubic futures pricing map")
    axes[2].set(xlabel=(r"$F(U,T)-\mathbb{E}^{\mathbb{Q}}[F(U,T)\mid \mathcal{F}_t]$ (USD/bbl)"
                         if centre_prices else "Futures price (USD/bbl)"),
                ylabel="Density",title="(c) Conditional futures price distribution")
    for ax in axes:
        ax.grid(alpha=.18,linewidth=.6)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(10)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(spine_width)
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.025),ncol=3,frameon=False,fontsize=10)
    fig.tight_layout(rect=(0,.08,1,1),w_pad=1.3)
    return fig


def main():
    data,p,scale = load_inputs()
    data,g,g_prime,q_gap = calculate_moments(data,p,scale)
    cases = add_price_moments(select_cases(data),g)
    print(f"{contract} sample: {len(data):,} trading dates; price_scale={scale:.8f}; gap variance={q_gap:.8g}")
    report_cols = ["Period","Trade Date","Time to maturity in business days","conditional_Y_mean","conditional_Y_std",
                   "period_median_Y_mean","futures_mean","futures_std","futures_skewness","futures_excess_kurtosis"]
    print(cases[report_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    ))
    fig = plot_distributions(cases,g,g_prime)
    if show_plots:
        plt.show(block=True)
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
