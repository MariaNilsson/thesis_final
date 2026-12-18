import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import ndtr, roots_legendre
from scipy.integrate import quad, IntegrationWarning
from scipy.stats import ncx2
from scipy.optimize import brentq
from time import perf_counter
import warnings



# ============================================================
# SETTINGS
# ============================================================

use_observed_futures = True

pricing_method = (
    "Observed futures prices"
    if use_observed_futures
    else "Model-implied futures prices"
)

print(f"Pricing method: {pricing_method}")

selected_contracts = [
    "M1", "M2", "M3", "M4", "M5", "M6", "M7",
    "Q1", "Q2", "Q3"
]

smile_contracts = ["M1", "M4", "Q1"]
smile_periods = [
    ("2013–2019", "2013-01-01", "2019-12-31"),
    ("2020–2021", "2020-01-01", "2021-12-31"),
    ("2022–2024", "2022-01-01", "2024-12-31"),
]

save_outputs = True
show_plots = True

quadrature_order = 24
quadrature_high_order = 40
quadrature_batch_size = 256
quadrature_epsabs = 1e-9
quadrature_epsrel = 1e-9
validation_sample_size = 12
validation_seed = 42
strict_pricing = True

moneyness_groups = {
    -4: "OTM puts",
    -3: "OTM puts",
    -2: "OTM puts",
    -1: "OTM puts",
     0: "ATM",
     1: "OTM calls",
     2: "OTM calls",
     3: "OTM calls",
     4: "OTM calls",
}



# ============================================================
# PART I: EUROPEAN OPTION PRICES
# ============================================================

# ------------------------------------
# 1. Load calibrated model and options
# ------------------------------------

run_tag = "2009-2024_M1-M2-M3-M4-M5-M6-M7-Q1-Q2-Q3-Y1-Y2_cubic"
results_dir = Path("final/pmpp4_cir_ou/results")
state_columns = ["X1_filtered", "X2_filtered"]
mu_1_q_parameter = "mu_1_q"
states_path = results_dir / f"ekf_results_{run_tag}.csv"
parameters_path = results_dir / f"parameters_{run_tag}.csv"
summary_path = results_dir / f"fit_summary_{run_tag}.csv"
options_path = Path("final/data/wti_vanilla_options_filtered.csv")

output_dir = Path("final/option_pricing/results/pmpp4_cir_ou_cubic")
if not use_observed_futures:
    output_dir = output_dir / "model_futures"

if save_outputs:
    output_dir.mkdir(parents=True, exist_ok=True)

for path in (states_path, parameters_path, summary_path, options_path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}. Check the input paths and run_tag in Part I, Step 1.")

states = pd.read_csv(states_path, parse_dates=["Trade Date"])
states = states.sort_values("Trade Date").set_index("Trade Date")
assert states.index.is_unique and states.index.notna().all()

parameters = pd.read_csv(parameters_path)
assert parameters["parameter"].is_unique, "Duplicate parameter names."
p = dict(zip(parameters["parameter"], parameters["estimate"]))

summary = pd.read_csv(summary_path)
price_scale = float(summary["price_scale"].iloc[0])
assert np.isfinite(price_scale) and price_scale > 0
print(f"Price normalization factor: {price_scale:.6f}")

wti_options = pd.read_csv(
    options_path,
    parse_dates=["Trade Date", "Last Trade Date", "Expiry Date"]
)

required_numeric = [
    "Strike Price", "Futures Price", "Discount Factor", "Time to maturity",
    "Time to maturity in business days", "Settlement (Deam.)",
    "Implied Bachelier Volatility", "Delta Bucket",
]
assert np.isfinite(wti_options[required_numeric].to_numpy(dtype=float)).all(), (
    "Non-finite option inputs. Check the filtered data set."
)
assert wti_options[["Trade Date", "Last Trade Date", "Expiry Date"]].notna().all().all(), "Missing dates."
assert (wti_options["Trade Date"] < wti_options["Last Trade Date"]).all()
assert (wti_options["Last Trade Date"] < wti_options["Expiry Date"]).all()
assert wti_options["Put/Call"].isin(["C", "P"]).all(), "Invalid option type."
assert wti_options["Futures Mname"].isin(selected_contracts).all(), (
    "Unexpected futures contract in the filtered data."
)
assert wti_options["Delta Bucket"].isin(range(-4, 5)).all(), "Invalid delta bucket."
assert not wti_options.duplicated(
    ["Trade Date", "Futures Mname", "Delta Bucket"]
).any(), "More than one option per trade date, contract and delta bucket."
assert np.allclose(
    wti_options["Time to maturity"],
    wti_options["Time to maturity in business days"] / 252,
    rtol=0, atol=1e-12
), "Option time to maturity is not measured in years of 252 business days."
assert wti_options["Settlement (Deam.)"].ge(0).all(), "Negative observed option price."
assert wti_options["Implied Bachelier Volatility"].ge(0).all(), "Negative observed volatility."

print(f"Option sample: {wti_options['Trade Date'].min():%Y-%m-%d} to "
      f"{wti_options['Trade Date'].max():%Y-%m-%d}")


# ------------------------------------
# 2. Extract calibrated parameters
# ------------------------------------

required_parameters = ["kappa_1", "kappa_2", mu_1_q_parameter,
                       "sigma_1", "sigma_2", "delta", "gamma"]
missing_parameters = set(required_parameters) - p.keys()
if missing_parameters:
    raise KeyError(f"Missing calibration parameters: {sorted(missing_parameters)}. "
                   f"Available names: {list(p)}. Check the CSV schema in Steps 1-2.")
kappa_1, kappa_2 = float(p["kappa_1"]), float(p["kappa_2"])
mu_1 = float(p[mu_1_q_parameter])
sigma_1, sigma_2 = float(p["sigma_1"]), float(p["sigma_2"])
delta, gamma = float(p["delta"]), float(p["gamma"])  # gamma = beta**2
assert np.isfinite([kappa_1, kappa_2, mu_1, sigma_1, sigma_2, delta, gamma]).all()
assert 0 < kappa_1 < kappa_2 and mu_1 > 0 and sigma_1 > 0 and sigma_2 > 0 and gamma >= 0
nu = 4*kappa_1*mu_1/sigma_1**2

if nu < 2 - 1e-8:
    raise ValueError(f"Risk-neutral CIR Feller condition violated (df={nu:.12g}). Check calibration.")
if "rho" in p and not np.isclose(float(p["rho"]), 0., atol=1e-12, rtol=0):
    raise ValueError("Section 8.4 requires independent factors.")
print(f"Risk-neutral CIR degrees of freedom: {nu:.10f}")


# ------------------------------------
# 3. Match options with filtered states
# ------------------------------------

missing_states = set(state_columns) - set(states.columns)
if missing_states:
    raise KeyError(f"Missing filtered-state columns: {sorted(missing_states)}. "
                   f"Available columns: {list(states.columns)}. "
                   "Set state_columns in Step 1, in CIR/OU order.")
assert len(state_columns) == 2 and len(set(state_columns)) == 2
canonical_columns = ["X1_filtered", "X2_filtered"]
wti_options_cir_ou = wti_options.merge(
    states[state_columns].rename(columns=dict(zip(state_columns, canonical_columns))),
    left_on="Trade Date", right_index=True,
    how="left", validate="many_to_one"
)
assert len(wti_options_cir_ou) == len(wti_options)
assert np.isfinite(wti_options_cir_ou[canonical_columns].to_numpy(dtype=float)).all(), (
    "Missing or non-finite filtered states."
)
print(f"Matched options: {len(wti_options_cir_ou):,}")


# ------------------------------------
# 4. Extract pricing inputs
# ------------------------------------

x_t = wti_options_cir_ou[canonical_columns].to_numpy(dtype=float)
if np.any(x_t[:, 0] < 0):
    raise ValueError("Negative filtered CIR states: the exact transition is undefined. Check the EKF; states are not silently clipped.")
K = wti_options_cir_ou["Strike Price"].to_numpy(dtype=float)
DF = wti_options_cir_ou["Discount Factor"].to_numpy(dtype=float)
F_market = wti_options_cir_ou["Futures Price"].to_numpy(dtype=float)
tau_o = wti_options_cir_ou["Time to maturity"].to_numpy(dtype=float)
tau_gap = 3 / 252
tau_f = tau_o + tau_gap
is_call = wti_options_cir_ou["Put/Call"].eq("C").to_numpy()
cp = np.where(is_call, 1, -1)
assert np.all(tau_o > 0) and np.all(DF > 0)
wti_options_cir_ou["Futures Time to maturity"] = tau_f


# ------------------------------------
# 5. Cubic CIR–OU futures prices (Sections 8.4 and A.3)
# ------------------------------------

def cir_transition(x, tau):
    decay = np.exp(-kappa_1*tau)
    c = sigma_1**2 * (-np.expm1(-kappa_1*tau))/(4*kappa_1)
    return c, decay*x/c

def conditional_sum_moments(x1, x2, tau):
    c, nc = cir_transition(x1, tau)
    mean = c*(nu+nc) + np.exp(-kappa_2*tau)*x2
    var = 2*c**2*(nu+2*nc) + ou_variance(tau)
    third = 8*c**3*(nu+3*nc)
    return mean, var, third

def ou_variance(tau):
    return sigma_2**2*(-np.expm1(-2*kappa_2*tau))/(2*kappa_2)

def futures_price(x1, x2, tau):
    m, v, r = conditional_sum_moments(x1, x2, tau)
    return price_scale*(delta + m + gamma*(m**3+3*m*v+r))


F_model = futures_price(x_t[:, 0], x_t[:, 1], tau_f)
assert np.isfinite(F_model).all()
wti_options_cir_ou["Model Futures Price"] = F_model


# ------------------------------------
# 6. Select underlying futures price
# ------------------------------------

F_pricing = F_market if use_observed_futures else F_model
adjustment = F_pricing - F_model
wti_options_cir_ou["Pricing Futures Price"] = F_pricing
wti_options_cir_ou["Futures Price Adjustment"] = adjustment


# ------------------------------------
# 7. Exact independent conditional distributions at option expiry
# ------------------------------------

c_o, nc_o = cir_transition(x_t[:, 0], tau_o)
ou_mean = np.exp(-kappa_2*tau_o)*x_t[:, 1]
ou_var = ou_variance(tau_o)
ou_std = np.sqrt(ou_var)
assert np.isfinite(np.column_stack([c_o,nc_o,ou_mean,ou_var])).all()
assert np.all(c_o > 0) and np.all(nc_o >= 0) and np.all(ou_var > 0)
wti_options_cir_ou["CIR Transition Scale"] = c_o
wti_options_cir_ou["CIR Noncentrality"] = nc_o
wti_options_cir_ou["OU Conditional Mean"] = ou_mean
wti_options_cir_ou["OU Conditional Variance"] = ou_var

a1, a2 = np.exp(-kappa_1*tau_gap), np.exp(-kappa_2*tau_gap)
b = mu_1*(-np.expm1(-kappa_1*tau_gap))
c_gap = sigma_1**2*(-np.expm1(-kappa_1*tau_gap))/(4*kappa_1)


def gap_coefficients(x):
    nc = a1*x/c_gap
    q = 2*c_gap**2*(nu+2*nc)+ou_variance(tau_gap)
    r = 8*c_gap**3*(nu+3*nc)
    return 1+3*gamma*q, r

xmean = c_o*(nu+nc_o)
xvar = 2*c_o**2*(nu+2*nc_o)
xthird = 8*c_o**3*(nu+3*nc_o)
mean_y = b+a1*xmean+a2*ou_mean
var_y = a1*a1*xvar+a2*a2*ou_var
third_y = a1**3*xthird
q_mean = 2*c_gap**2*nu+4*c_gap*a1*xmean+ou_variance(tau_gap)
r_mean = 8*c_gap**3*nu+24*c_gap**2*a1*xmean
expected_forward = price_scale*(delta+mean_y+gamma*(
    mean_y**3+3*mean_y*var_y+third_y
    +3*(mean_y*q_mean+4*c_gap*a1*a1*xvar)+r_mean))
np.testing.assert_allclose(expected_forward,F_model,rtol=1e-10,atol=1e-10)
np.testing.assert_allclose(expected_forward+adjustment,F_pricing,rtol=1e-10,atol=1e-10)
print("Tower property and martingale anchoring checks passed.")


# ------------------------------------
# 8. European option prices by BIVARIATE numerical integration
# ------------------------------------

INV_SQRT_2PI = 1/np.sqrt(2*np.pi)
TAIL = 12.

outer_groups, group_idx = np.unique(np.column_stack([c_o,nc_o]),axis=0,return_inverse=True)

def outer_rule(order):
    nodes, weights = roots_legendre(order)
    cc, nn = outer_groups.T
    center = np.sqrt(nu+nn)
    lo = np.maximum(0.,center-TAIL)
    hi = center+TAIL
    rr, ww = [], []
    for left,right in ((lo,center),(center,hi)):
        half=(right-left)/2
        r=left[:,None]+half[:,None]*(nodes+1)
        w=half[:,None]*weights*2*r*ncx2.pdf(r*r,nu,nn[:,None])
        rr.append(cc[:,None]*r*r)
        ww.append(w)
    x=np.concatenate(rr,axis=1)
    w=np.concatenate(ww,axis=1)
    assert np.isfinite(x).all() and np.isfinite(w).all() and np.all(w>=0)
    return x,w


def check_outer_rule(x,w):
    cc,nn=outer_groups.T
    mean=cc*(nu+nn)
    var=2*cc**2*(nu+2*nn)
    third=8*cc**3*(nu+3*nn)
    exact=[np.ones_like(mean),mean,mean**2+var,mean**3+3*mean*var+third]
    errors=[]
    for j,target in enumerate(exact):
        calc=np.sum(w*x**j,axis=1)
        errors.append(np.max(np.abs(calc-target)/(1+np.abs(target))))
    return max(errors)

def exercise_root(target,B):
    if gamma==0:
        return target/B
    h=np.sqrt(3*gamma/B)
    return (2/h)*np.sinh(np.arcsinh(1.5*(target/B)*h)/3)

def bivariate_price(indices, direction, x_nodes, x_weights, order):
    nodes,weights=roots_legendre(order)
    result=np.empty(len(indices))
    for start in range(0,len(indices),quadrature_batch_size):
        end=min(start+quadrature_batch_size,len(indices))
        ii=indices[start:end]
        sign=direction[start:end,None]
        x=x_nodes[group_idx[ii]]
        w=x_weights[group_idx[ii]]
        B,r=gap_coefficients(x)
        target=(K[ii,None]-adjustment[ii,None])/price_scale-delta-gamma*r
        root=exercise_root(target,B)
        ymean=b+a1*x+a2*ou_mean[ii,None]
        sd=a2*ou_std[ii,None]
        threshold=sign*(root-ymean)/sd

        outer_sum=np.zeros_like(x)
        for left,right in ((-TAIL,0.),(0.,TAIL)):
            active=threshold<right
            if not active.any():
                continue
            ix,jx=np.nonzero(active)
            lo=np.maximum(threshold[active],left)
            half=(right-lo)/2
            u=lo[:,None]+half[:,None]*(nodes+1)
            root_a=root[active,None]
            sd_a=sd[ix,0,None]
            y=ymean[active,None]+sign[ix,0,None]*sd_a*u
            payoff=price_scale*sd_a*(u-threshold[active,None])*(
                B[active,None]+gamma*(y*y+y*root_a+root_a*root_a))
            integ=half*np.sum(payoff*INV_SQRT_2PI*np.exp(-0.5*u*u)*weights,axis=1)
            outer_sum[ix,jx]+=integ
        result[start:end]=DF[ii]*np.sum(w*outer_sum,axis=1)
    return result

def adaptive_price(i,direction):
    center=np.sqrt(nu+nc_o[i])
    tail=14.
    lo=max(0.,center-tail); hi=center+tail
    def outer_integrand(r_cir):
        x=c_o[i]*r_cir**2
        B,r=gap_coefficients(x)
        target=(K[i]-adjustment[i])/price_scale-delta-gamma*r
        endpoint=target/B
        if gamma==0 or endpoint==0:
            root=endpoint
        else:
            l,h=sorted((0.,endpoint)); pad=1e-12*(1+abs(endpoint))
            root=brentq(lambda y: B*y+gamma*y**3-target,l-pad,h+pad,xtol=1e-14)
        mean=b+a1*x+a2*ou_mean[i]; sd=a2*ou_std[i]
        threshold=direction*(root-mean)/sd
        lower=max(-tail,threshold)
        if lower>=tail:
            return 0.
        def integrand(u):
            x2=ou_mean[i]+direction*ou_std[i]*u
            f=futures_price(x,x2,tau_gap)+adjustment[i]
            return max(direction*(f-K[i]),0.)*INV_SQRT_2PI*np.exp(-0.5*u*u)
        cuts=[lower]+[v for v in (-8.,-3.,0.,3.,8.) if lower<v<tail]+[tail]
        val=sum(quad(integrand,l,h,epsabs=1e-11,epsrel=1e-10,limit=100)[0]
                for l,h in zip(cuts[:-1],cuts[1:]))
        return val*2*r_cir*ncx2.pdf(r_cir*r_cir,nu,nc_o[i])
    cuts=[lo]+[center+v for v in (-8.,-3.,0.,3.,8.) if lo<center+v<hi]+[hi]
    with warnings.catch_warnings():
        warnings.simplefilter("error",IntegrationWarning)
        vals=[quad(outer_integrand,l,h,epsabs=1e-10,epsrel=1e-10,limit=100)
              for l,h in zip(cuts[:-1],cuts[1:])]
    return DF[i]*sum(v for v,_ in vals), DF[i]*sum(e for _,e in vals)


start=perf_counter()
indices=np.arange(len(K))
otm_sign=np.where(F_pricing>=K,-1,1)
intrinsic=DF*np.maximum(cp*(F_pricing-K),0.)
low_x,low_w=outer_rule(quadrature_order)
high_x,high_w=outer_rule(quadrature_high_order)
moment_error=check_outer_rule(high_x,high_w)
print(f"Maximum scaled CIR mass/raw-moment quadrature error: {moment_error:.3e}")
if moment_error>1e-9:
    raise ArithmeticError("CIR quadrature moments failed: increase quadrature_high_order or inspect calibration.")
low=bivariate_price(indices,otm_sign,low_x,low_w,quadrature_order)
high=bivariate_price(indices,otm_sign,high_x,high_w,quadrature_high_order)
price_error_estimate=np.abs(high-low)
failed=(~np.isfinite(high)|~np.isfinite(low)|(high<0)|
        (price_error_estimate>quadrature_epsabs+quadrature_epsrel*np.abs(high)))
print(f"Options requiring quadrature refinement: {failed.sum():,}")
if failed.any():
    refined_order=2*quadrature_high_order
    ref_x,ref_w=outer_rule(refined_order)
    assert check_outer_rule(ref_x,ref_w)<1e-9
    ii=np.flatnonzero(failed)
    refined=bivariate_price(ii,otm_sign[ii],ref_x,ref_w,refined_order)
    price_error_estimate[ii]=np.abs(refined-high[ii])
    high[ii]=refined
    del ref_x,ref_w
    failed=(~np.isfinite(high)|~np.isfinite(price_error_estimate)|(high<0)|
            (price_error_estimate>quadrature_epsabs+quadrature_epsrel*np.abs(high)))
for i in np.flatnonzero(failed):
    try:
        v,err=adaptive_price(i,int(otm_sign[i]))
        if not np.isfinite(v) or v<0 or not np.isfinite(err) or err>quadrature_epsabs+quadrature_epsrel*abs(v):
            raise ArithmeticError("Adaptive integral failed tolerance check")
        high[i],price_error_estimate[i]=v,err
        failed[i]=False
    except (ArithmeticError,ValueError,IntegrationWarning) as exc:
        warnings.warn(f"Numerical integration failure at row {i}: {exc}")
valid_price=(~failed)&np.isfinite(high)&(high>=0)
model_prices=np.where(valid_price,intrinsic+high,np.nan)
valid_price &= np.isfinite(model_prices)&(model_prices>=intrinsic)
model_prices=np.where(valid_price,model_prices,np.nan)
if not valid_price.all():
    message=f"{(~valid_price).sum():,} prices failed numerical validation."
    if strict_pricing:
        raise ArithmeticError(message)
    warnings.warn(message+" Failed rows remain in the export as NaN.")
if not valid_price.any():
    raise ArithmeticError("No valid option prices.")

max_forward_error=0.
for start_i in range(0,len(K),quadrature_batch_size):
    ii=indices[start_i:start_i+quadrature_batch_size]
    x=high_x[group_idx[ii]]; w=high_w[group_idx[ii]]
    B,r=gap_coefficients(x)
    m=b+a1*x+a2*ou_mean[ii,None]; v=a2*a2*ou_var[ii,None]
    f=price_scale*(delta+gamma*r+B*m+gamma*(m**3+3*m*v))
    err=np.max(np.abs(np.sum(w*f,axis=1)-F_model[ii]))
    max_forward_error=max(max_forward_error,err)
print(f"Maximum integrated forward error: {max_forward_error:.3e} USD/bbl")
assert max_forward_error<1e-7

rng=np.random.default_rng(validation_seed)
valid_idx=np.flatnonzero(valid_price)
check_idx=rng.choice(valid_idx,min(validation_sample_size,len(valid_idx)),replace=False)
for arr in (tau_o,x_t[:,0],x_t[:,1],F_pricing,K):
    check_idx=np.append(check_idx,[valid_idx[np.argmin(arr[valid_idx])],valid_idx[np.argmax(arr[valid_idx])]])
check_idx=np.unique(check_idx)
call=bivariate_price(check_idx,np.ones(len(check_idx)),high_x,high_w,quadrature_high_order)
put=bivariate_price(check_idx,-np.ones(len(check_idx)),high_x,high_w,quadrature_high_order)
parity_error=np.full(len(K),np.nan)  # independently tested on sample ONLY
parity_error[check_idx]=np.abs(call-put-DF[check_idx]*(F_pricing[check_idx]-K[check_idx]))
validation_rows=[]
for j,i in enumerate(check_idx):
    ref_call,err_call=adaptive_price(i,1)
    ref_put,err_put=adaptive_price(i,-1)
    ref=ref_call if cp[i]==1 else ref_put
    validation_rows.append({"Trade Date":wti_options_cir_ou.iloc[i]["Trade Date"],
        "Futures Mname":wti_options_cir_ou.iloc[i]["Futures Mname"],
        "Delta Bucket":wti_options_cir_ou.iloc[i]["Delta Bucket"],
        "Production Price":model_prices[i],"Adaptive Price":ref,
        "Absolute Price Difference":abs(model_prices[i]-ref),
        "Independent Call Difference":abs(call[j]-ref_call),
        "Independent Put Difference":abs(put[j]-ref_put),
        "Put Call Parity Error":parity_error[i],
        "Adaptive Outer Error Estimate":max(err_call,err_put)})
quadrature_validation=pd.DataFrame(validation_rows)
max_validation_error=quadrature_validation["Absolute Price Difference"].max()
max_parity_error=np.nanmax(parity_error)
print(f"Nested adaptive validation ({len(check_idx)} observations): max price difference {max_validation_error:.3e}")
print(f"Maximum independent parity error (validation sample): {max_parity_error:.3e}")
assert max_validation_error<1e-7 and max_parity_error<1e-7
assert quadrature_validation[["Independent Call Difference","Independent Put Difference"]].to_numpy().max()<1e-7

wti_options_cir_ou["Model Option Price"]=model_prices
wti_options_cir_ou["Valid Option Price"]=valid_price
wti_options_cir_ou["Quadrature Error Estimate"]=price_error_estimate
wti_options_cir_ou["Put Call Parity Error"]=parity_error
print(f"Successfully priced options: {valid_price.sum():,} / {len(K):,}")
print(f"Pricing and validation time (seconds): {perf_counter()-start:.2f}")
print(f"Maximum quadrature order difference / fallback estimate: {np.nanmax(price_error_estimate):.3e}")


# ------------------------------------
# 9. Calculate pricing errors
# ------------------------------------

wti_options_cir_ou["Pricing Error"] = (
    wti_options_cir_ou["Model Option Price"]
    - wti_options_cir_ou["Settlement (Deam.)"]
)

wti_options_cir_ou["Squared Pricing Error"] = (
    wti_options_cir_ou["Pricing Error"]**2
)

wti_options_cir_ou["Moneyness Group"] = (
    wti_options_cir_ou["Delta Bucket"].map(moneyness_groups)
)



# ============================================================
# PART II: OPTION PRICE VALIDATION
# ============================================================

# ------------------------------------
# 10. RMSE by contract and delta bucket
# ------------------------------------

rmse_table = np.sqrt(
    pd.pivot_table(
        wti_options_cir_ou,
        values="Squared Pricing Error",
        index="Delta Bucket",
        columns="Futures Mname",
        aggfunc="mean",
        margins=True,
        margins_name="All"
    )
)

rmse_table = rmse_table.reindex(
    index=list(range(-4, 5)) + ["All"],
    columns=selected_contracts + ["All"]
)

print("\nCubic CIR–OU option pricing RMSE ($/bbl):")
print(rmse_table.round(3).to_string())
assert np.isclose(rmse_table.loc["All", "All"],
                  np.sqrt(wti_options_cir_ou["Squared Pricing Error"].mean()))


# ------------------------------------
# 11. Mean signed pricing errors
# ------------------------------------

price_bias_table = pd.pivot_table(
    wti_options_cir_ou,
    values="Pricing Error",
    index="Delta Bucket",
    columns="Futures Mname",
    aggfunc="mean",
    margins=True,
    margins_name="All"
)

price_bias_table = price_bias_table.reindex(
    index=list(range(-4, 5)) + ["All"],
    columns=selected_contracts + ["All"]
)

print("\nMean signed option pricing errors ($/bbl):")
print(price_bias_table.round(3).to_string())

print("\nMean observed option price:",
      wti_options_cir_ou.loc[valid_price, "Settlement (Deam.)"].mean())
print("Mean model option price:",
      wti_options_cir_ou["Model Option Price"].mean())
print("Mean signed pricing error:",
      wti_options_cir_ou["Pricing Error"].mean())



# ============================================================
# PART III: IMPLIED BACHELIER VOLATILITY
# ============================================================

# ------------------------------------
# 12. Bachelier implied volatility
# ------------------------------------

def implied_bachelier_vol(F, K, tau, price, DF, cp):

    F, K, tau, price, DF, cp = np.broadcast_arrays(
        F, K, tau, price, DF, cp
    )

    # Discounted intrinsic value
    intrinsic = DF * np.maximum(cp * (F - K), 0)

    # Undiscounted time value
    time_value = (price - intrinsic) / DF

    implied_vol = np.full(F.shape, np.nan)

    tol = 1e-10

    valid = (
        np.isfinite(F)
        & np.isfinite(K)
        & np.isfinite(tau)
        & np.isfinite(price)
        & np.isfinite(DF)
        & np.isin(cp, [-1, 1])
        & (tau > 0)
        & (DF > 0)
        & (price >= -tol)
        & (time_value >= -tol)
    )

    zero = valid & (time_value <= 0)

    implied_vol[zero] = 0.0

    mask = valid & (time_value > 0)

    a = np.abs(F[mask] - K[mask])
    target = time_value[mask]

    lower = np.zeros_like(target)

    upper = np.sqrt(2 * np.pi) * (target + a) + 1.0

    for _ in range(60):

        mid = (lower + upper) / 2

        d = a / mid

        value = (
            mid * np.exp(-0.5 * d**2) / np.sqrt(2 * np.pi)
            - a * ndtr(-d)
        )

        lower = np.where(value < target, mid, lower)
        upper = np.where(value >= target, mid, upper)

    implied_vol[mask] = (
        (lower + upper) / 2 / np.sqrt(tau[mask])
    )

    return implied_vol


# ------------------------------------
# 13. Calculate model implied volatility
# ------------------------------------

if not use_observed_futures:
    warnings.warn(
        "Model-futures pricing selected: implied volatilities are still "
        "computed at the observed futures price; below-intrinsic prices "
        "may have undefined implied volatilities."
    )

wti_options_cir_ou["Model Bachelier Volatility"] = implied_bachelier_vol(
    F=F_market,
    K=K,
    tau=tau_o,
    price=wti_options_cir_ou["Model Option Price"].to_numpy(),
    DF=DF,
    cp=cp
)

valid_vol = (
    np.isfinite(wti_options_cir_ou["Model Bachelier Volatility"])
    & np.isfinite(wti_options_cir_ou["Implied Bachelier Volatility"])
    & wti_options_cir_ou["Model Bachelier Volatility"].ge(0)
)

print(f"\nTotal options: {len(wti_options_cir_ou):,}")
print(f"Valid implied volatilities: {valid_vol.sum():,}")
print(f"Invalid implied volatilities: {(~valid_vol).sum():,}")

print(
    "Zero model implied volatilities:",
    wti_options_cir_ou["Model Bachelier Volatility"].eq(0).sum()
)

def bachelier_price(F, K, tau, vol, DF, cp):
    F, K, tau, vol, DF, cp = np.broadcast_arrays(F, K, tau, vol, DF, cp)
    intrinsic = DF * np.maximum(cp*(F-K), 0.)
    total_std = vol*np.sqrt(tau)
    time_value = np.zeros_like(total_std, dtype=float)
    positive = total_std > 0
    a = np.abs(F[positive]-K[positive])
    d = a / total_std[positive]
    time_value[positive] = (
        total_std[positive]*np.exp(-0.5*d*d)*INV_SQRT_2PI - a*ndtr(-d)
    )
    return intrinsic + DF*time_value

market_repriced = bachelier_price(
    F_market, K, tau_o,
    wti_options_cir_ou["Implied Bachelier Volatility"].to_numpy(), DF, cp
)
market_repricing_error = np.max(np.abs(
    market_repriced - wti_options_cir_ou["Settlement (Deam.)"].to_numpy()
))
print(f"Maximum market Bachelier repricing error: {market_repricing_error:.3e} USD/bbl")
assert market_repricing_error < 1e-7, "Market IVs and pricing inputs are inconsistent."
if valid_vol.any():
    idx = valid_vol.to_numpy()
    repriced = bachelier_price(
        F_market[idx], K[idx], tau_o[idx],
        wti_options_cir_ou["Model Bachelier Volatility"].to_numpy()[idx],
        DF[idx], cp[idx]
    )
    model_repricing_error = np.max(np.abs(repriced-model_prices[idx]))
    print(f"Maximum model Bachelier repricing error: {model_repricing_error:.3e} USD/bbl")
    assert model_repricing_error < 1e-7, "Model IV inversion failed repricing check."

wti_options_cir_ou["Valid Implied Volatility"] = valid_vol

if not valid_vol.all():
    warnings.warn(
        f"{(~valid_vol).sum():,} options have undefined implied volatility. "
        "Finite prices remain in price RMSE; undefined IVs are excluded from IV statistics. "
        "Use the same valid option observations when comparing models."
    )

vol_data = wti_options_cir_ou.loc[valid_vol].copy()
if vol_data.empty:
    raise ValueError("No valid implied volatilities for the empirical analysis.")


# ------------------------------------
# 14. Calculate volatility errors
# ------------------------------------

vol_data["Volatility Error"] = (
    vol_data["Model Bachelier Volatility"]
    - vol_data["Implied Bachelier Volatility"]
)

vol_data["Squared Volatility Error"] = (
    vol_data["Volatility Error"]**2
)
wti_options_cir_ou["Volatility Error"] = (
    wti_options_cir_ou["Model Bachelier Volatility"]
    - wti_options_cir_ou["Implied Bachelier Volatility"]
)
wti_options_cir_ou["Squared Volatility Error"] = wti_options_cir_ou["Volatility Error"]**2


# ============================================================
# PART IV: IMPLIED VOLATILITY VALIDATION
# ============================================================

# ------------------------------------
# 15. Detailed volatility RMSE table
# ------------------------------------

vol_rmse_table = np.sqrt(
    pd.pivot_table(
        vol_data,
        values="Squared Volatility Error",
        index="Delta Bucket",
        columns="Futures Mname",
        aggfunc="mean",
        margins=True,
        margins_name="All"
    )
)

vol_rmse_table = vol_rmse_table.reindex(
    index=list(range(-4, 5)) + ["All"],
    columns=selected_contracts + ["All"]
)

print("\nCubic CIR–OU Bachelier volatility RMSE:")
print(vol_rmse_table.round(3).to_string())
assert np.isclose(vol_rmse_table.loc["All", "All"],
                  np.sqrt(vol_data["Squared Volatility Error"].mean()))


# ------------------------------------
# 16. Mean signed volatility errors
# ------------------------------------

vol_bias_table = pd.pivot_table(
    vol_data,
    values="Volatility Error",
    index="Delta Bucket",
    columns="Futures Mname",
    aggfunc="mean",
    margins=True,
    margins_name="All"
)

vol_bias_table = vol_bias_table.reindex(
    index=list(range(-4, 5)) + ["All"],
    columns=selected_contracts + ["All"]
)

print("\nMean signed Bachelier volatility errors:")
print(vol_bias_table.round(3).to_string())

print("\nMean observed Bachelier volatility:",
      vol_data["Implied Bachelier Volatility"].mean())
print("Mean model Bachelier volatility:",
      vol_data["Model Bachelier Volatility"].mean())
print("Mean volatility error:",
      vol_data["Volatility Error"].mean())



# ============================================================
# PART V: ATM VOLATILITY TERM STRUCTURE
# ============================================================

# ------------------------------------
# 17. Average ATM implied volatility
# ------------------------------------

atm_data = vol_data.loc[
    vol_data["Delta Bucket"] == 0
].copy()

atm_term_structure = (
    atm_data
    .groupby("Futures Mname")[
        [
            "Implied Bachelier Volatility",
            "Model Bachelier Volatility"
        ]
    ]
    .mean()
    .reindex(selected_contracts)
)

print("\nAverage ATM Bachelier volatility:")
print(atm_term_structure.round(3).to_string())


# ------------------------------------
# 18. Plot ATM volatility term structure
# ------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    selected_contracts,
    atm_term_structure["Implied Bachelier Volatility"],
    marker="o",
    color="black",
    label="Market"
)

ax.plot(
    selected_contracts,
    atm_term_structure["Model Bachelier Volatility"],
    marker="s",
    linestyle="--",
    label="Cubic CIR–OU"
)

ax.set_xlabel("Futures contract")

ax.set_ylabel(
    r"Bachelier volatility (USD/bbl/$\sqrt{\mathrm{year}}$)"
)

ax.set_title(
    "Average ATM Bachelier volatility term structure\n"
    + pricing_method
)

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
if save_outputs:
    fig.savefig(output_dir / "average_atm_term_structure.pdf", bbox_inches="tight")
if show_plots:
    plt.show()
else:
    plt.close(fig)



# ============================================================
# PART VI: VOLATILITY SMILES
# ============================================================

# ------------------------------------
# 19. Extract daily ATM volatilities
# ------------------------------------

atm_vol = vol_data.loc[
    vol_data["Delta Bucket"] == 0,
    [
        "Trade Date",
        "Futures Mname",
        "Implied Bachelier Volatility",
        "Model Bachelier Volatility"
    ]
].rename(
    columns={
        "Implied Bachelier Volatility": "Market ATM Volatility",
        "Model Bachelier Volatility": "Model ATM Volatility"
    }
)


# ------------------------------------
# 20. Calculate ATM-adjusted volatilities
# ------------------------------------

smile_data = vol_data.merge(
    atm_vol,
    on=["Trade Date", "Futures Mname"],
    how="inner",
    validate="many_to_one"
)

smile_data["Market Smile"] = (
    smile_data["Implied Bachelier Volatility"]
    - smile_data["Market ATM Volatility"]
)

smile_data["Model Smile"] = (
    smile_data["Model Bachelier Volatility"]
    - smile_data["Model ATM Volatility"]
)

print(f"\nObservations used for smiles: {len(smile_data):,}")
print(f"Valid IV observations excluded from smiles (no valid matching ATM): "
      f"{len(vol_data) - len(smile_data):,}")


# ------------------------------------
# 21. Average smiles across trading dates
# ------------------------------------

average_smile = (
    smile_data
    .groupby(["Futures Mname", "Delta Bucket"])[
        ["Market Smile", "Model Smile"]
    ]
    .mean()
)


# ------------------------------------
# 22. Average ATM-adjusted smiles by subperiod
# ------------------------------------

smile_data["Period"] = pd.Series(pd.NA, index=smile_data.index, dtype="string")
for period, start_date, end_date in smile_periods:
    in_period = (
        (smile_data["Trade Date"] >= pd.Timestamp(start_date))
        & (smile_data["Trade Date"] <= pd.Timestamp(end_date))
    )
    smile_data.loc[in_period, "Period"] = period

assert smile_data["Period"].notna().all(), "Smile observations outside defined subperiods."

period_labels = [period for period, _, _ in smile_periods]

smile_index = pd.MultiIndex.from_product(
    [period_labels, selected_contracts, range(-4, 5)],
    names=["Period", "Futures Mname", "Delta Bucket"]
)

average_smile_by_period = (
    smile_data.groupby(["Period", "Futures Mname", "Delta Bucket"])
    .agg(
        **{
            "Market Smile": ("Market Smile", "mean"),
            "Model Smile": ("Model Smile", "mean"),
            "N": ("Market Smile", "size")
        }
    )
    .reindex(smile_index)
)
average_smile_by_period["N"] = (
    average_smile_by_period["N"].fillna(0).astype(int)
)


atm_check = average_smile_by_period.xs(0, level="Delta Bucket")
assert np.allclose(
    atm_check.loc[atm_check["N"] > 0, ["Market Smile", "Model Smile"]], 0
), "ATM-centered smile is not zero at delta bucket 0."

smile_plot_data = average_smile_by_period.reindex(
    pd.MultiIndex.from_product(
        [period_labels, smile_contracts, range(-4, 5)],
        names=smile_index.names
    )
)

print("\nAverage ATM-adjusted Bachelier volatility smiles by subperiod:")
for period in period_labels:
    print(f"\n{period}:")
    print(smile_plot_data.loc[period].round(3).to_string())


# ------------------------------------
# 23. Plot average volatility smiles by subperiod
# ------------------------------------

fig, axes = plt.subplots(
    len(period_labels), len(smile_contracts),
    figsize=(13, 9),
    sharex=True, sharey=True,
    squeeze=False
)

for i, period in enumerate(period_labels):
    for j, contract in enumerate(smile_contracts):
        ax = axes[i, j]
        smile = smile_plot_data.loc[(period, contract)]

        ax.plot(
            smile.index, smile["Market Smile"],
            color="black", marker="o", label="Market"
        )
        ax.plot(
            smile.index, smile["Model Smile"],
            marker="s", linestyle="--", label="Cubic CIR–OU"
        )
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_title(f"{contract} | {period}")
        ax.set_xticks(range(-4, 5))
        ax.grid(alpha=0.25)
        if i == len(period_labels) - 1:
            ax.set_xlabel("Delta bucket")
        if j == 0:
            ax.set_ylabel(
                r"Volatility less ATM (USD/bbl/$\sqrt{\mathrm{year}}$)"
            )

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
fig.suptitle("Average Bachelier volatility smiles by subperiod\n" + pricing_method)
fig.tight_layout(rect=(0, 0.05, 1, 0.93))
if save_outputs:
    fig.savefig(output_dir / "average_smiles_by_period.pdf", bbox_inches="tight")
if show_plots:
    plt.show()
else:
    plt.close(fig)



# ============================================================
# PART VII: EXPORT TABLES FOR THE CROSS-MODEL COMPARISON
# ============================================================

def count_table(data, value_column):
    return pd.pivot_table(
        data, values=value_column, index="Delta Bucket",
        columns="Futures Mname", aggfunc="count", margins=True,
        margins_name="All"
    ).reindex(
        index=list(range(-4, 5)) + ["All"],
        columns=selected_contracts + ["All"]
    ).fillna(0).astype(int)

price_counts = count_table(wti_options_cir_ou, "Squared Pricing Error")
vol_counts = count_table(vol_data, "Squared Volatility Error")

if save_outputs:
    tables = {
        "option_price_rmse_detailed.csv": rmse_table,
        "option_price_rmse_counts.csv": price_counts,
        "option_price_bias.csv": price_bias_table,
        "implied_volatility_rmse_detailed.csv": vol_rmse_table,
        "implied_volatility_rmse_counts.csv": vol_counts,
        "implied_volatility_bias.csv": vol_bias_table,
        "average_atm_term_structure.csv": atm_term_structure,
        "average_smile_full_sample.csv": average_smile,
        "average_smiles_by_period.csv": average_smile_by_period,
        "smile_plot_data.csv": smile_plot_data,
        "quadrature_validation.csv": quadrature_validation,
    }
    for filename, table in tables.items():
        table.to_csv(output_dir / filename)

    option_columns = [
        "Trade Date", "Futures Mname", "Delta Bucket", "Expiry Date",
        "Last Trade Date", "Put/Call", "Strike Price", "Time to maturity",
        "Discount Factor", "Futures Price", "Pricing Futures Price",
        "Model Futures Price", "Settlement (Deam.)", "Model Option Price",
        "Pricing Error", "Implied Bachelier Volatility",
        "Model Bachelier Volatility", "Valid Implied Volatility",
        "Futures Time to maturity", "Futures Price Adjustment",
        "Valid Option Price", "Quadrature Error Estimate", "Put Call Parity Error",
        "CIR Transition Scale", "CIR Noncentrality", "OU Conditional Mean",
        "OU Conditional Variance",
        "Volatility Error", "Squared Volatility Error"
    ]
    wti_options_cir_ou[option_columns].to_csv(
        output_dir / "option_level_results.csv", index=False
    )

    print(f"\nTables, figures and option-level results saved to: {output_dir}")
