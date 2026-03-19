import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression

# --- Drawdown (giữ nguyên, thêm ensure float index)
def compute_drawdown(nav_series: pd.Series) -> pd.DataFrame:
    nav = nav_series.dropna().astype(float)
    cum_max = nav.cummax()
    dd = nav / cum_max - 1.0
    return pd.DataFrame({
        "NAV": nav,
        "CumMax": cum_max,
        "Drawdown": dd
    })

# --- Monthly returns from daily (handle business days & missing)
def monthly_returns_from_daily(nav_series: pd.Series) -> pd.Series:
    nav = nav_series.sort_index().dropna().astype(float)
    if nav.empty:
        return pd.Series(dtype=float)
    daily_ret = nav.pct_change().dropna()
    # geometric compounding per calendar month
    mret = (1 + daily_ret).groupby(pd.Grouper(freq="M")).prod() - 1
    return mret

# --- helper: annualize returns properly (geometric)
def annualized_return_from_periodic(returns: pd.Series, periods_per_year: int) -> float:
    r = returns.dropna()
    if r.empty:
        return np.nan
    # geometric annualized return
    n = len(r)
    total = (1 + r).prod()
    return total ** (periods_per_year / n) - 1

# --- Sortino denominator: downside deviation (target = rf_per_period)
def downside_deviation(returns: pd.Series, target: float = 0.0) -> float:
    r = returns.dropna() - target
    downside = r[r < 0]
    if downside.empty:
        return 0.0
    return np.sqrt(np.mean(downside**2))

# --- Performance summary (fixed annualization, IR, Sortino, alpha)
def performance_summary(returns: pd.Series,
                        benchmark_returns: pd.Series | None = None,
                        rf_rate_annual: float = 0.0,
                        freq: int = 252) -> pd.Series:
    r = returns.dropna().astype(float)
    if r.empty:
        raise ValueError("Return series is empty after dropping NaNs.")

    # per-period risk-free
    rf_per_period = (1 + rf_rate_annual)**(1/freq) - 1

    # annualized return (geometric) and volatility
    ann_ret = annualized_return_from_periodic(r, freq)
    ann_vol = r.std() * np.sqrt(freq)

    # Sharpe (using excess returns)
    excess = r - rf_per_period
    sharpe = np.nan
    if excess.std(ddof=0) > 0:
        sharpe = excess.mean() / excess.std(ddof=0) * np.sqrt(freq)

    # Sortino: use downside deviation
    dd_dev = downside_deviation(r, target=rf_per_period)
    sortino = np.nan
    if dd_dev > 0:
        sortino = (excess.mean() * np.sqrt(freq)) / dd_dev

    # Max drawdown from NAV starting at 1
    nav = (1 + r).cumprod()
    dd_df = compute_drawdown(nav)
    max_dd = dd_df["Drawdown"].min()

    result = {
        "Ann. Return": ann_ret,
        "Ann. Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_dd,
    }

    if benchmark_returns is not None:
        data = pd.concat([r, benchmark_returns], axis=1).dropna()
        data.columns = ["Pf", "Bm"]
        if data.empty:
            raise ValueError("No overlapping observations between portfolio and benchmark.")

        active = data["Pf"] - data["Bm"]
        te = active.std(ddof=0) * np.sqrt(freq)
        ir = np.nan
        if active.std(ddof=0) > 0:
            ir = active.mean() / active.std(ddof=0) * np.sqrt(freq)

        # CAPM regression: reg Pf on Bm (both per-period returns)
        X = sm.add_constant(data["Bm"])
        model = sm.OLS(data["Pf"], X).fit()
        alpha_per_period = model.params["const"]
        beta = model.params.get("Bm", np.nan)
        # annualize alpha linearly (common practice)
        alpha_annual = alpha_per_period * freq

        result.update({
            "Tracking Error": te,
            "Information Ratio": ir,
            "Beta": beta,
            "Alpha (annual)": alpha_annual,
            "R2": model.rsquared
        })

    return pd.Series(result)


def capture_ratios(portfolio_ret: pd.Series,
                   benchmark_ret: pd.Series) -> pd.Series:
    data = pd.concat([portfolio_ret, benchmark_ret], axis=1).dropna()
    data.columns = ["Pf", "Bm"]

    up = data[data["Bm"] > 0]
    down = data[data["Bm"] < 0]

    up_capture = np.nan
    down_capture = np.nan

    if not up.empty and up["Bm"].mean() != 0:
        up_capture = up["Pf"].mean() / up["Bm"].mean()
    if not down.empty and down["Bm"].mean() != 0:
        down_capture = down["Pf"].mean() / down["Bm"].mean()

    return pd.Series({
        "Up Capture": up_capture,
        "Down Capture": down_capture
    })


def compute_stock_level_returns(price_df: pd.DataFrame,
                                start_date,
                                end_date) -> pd.Series:
    '''Holding-period return per stock between start_date and end_date.'''
    px = price_df.loc[start_date:end_date]
    start = px.iloc[0]
    end = px.iloc[-1]
    return end / start - 1.0


def brinson_fachler_attribution(price_df: pd.DataFrame,
                                port_weights: pd.Series,
                                bench_weights: pd.Series,
                                group_map: dict,
                                start_date,
                                end_date) -> pd.DataFrame:
    """
    Generic Brinson-Fachler attribution by group (sector, asset class,...)
    """
    # chuẩn hoá universe
    tickers = sorted(set(price_df.columns) &
                     set(port_weights.index) &
                     set(bench_weights.index))

    price_df = price_df[tickers]
    port_w = port_weights.reindex(tickers).fillna(0.0)
    bench_w = bench_weights.reindex(tickers).fillna(0.0)

    # stock returns
    r = compute_stock_level_returns(price_df, start_date, end_date)
    r = r.reindex(tickers)

    # group labels
    group = pd.Series({t: group_map.get(t, "Unknown") for t in tickers})

    df = pd.DataFrame({
        "Group": group,
        "W_p": port_w,
        "W_b": bench_w,
        "R": r
    }).dropna(subset=["Group"])

    # total returns
    R_b_total = (df["W_b"] * df["R"]).sum()
    R_p_total = (df["W_p"] * df["R"]).sum()

    g = df.groupby("Group")
    W_b_g = g["W_b"].sum()
    W_p_g = g["W_p"].sum()

    # benchmark return per group
    Rb_num = g.apply(lambda x: (x["W_b"] * x["R"]).sum())
    Rb_den = W_b_g.replace(0, np.nan)
    R_b_g = (Rb_num / Rb_den).fillna(0.0)

    # portfolio return per group
    Rp_num = g.apply(lambda x: (x["W_p"] * x["R"]).sum())
    Rp_den = W_p_g.replace(0, np.nan)
    R_p_g = (Rp_num / Rp_den).fillna(0.0)

    # Brinson-Fachler effects
    allocation  = (W_p_g - W_b_g) * (R_b_g - R_b_total)
    selection   =  W_b_g          * (R_p_g - R_b_g)
    interaction = (W_p_g - W_b_g) * (R_p_g - R_b_g)

    attribution = pd.DataFrame({
        "W_b": W_b_g,
        "W_p": W_p_g,
        "R_b": R_b_g,
        "R_p": R_p_g,
        "Allocation": allocation,
        "Selection": selection,
        "Interaction": interaction
    })
    attribution["Total"] = attribution["Allocation"] + attribution["Selection"] + attribution["Interaction"]

    total_excess = R_p_total - R_b_total
    print(f"Portfolio return: {R_p_total:.4f}")
    print(f"Benchmark return: {R_b_total:.4f}")
    print(f"Excess return   : {total_excess:.4f}")
    print(f"Sum group Total : {attribution['Total'].sum():.4f}")

    return attribution

def sharpe_style_analysis(portfolio_ret: pd.Series,
                          style_returns: pd.DataFrame) -> pd.Series:
    """
    Sharpe (1992) style analsis:
    tìm weights >=0, sum = 1 trên các style ETFs sao cho replicate portfolio return tốt nhất.
    """
    data = pd.concat([portfolio_ret, style_returns], axis=1).dropna()
    y = data.iloc[:, 0].values
    X = data.iloc[:, 1:].values
    n_styles = X.shape[1]

    def objective(w):
        y_hat = X @ w
        return np.sum((y - y_hat)**2)

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = [(0.0, 1.0)] * n_styles
    w0 = np.ones(n_styles) / n_styles

    res = minimize(objective, w0, bounds=bounds, constraints=cons)
    if not res.success:
        print("Optimization failed:", res.message)

    w_opt = res.x
    return pd.Series(w_opt, index=style_returns.columns, name="Style Weights")


def factor_regression(portfolio_ret: pd.Series,
                      factor_df: pd.DataFrame,
                      rf_series: pd.Series | None = None):
    """
    Run linear regression of portfolio excess returns on factor returns.
    factor_df: columns = factors (e.g. MKT_RF, SMB, HML, MOM, ... )
    rf_series: risk-free per period (cùng freq & index với factor_df)
    """
    data = pd.concat([portfolio_ret, factor_df], axis=1).dropna()
    y = data.iloc[:, 0]
    X = data.iloc[:, 1:]

    if rf_series is not None:
        rf = rf_series.reindex(data.index).fillna(0.0)
        y = y - rf

    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()
    print(model.summary())
    return model

def performance_table(pf_ret, bm_ret, rf_annual=0.0471, freq=252):
 
    df = pd.concat(
        [pf_ret.rename("Portfolio"), bm_ret.rename("Benchmark")],
        axis=1
    ).dropna()

    r_pf = df["Portfolio"]
    r_bm = df["Benchmark"]

    n = len(df)
    rf_periodic = (1 + rf_annual)**(1/freq) - 1

    def ann_return(r):
        # geometric mean annualized
        return (1 + r).prod()**(freq / n) - 1

    def ann_vol(r):
        return r.std(ddof=1) * np.sqrt(freq)

    def max_drawdown(r):
        cum = (1 + r).cumprod()
        peak = cum.cummax()
        dd = cum / peak - 1
        return dd.min()

    def ann_downside_vol(r):
        # downside relative to risk-free
        downside = np.minimum(r - rf_periodic, 0)
        return downside.std(ddof=1) * np.sqrt(freq)

    # Portfolio & Benchmark basic stats 
    ann_pf = ann_return(r_pf)
    ann_bm = ann_return(r_bm)

    vol_pf = ann_vol(r_pf)
    vol_bm = ann_vol(r_bm)

    sharpe_pf = (ann_pf - rf_annual) / vol_pf
    sharpe_bm = (ann_bm - rf_annual) / vol_bm

    dd_pf = max_drawdown(r_pf)
    dd_bm = max_drawdown(r_bm)

    sortino_pf = (ann_pf - rf_annual) / ann_downside_vol(r_pf)
    sortino_bm = (ann_bm - rf_annual) / ann_downside_vol(r_bm)

    # Tracking Error
    active_ret = r_pf - r_bm
    tracking_error = active_ret.std(ddof=1) * np.sqrt(freq)

    if tracking_error > 0:
        info_ratio = (ann_pf - ann_bm) / tracking_error
    else:
        info_ratio = np.nan

    #Beta, Alpha, R^2, Treynor
    ex_pf = r_pf - rf_periodic
    ex_bm = r_bm - rf_periodic

    var_b = np.var(ex_bm, ddof=1)
    cov_pb = np.cov(ex_bm, ex_pf, ddof=1)[0, 1]

    beta_pf = cov_pb / var_b
    alpha_pf_periodic = ex_pf.mean() - beta_pf * ex_bm.mean()
    alpha_pf_annual = alpha_pf_periodic * freq  # xấp xỉ

    corr = np.corrcoef(ex_bm, ex_pf)[0, 1]
    r2_pf = corr**2

    treynor_pf = (ann_pf - rf_annual) / beta_pf

    # Benchmark
    beta_bm = 1.0
    alpha_bm_annual = 0.0
    r2_bm = 1.0
    treynor_bm = (ann_bm - rf_annual) / beta_bm
    te_bm = 0.0
    ir_bm = np.nan

    data = {
        "Annualized Return": [ann_pf, ann_bm],
        "Annualized Volatility": [vol_pf, vol_bm],
        "Sharpe Ratio": [sharpe_pf, sharpe_bm],
        "Max Drawdown": [dd_pf, dd_bm],
        "Sortino Ratio": [sortino_pf, sortino_bm],
        "Tracking Error": [tracking_error, te_bm],
        "Information Ratio": [info_ratio, ir_bm],
        "Beta": [beta_pf, beta_bm],
        "Alpha (annual)": [alpha_pf_annual, alpha_bm_annual],
        "R-squared": [r2_pf, r2_bm],
        "Treynor Ratio": [treynor_pf, treynor_bm],
    }

    result = pd.DataFrame(
        data,
        index=["Portfolio", "Benchmark"]
    )

    return result


def single_performance(port_ret, bm_ret, rf_annual=0.0471, freq=252):
    rf = rf_annual / freq

    ann_p = (1 + port_ret).prod() ** (freq/len(port_ret)) - 1
    vol_p = port_ret.std() * np.sqrt(freq)

    # Sharpe / Sortino
    sharpe = (ann_p - rf_annual) / vol_p
    sortino = (ann_p - rf_annual) / (port_ret[port_ret < 0].std() * np.sqrt(freq))

    # Regression
    # CAPM Regression
    X = (bm_ret - rf).values.reshape(-1, 1)
    y = (port_ret - rf).values
    reg = LinearRegression().fit(X, y)

    beta = reg.coef_[0]
    daily_alpha = reg.intercept_

# 1) Simple annualized intercept (linear scaling)
    intercept = daily_alpha * freq

# 2) Jensen's alpha (compounded annual)
    alpha_jensen = (1 + daily_alpha) ** freq - 1

    # M2 / T2
    vol_b = bm_ret.std() * np.sqrt(freq)
    M2 = rf_annual + sharpe * vol_b
    T2 = rf_annual + (ann_p - rf_annual) / beta

    # Tracking Error / IR
    te = (port_ret - bm_ret).std() * np.sqrt(freq)
    ir = (ann_p - bm_ret.mean()*freq) / te

    # Max drawdown
    cum = (1 + port_ret).cumprod()
    mdd = cum.div(cum.cummax()).min() - 1

    return [
        ann_p, vol_p, sharpe, sortino, mdd,
        te, ir, beta, intercept, alpha_jensen, M2, T2
    ]