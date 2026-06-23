
TEAL    = "#009975"   # Debiased
MAGENTA = "#BB0044"   # Not debiased


import numpy as np
import matplotlib.pyplot as plt
from numpy.random import default_rng
from scipy.optimize import minimize_scalar
from scipy.stats import norm

def _clean_vec(x):
    """Return a finite float array, removing NaN and infinite values."""

    x = np.asarray(x, float)
    return x[np.isfinite(x)]

def _ecdf_vec(x):
    """Return x and y values for the empirical cumulative distribution function."""

    xs = np.sort(np.asarray(x, float))
    if xs.size == 0:
        return xs, xs
    ys = np.arange(1, xs.size + 1) / xs.size
    return xs, ys

#SIMULATOR
def gen_AR1(timestamps, tau, seed=None, rng=None):
    """
    Generate an AR(1)-like time series sampled at the given timestamps.

    Parameters
    ----------
    timestamps : array-like
        Times where the AR(1) series is evaluated.
    tau : float
        Persistence time. Must have the same units as timestamps.
    seed : int, optional
        Seed for reproducibility.
    rng : numpy.random.Generator, optional
        Random number generator, useful when this function is called many times.

    Returns
    -------
    AR1 : ndarray
        Simulated AR(1) time series.
    """

    if tau <= 0:
        raise ValueError("tau must be positive.")

    if seed is not None and rng is not None:
        raise ValueError("Use either seed or rng, not both.")

    if rng is None:
        rng = default_rng(seed)

    t = np.asarray(timestamps, float)
    N = len(t)

    if N == 0:
        return np.array([])

    AR1 = np.zeros(N)

    # This replaces randn(N)
    rands = rng.standard_normal(N)

    AR1[0] = rands[0]

    dt = np.diff(t)

    for n in range(1, N):
        AR1[n] = AR1[n-1] * np.exp(-dt[n-1] / tau) + rands[n]
  
    phi = np.exp(-1.0 / tau)
    # print('Theoretical variance (dt=1):', 1/(1-phi**2))
    # print('Actual variance:', np.var(AR1))
    return AR1

def plot_timeseries_scatter(
    times,
    y,
    yerr=None,
    title=None,
    xlabel="Time",
    ylabel="Value",
    s=6,
    alpha=0.8,
    capsize=2,
    show=True
):
    """
    Plot a generic time series as a scatter plot.

    This can be used for simulated AR(1) data or real observables such as
    RV, FWHM, BIS, flux, or activity indicators.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    
    if yerr is None:
        ax.scatter(times, y, s=s, alpha=alpha)
    else:
        ax.errorbar(
            times,
            y,
            yerr=yerr,
            fmt="o",
            markersize=s,
            alpha=alpha,
            capsize=capsize,
            linestyle="none",
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title is not None:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax

def plot_dt_histogram(times):
    dt1 = np.diff(np.sort(np.asarray(times, float)))
    plt.figure(figsize=(7, 4))
    plt.hist(np.log10(dt1), rwidth=0.9, color="mediumseagreen")
    plt.xlabel("log time interval (days)")
    plt.ylabel("Number of timesteps")
    plt.grid(color="0.85")
    plt.tight_layout()
    plt.show()

#Persistence time 
def a_metric(a, dt, obs, N):
    """ Objective function minimized to estimate the AR(1) memory parameter.

    The model assumes:
        x_n ≈ x_{n-1} * a**dt

    where a = exp(-1/tau). Smaller values of this metric indicate
    a better AR(1) fit to the observed time series.
    """
    return np.sum((obs[1:N] - obs[0:N-1] * a**dt)**2)

def persistence_time(t, obs, objective_plot=True, lag_plot=True, quiet=False):
    """
    Estimate the persistence time of a time series using an AR(1)-like model.

    Parameters
    ----------
    t : array-like
        Observation times. The units of the returned tau match the units of t.
    obs : array-like
        Observed values, such as RV, FWHM, flux, or simulated AR(1) data.
    objective_plot : bool, default=True
        If True, plot the objective function as a function of the AR(1)
        memory parameter a.
    lag_plot : bool, default=True
        If True, show lag-1 plots for the scaled data and residuals.
    quiet : bool, default=False
        If False, print the initial and debiased tau estimates.

    Returns
    -------
    tau_deb : float
        Debiased persistence-time estimate.
    tau_init : float
        Initial persistence-time estimate before debiasing.
    """
    sort_t = np.argsort(t)
    t = np.asarray(t, float)[sort_t]
    t = t - t[0]
    obs = np.asarray(obs, float)[sort_t]
    obs_scaled = (obs - np.mean(obs)) / np.std(obs)

    dt = np.diff(t)
    N  = len(t)

    res = minimize_scalar(
        a_metric, args=(dt, obs_scaled, N),
        method="bounded", bounds=(1.0e-8, 0.9999),
        options={"xatol": 1e-9}
    )

    if objective_plot:
        Nx = 301
        objective_a = np.ones(Nx) - np.logspace(-3., 0., num=Nx, endpoint=False)
        objective_y = [a_metric(a, dt, obs_scaled, N) for a in objective_a]
        plt.figure(figsize=(8, 5))
        plt.semilogy(objective_a, objective_y, color="mediumblue", lw=2)
        plt.xlabel(r"$a = \exp(-1/\tau)$")
        plt.ylabel("Objective function")
        plt.grid(color="0.85"); plt.tight_layout(); plt.show()

    tau_init = -1.0 / np.log(res.x)
    if not quiet:
        print("Initial τ:", f"{tau_init:.4g}", " (a =", f"{res.x:.6f}", ")")

    if tau_init <= 0:
        raise ValueError("Best-fit τ is non-positive. AR(1) may not be appropriate.")

    dtave   = np.median(dt)
    rho_est = res.x**dtave
    rhocorr = rho_est + (1 + 3 * rho_est) / (N - 1)
    if rhocorr >= 1:
        if not quiet: print("Warning: rho > 1 after correction; turning correction off.")
        rhocorr = rho_est
    tau_deb = -dtave / np.log(rhocorr)

    if not quiet:
        print("Debiased τ:", f"{tau_deb:.4g}")

    if lag_plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5))
        alf = 0.35 + 0.65 * np.exp(-N / 2000)
        resids = obs_scaled[1:N] - obs_scaled[0:N-1] * np.exp(-dt / tau_deb)
        ax1.scatter(obs_scaled[1:N], obs_scaled[0:N-1], color=TEAL, s=4, alpha=alf)
        ax2.scatter(resids[1:N-1],   resids[0:N-2],   color=TEAL, s=4, alpha=alf)
        ax1.set_ylabel(r"$x_{(n-1)}$"); ax1.set_xlabel(r"$x_n$")
        ax1.set_title("Lag-1: scaled data"); ax1.grid(color="0.85")
        ax2.set_ylabel(r"$r_{(n-1)}$"); ax2.set_xlabel(r"$r_n$")
        ax2.set_title("Lag-1: residuals"); ax2.grid(color="0.85")
        plt.tight_layout(); plt.show()

    return tau_deb, tau_init

#Experiment
def run_simulation_and_estimation(times, tau, n_reps=1, seed=None,
                                  plot_series=True, objective_plot=True, lag_plot=True, quiet=False):
    """
    Simulate AR(1) time series with known tau values and estimate their
    persistence times.

    This function is useful for testing whether the estimator can recover
    known input tau values under a given sampling pattern.

    Parameters
    ----------
    times : array-like
        Time sampling used for the simulations.
    tau : float or array-like
        Input persistence time or list of persistence times to simulate.
    n_reps : int, default=1
        Number of simulated realizations per tau value.
    seed : int, optional
        Seed for reproducible simulations.
    plot_series : bool, default=True
        If True, plot the simulated time series for the single-simulation case.
    objective_plot : bool, default=True
        If True, plot the objective function in the single-simulation case.
    lag_plot : bool, default=True
        If True, plot lag-1 diagnostics in the single-simulation case.
    quiet : bool, default=False
        If False, print tau estimates in the single-simulation case.

    Returns
    -------
    dict
        Dictionary containing input tau values and estimated tau values.
    """
    t = np.asarray(times, float)
    taus = np.atleast_1d(tau).astype(float)
    
    rng = default_rng(seed)
    # Single simulation case
    if taus.size == 1 and int(n_reps) == 1:
        y = gen_AR1(t, taus[0],rng=rng)
        if plot_series:
            plot_timeseries_scatter(
                t, y,
                title=f"Simulated AR(1), T={taus[0]} days",
                ylabel=f"Simulated AR(1), T={taus[0]} days"
            )
        tau_deb, tau_init = persistence_time(
            t, y,
            objective_plot=objective_plot,
            lag_plot=lag_plot,
            quiet=quiet
        )
        return {
            "mode": "single",
            "tau_true": float(taus[0]),
            "y": y,
            "tau_deb": float(tau_deb),
            "tau_init": float(tau_init),
            "seed": seed,
        }

    # Multiple simulations case

    tau_in_list, tau_init_list, tau_deb_list = [], [], []

    for tau0 in taus:
        for _ in range(int(n_reps)):

            y = gen_AR1(t, tau0, rng=rng)

           
            tau_deb, tau_init = persistence_time(
                t, y,
                objective_plot=False,
                lag_plot=False,
                quiet=True
            )
            tau_in_list.append(tau0)
            tau_init_list.append(tau_init)
            tau_deb_list.append(tau_deb)

    results = {
        "mode": "multi",
        "tau_in":   np.asarray(tau_in_list,  float),  
        "tau_init": np.asarray(tau_init_list, float),
        "tau_deb":  np.asarray(tau_deb_list,  float),
        "taus":     taus,                            
        "n_reps":   int(n_reps),
        "seed": seed,
    }

    plot_tau_distribution(results, title="AR(1) τ experiment", perfect_case=True)

    return results


 


def plot_tau_distribution(results, title="AR(1) τ experiment",
                         xlabel="Input tau", ylabel="Estimated tau",
                         perfect_case=True, legend=True, ax=None,
                         init_kwargs=None, deb_kwargs=None, line_kwargs=None,
                         show=True):
    """
    Plot input tau values against estimated tau values.

    Points close to the y = x line indicate that the estimator is recovering
    the simulated input tau values accurately.
    """
    tau_in   = results["tau_in"]
    tau_init = results["tau_init"]
    tau_deb  = results["tau_deb"]
    taus     = results["taus"]

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    init_kwargs = dict(color=MAGENTA, alpha=0.5, s=30, marker='*') if init_kwargs is None else init_kwargs
    deb_kwargs  = dict(color=TEAL,    alpha=0.5, s=30, marker='+')  if deb_kwargs  is None else deb_kwargs
    line_kwargs = dict(color='orange', lw=2, label="y = x")          if line_kwargs is None else line_kwargs

    ax.scatter(tau_in, tau_init, label="Initial",  **init_kwargs)
    ax.scatter(tau_in, tau_deb,  label="Debiased", **deb_kwargs)

    if perfect_case:
        x = np.linspace(float(taus.min())*0.9, float(taus.max())*1.1, 200)
        ax.plot(x, x, **line_kwargs)

    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if legend: ax.legend()
    if show:
        plt.tight_layout(); plt.show()
    return ax

#Montecarlo

def new_data(obs, eobs, rng=None):
    obs  = np.asarray(obs,  float)
    eobs = np.asarray(eobs, float)
    if rng is None:
        rng = default_rng()
    k = rng.standard_normal(len(obs))
    return obs + k * eobs
    """
    Generate one Monte Carlo realization by perturbing observations
    according to their measurement uncertainties.
    """

def run_tau_monte_carlo(times, obs, eobs, n_iter=1000, seed=None,
                        quiet=True, return_realizations=False):
    """
    Propagate observational uncertainties into persistence-time uncertainties.

    Each Monte Carlo iteration perturbs the observed data using eobs,
    estimates tau, and stores the initial and debiased tau values.

    Parameters
    ----------
    times : array-like
        Observation times.
    obs : array-like
        Observed values.
    eobs : array-like
        1-sigma uncertainties of obs.
    n_iter : int, default=1000
        Number of Monte Carlo realizations.
    seed : int, optional
        Seed for reproducibility.
    quiet : bool, default=True
        If False, print summary statistics.
    return_realizations : bool, default=False
        If True, return one example perturbed dataset.

    Returns
    -------
    dict
        Dictionary containing tau vectors, summary statistics, and optionally
        one example Monte Carlo realization.
    """

    rng = default_rng(seed)
    tau_init = np.empty(n_iter, float)
    tau_deb  = np.empty(n_iter, float)

    ndata_one = None
    idx_keep  = rng.integers(0, n_iter)

    for i in range(n_iter):
        ndata = new_data(obs, eobs, rng=rng)
        if i == idx_keep:
            ndata_one = ndata.copy()
        td, ti = persistence_time(times, ndata, quiet=True, objective_plot=False, lag_plot=False)
        tau_deb[i]  = td
        tau_init[i] = ti

    def _summ(x):
        x = np.asarray(x, float)
        return {
            "median": float(np.median(x)),
            "p16":    float(np.percentile(x, 16)),
            "p84":    float(np.percentile(x, 84)),
            "mean":   float(np.mean(x)),
            "std":    float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        }

    stats_deb  = _summ(tau_deb)
    stats_init = _summ(tau_init)

    if not quiet:
        print("[MC] tau_deb  median [p16, p84]:",
              f"{stats_deb['median']:.4g} [{stats_deb['p16']:.4g}, {stats_deb['p84']:.4g}]")
        print("[MC] tau_init median [p16, p84]:",
              f"{stats_init['median']:.4g} [{stats_init['p16']:.4g}, {stats_init['p84']:.4g}]")

    out = {
        "tau_deb_vec":  tau_deb,
        "tau_init_vec": tau_init,
        "stats_deb":    stats_deb,
        "stats_init":   stats_init,
        "idx_example":  int(idx_keep),
    }
    if return_realizations:
        out["ndata_example"] = ndata_one
    return out

def plot_mc_overlay(times, obs, eobs, ndata_example, title="Monte Carlo realization",
                    xlabel="Time (days)", ylabel="RV (m/s)"):
    """Overlay observaciones vs una realización MC."""
    plt.figure(figsize=(11, 6))
    plt.title(title)
    plt.errorbar(times, obs,   yerr=eobs, fmt='.', ls=None, alpha=0.85,
                 label="Observations", color=MAGENTA, markersize=8, elinewidth=1.5)
    plt.errorbar(times, ndata_example, yerr=eobs, fmt='.', ls=None, alpha=0.85,
                 label="MC realization", color=TEAL, markersize=8, elinewidth=1.5)
    plt.xlabel(xlabel); plt.ylabel(ylabel)
    plt.legend(loc='best', facecolor='white', framealpha=1)
    plt.grid(color='0.8'); plt.tight_layout(); plt.show()

# PDF/CDF
def plot_tau_pdf(tau_init_vec, tau_deb_vec, title=None, bins="auto", show_hist=True):
    """
    Plot normalized histograms of initial and debiased tau estimates,
    together with fitted normal distributions.

    Parameters
    ----------
    tau_init_vec : array-like
        Tau estimates before debiasing.
    tau_deb_vec : array-like
        Debiased tau estimates.
    title : str, optional
        Plot title.
    bins : int or sequence, optional
        Histogram bins.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    legend : bool, optional
        Whether to show the legend.
    ax : matplotlib.axes.Axes, optional
        Existing axis where the plot will be drawn.
    show : bool, optional
        Whether to call plt.show().
    init_hist_kwargs, deb_hist_kwargs : dict, optional
        Extra style options for the histograms.
    init_fit_kwargs, deb_fit_kwargs : dict, optional
        Extra style options for the fitted normal curves.

    Returns
    -------
    (mu_init, sigma_init), (mu_deb, sigma_deb), ax
        Fitted normal parameters and matplotlib axis.
    """
    d1 = _clean_vec(tau_init_vec)
    d2 = _clean_vec(tau_deb_vec)
    if d1.size < 3 or d2.size < 3:
        raise ValueError("I need >= 3 samples in each vector to fit a normal distribution.")

    mu1, s1 = norm.fit(d1)
    mu2, s2 = norm.fit(d2)

    xmin = float(min(d1.min(), d2.min()))
    xmax = float(max(d1.max(), d2.max()))
    xpdf = np.linspace(xmin, xmax, 1200)
    common_bins = np.histogram_bin_edges(np.r_[d1, d2], bins=bins)

    fig, ax = plt.subplots(figsize=(9, 6))
    if show_hist:
        ax.hist(d2, bins=common_bins, density=True, alpha=0.6, color=TEAL,    label="Debiased")
        ax.hist(d1, bins=common_bins, density=True, alpha=0.6, color=MAGENTA, label="Not debiased")

    ax.plot(xpdf, norm.pdf(xpdf, mu2, s2), "--", linewidth=2, color=TEAL,
            label=fr"$\mu={mu2:.2f},\ \sigma={s2:.2f}$")
    ax.plot(xpdf, norm.pdf(xpdf, mu1, s1), "--", linewidth=2, color=MAGENTA,
            label=fr"$\mu={mu1:.2f},\ \sigma={s1:.2f}$")

    if title is not None: ax.set_title(title)
    ax.set_ylabel("Probability distribution")
    ax.set_xlabel(r"$\tau$ (Days)")
    ax.grid(color="0.7", alpha=0.6)
    ax.legend(loc="upper right", framealpha=1)
    plt.tight_layout(); plt.show()

    return (mu1, s1), (mu2, s2)

def plot_tau_cdf(tau_init_vec, tau_deb_vec, title=None):

    d1 = _clean_vec(tau_init_vec)
    d2 = _clean_vec(tau_deb_vec)
    if d1.size < 3 or d2.size < 3:
        raise ValueError("I need >= 3 samples in each vector to fit a normal distribution.")

    mu1, s1 = norm.fit(d1)
    mu2, s2 = norm.fit(d2)
    xs1, ys1 = _ecdf_vec(d1)
    xs2, ys2 = _ecdf_vec(d2)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(xs2, ys2, ".", color=TEAL,    alpha=0.8, label="Empirical, debiased")
    ax.plot(xs2, norm.cdf(xs2, mu2, s2),  "-", color=TEAL,
            label=fr"Fitted, $\mu={mu2:.2f},\ \sigma={s2:.2f}$")

    ax.plot(xs1, ys1, ".", color=MAGENTA, alpha=0.8, label="Empirical, Not debiased")
    ax.plot(xs1, norm.cdf(xs1, mu1, s1),  "-", color=MAGENTA,
            label=fr"Fitted, $\mu={mu1:.2f},\ \sigma={s1:.2f}$")

    if title is not None: ax.set_title(title)
    ax.set_ylabel("Cumulative probability")
    ax.set_xlabel(r"$\tau$ (Days)")
    ax.grid(color="0.7", alpha=0.6)
    ax.legend(loc="lower right", framealpha=1)
    plt.tight_layout(); plt.show()

    return (mu1, s1), (mu2, s2)


def plot_tau_hist_fit(
    tau_init_vec,
    tau_deb_vec,
    title=None,
    bins=10,
    xlabel=r"$\tau$ (Days)",
    ylabel="Probability distribution",
    legend=True,
    ax=None,
    show=True,
    init_hist_kwargs=None,
    deb_hist_kwargs=None,
    init_fit_kwargs=None,
    deb_fit_kwargs=None,
):
    """
    Plot histograms of initial and debiased tau estimates with fitted
    normal probability density functions.
    """
    d_init = _clean_vec(tau_init_vec)
    d_deb = _clean_vec(tau_deb_vec)

    if d_init.size < 3 or d_deb.size < 3:
        raise ValueError("I need >= 3 samples in each vector to fit a normal distribution.")

    mu_init, sigma_init = norm.fit(d_init)
    mu_deb, sigma_deb = norm.fit(d_deb)

    if sigma_init <= 0 or sigma_deb <= 0:
        raise ValueError("The fitted sigma is zero or negative. Check if all tau values are identical.")

    xmin = float(min(d_init.min(), d_deb.min()))
    xmax = float(max(d_init.max(), d_deb.max()))

    if xmin == xmax:
        xmin -= 1.0
        xmax += 1.0

    xpdf = np.linspace(xmin, xmax, 1200)
    common_bins = np.histogram_bin_edges(np.r_[d_init, d_deb], bins=bins)

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
    else:
        fig = ax.figure

    default_deb_hist_kwargs = dict(
        rwidth=0.9,
        color=TEAL,
        alpha=0.6,
        density=True,
        label="Debiased",
    )

    default_init_hist_kwargs = dict(
        rwidth=0.9,
        color=MAGENTA,
        alpha=0.6,
        density=True,
        label="Not debiased",
    )

    default_deb_fit_kwargs = dict(
        color=TEAL,
        linestyle="--",
        linewidth=2,
        label=fr"$\mu={mu_deb:.2f},\ \sigma={sigma_deb:.2f}$",
    )

    default_init_fit_kwargs = dict(
        color=MAGENTA,
        linestyle="--",
        linewidth=2,
        label=fr"$\mu={mu_init:.2f},\ \sigma={sigma_init:.2f}$",
    )

    if deb_hist_kwargs is not None:
        default_deb_hist_kwargs.update(deb_hist_kwargs)

    if init_hist_kwargs is not None:
        default_init_hist_kwargs.update(init_hist_kwargs)

    if deb_fit_kwargs is not None:
        default_deb_fit_kwargs.update(deb_fit_kwargs)

    if init_fit_kwargs is not None:
        default_init_fit_kwargs.update(init_fit_kwargs)

    ax.hist(d_deb, bins=common_bins, **default_deb_hist_kwargs)
    ax.hist(d_init, bins=common_bins, **default_init_hist_kwargs)

    ax.plot(
        xpdf,
        norm.pdf(xpdf, loc=mu_deb, scale=sigma_deb),
        **default_deb_fit_kwargs,
    )

    ax.plot(
        xpdf,
        norm.pdf(xpdf, loc=mu_init, scale=sigma_init),
        **default_init_fit_kwargs,
    )

    if title is not None:
        ax.set_title(title)

    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(color="0.4", alpha=0.6)

    if legend:
        ax.legend(fontsize="small")

    fig.tight_layout()

    if show:
        plt.show()

    return (mu_init, sigma_init), (mu_deb, sigma_deb)

