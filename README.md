# tauest

`tauest` is a Python package for estimating the persistence time of irregularly sampled time series using an AR(1)-like model.

The package is designed for time-series applications where the sampling is not necessarily uniform, such as radial velocity measurements, spectral indicators, photometry, or simulated stochastic data.

## Features

* Simulate AR(1)-like time series with a known persistence time.
* Estimate persistence time from observed data.
* Compare input and recovered persistence times using simulation experiments.
* Propagate observational uncertainties with Monte Carlo sampling.
* Plot diagnostic figures, tau distributions, PDFs, and CDFs.

## Installation

From the main project folder, run:

```bash
pip install -e .
```

This installs the package in editable mode. If you modify the source code, the changes will be reflected without reinstalling the package.

## Dependencies

`tauest` requires:

```text
numpy
scipy
matplotlib
```

These dependencies are listed in `pyproject.toml`.

## Quick start

```python
import numpy as np
import tauest as pt

# Create example observation times
times = np.linspace(0, 100, 500)

# Simulate an AR(1)-like time series with tau = 10
y = pt.gen_AR1(times, tau=10, seed=42)

# Estimate the persistence time
tau_deb, tau_init = pt.persistence_time(
    times,
    y,
    objective_plot=False,
    lag_plot=False,
    quiet=False
)

print("Debiased tau:", tau_deb)
print("Initial tau:", tau_init)
```

## Important note about units

The persistence time `tau` has the same units as the input time array.

For example, if `times` is in days, then the estimated `tau` is also in days.
If `times` is in seconds, then `tau` is also in seconds.

## Plot a time series

```python
pt.plot_timeseries_scatter(
    times,
    y,
    title="Simulated AR(1) time series",
    xlabel="Time (days)",
    ylabel="Simulated value"
)
```

## Estimate persistence time from real data

For real observations, use:

```python
tau_deb, tau_init = pt.persistence_time(
    times,
    obs,
    objective_plot=True,
    lag_plot=True,
    quiet=False
)
```

where:

* `times` is the observation time array.
* `obs` is the observed quantity, such as RV, FWHM, BIS, flux, or another time-series observable.

The function returns:

```python
tau_deb, tau_init
```

where:

* `tau_init` is the initial persistence-time estimate.
* `tau_deb` is the debiased persistence-time estimate.

## Simulation recovery experiment

You can test whether the estimator recovers known input values of `tau`:

```python
taus = [3.0, 5.0, 10.0, 20.0]

experiment = pt.run_simulation_and_estimation(
    times,
    tau=taus,
    n_reps=10,
    seed=42,
    plot_series=False,
    objective_plot=False,
    lag_plot=False
)
```

The output is a dictionary containing the input and estimated tau values:

```python
experiment["tau_in"]
experiment["tau_init"]
experiment["tau_deb"]
```

To plot the recovery experiment:

```python
pt.plot_tau_distribution(
    experiment,
    title="Tau recovery experiment",
    xlabel="Input tau",
    ylabel="Estimated tau"
)
```

Points close to the `y = x` line indicate that the estimator is recovering the simulated input tau values accurately.

## Monte Carlo uncertainty propagation

If your observations have uncertainties, you can propagate them into the tau estimate using Monte Carlo sampling:

```python
mc = pt.run_tau_monte_carlo(
    times,
    obs,
    eobs,
    n_iter=1000,
    seed=42,
    quiet=False,
    return_realizations=True
)
```

where:

* `obs` is the observed time series.
* `eobs` is the 1-sigma uncertainty of each observation.
* `n_iter` is the number of Monte Carlo realizations.

The output contains:

```python
mc["tau_init_vec"]
mc["tau_deb_vec"]
mc["stats_init"]
mc["stats_deb"]
```

For example:

```python
print(mc["stats_deb"])
```

## Plot Monte Carlo tau distributions

```python
pt.plot_tau_hist_fit(
    mc["tau_init_vec"],
    mc["tau_deb_vec"],
    title="Persistence-time distribution",
    xlabel=r"$\tau$ (days)",
    ylabel="Probability distribution"
)
```

You can also plot the PDF and CDF:

```python
pt.plot_tau_pdf(
    mc["tau_init_vec"],
    mc["tau_deb_vec"],
    title="Tau PDF"
)

pt.plot_tau_cdf(
    mc["tau_init_vec"],
    mc["tau_deb_vec"],
    title="Tau CDF"
)
```

## Plot one Monte Carlo realization

If `return_realizations=True`, one perturbed realization is stored in the output:

```python
pt.plot_mc_overlay(
    times,
    obs,
    eobs,
    mc["ndata_example"],
    title="Monte Carlo realization",
    xlabel="Time (days)",
    ylabel="Observable"
)
```

## Reproducibility

Most simulation functions accept a `seed` argument. Using the same seed should reproduce the same random realization.

Example:

```python
y1 = pt.gen_AR1(times, tau=10, seed=42)
y2 = pt.gen_AR1(times, tau=10, seed=42)
```

Both `y1` and `y2` should be identical.

## Basic API

Main functions:

```python
pt.gen_AR1(...)
pt.persistence_time(...)
pt.run_simulation_and_estimation(...)
pt.run_tau_monte_carlo(...)
pt.plot_tau_distribution(...)
pt.plot_tau_hist_fit(...)
pt.plot_tau_pdf(...)
pt.plot_tau_cdf(...)
pt.plot_mc_overlay(...)
```

## Limitations

This package uses an AR(1)-like model to estimate persistence time. The result should be interpreted as a model-dependent timescale, not as a guaranteed physical timescale in all systems.

The reliability of the estimate depends on the time sampling, noise level, number of data points, and whether an AR(1)-like model is appropriate for the data.

