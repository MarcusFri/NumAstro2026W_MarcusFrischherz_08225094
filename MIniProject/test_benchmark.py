import numpy as np
import pytest

from transit_fitting import (
    find_best_chi2,
    find_best_chi2_windows,
    generate_flux,
    fit_transit,
    estimate_sigma
)


@pytest.fixture
def test_data():

    count = 1000

    true_start = 0.3
    true_end = 0.35
    true_depth = 0.01

    date = np.linspace(0, 1, count)
    dt = date[1] - date[0]

    rng = np.random.default_rng(42)

    start_ind = round(true_start / dt)
    duration_ind = round(
        (true_end - true_start) / dt
    )

    flux = generate_flux(
        count, start_ind, duration_ind,
        true_depth, 0.005, rng
    )

    sigma = estimate_sigma(flux)

    return date, flux, sigma


def test_benchmark_grid(benchmark, test_data):

    date, flux, sigma = test_data

    benchmark(find_best_chi2, flux, sigma)


def test_benchmark_windows(benchmark, test_data):

    date, flux, sigma = test_data

    benchmark(find_best_chi2_windows, flux, sigma)


def test_benchmark_fitter_transit(benchmark, test_data):

    date, flux, sigma = test_data

    benchmark(fit_transit, date, flux, sigma)


def test_benchmark_fitter_transit_auto(benchmark, test_data):

    date, flux, sigma = test_data

    benchmark(fit_transit, date, flux)