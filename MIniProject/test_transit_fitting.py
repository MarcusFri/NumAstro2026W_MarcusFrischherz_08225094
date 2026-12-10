import numpy as np
import pytest
import transit_fitting as tf

@pytest.mark.parametrize(
    "noise",
    [
        0.01,
        pytest.param(
            0.05,
            marks=pytest.mark.xfail(
                reason="Low signal-to-noise ratio",
                raises=AssertionError
            )
        )
    ]
)
def test_parameter_recovery(noise):

    count = 720
    true_start = 317
    true_duration = 87
    true_depth = 0.0101

    rng = np.random.default_rng(42)

    # Generate synthetic transit
    flux = tf.generate_flux(count, true_start, true_duration, 
                            true_depth, noise, rng)

    # Fit transit
    sigma = tf.estimate_sigma(flux)

    start, duration, depth, chi = \
        tf.find_best_chi2_windows(flux, sigma)

    # Verify parameter recovery
    assert depth == pytest.approx(true_depth, rel=0.15)

    assert start == pytest.approx(
        true_start, abs=0.15 * true_duration
    )

    assert duration == pytest.approx(true_duration, rel=0.15)

def test_pure_noise():
    """ 
    We are creating pure noise and asserting that at the established level
    of a minimum improvement of chi^2 of 50, we are not detecting a transit
    (no false positive)
    """

    count = 720
    noise = 0.01
    chi_sq_thr = 50

    rng = np.random.default_rng(123)

    # Generate pure noise
    flux = 1 + rng.normal(0, noise, size=count)

    # Fit apparent transit
    sigma = tf.estimate_sigma(flux)

    start, duration, depth, chi = \
        tf.find_best_chi2_windows(flux, sigma)

    # Calculate improvement
    chi_null = np.sum(((flux - 1) / sigma)**2)
    delta_chi = chi_null - chi

    # Verify rejection of apparent transit
    assert delta_chi <= chi_sq_thr

def test_physical_constraints():
    """ 
    We are asserting physical constraints, like 0 <= depth <= 1,
    start >= 0, chi^2 > 0
    """

    count = 720
    noise = 0.5

    rng = np.random.default_rng(456)

    flux = 1 + rng.normal(0, noise, size=count)

    sigma = tf.estimate_sigma(flux)

    start, duration, depth, chi = \
        tf.find_best_chi2_windows(flux, sigma)

    assert 0 <= depth <= 1

    assert duration >= 3

    assert duration <= count // 2

    assert start >= 0

    assert start + duration <= count

    assert chi >= 0

def test_algorithm_equivalence():
    """ 
    We are comparing our two fitting algorithms
    """

    rng = np.random.default_rng(789)

    flux = 1 + rng.normal(0, 0.001, size=720)
    flux[317:404] -= 0.01

    sigma = tf.estimate_sigma(flux)

    result_ref = tf.find_best_chi2(flux, sigma)

    result_win = tf.find_best_chi2_windows(flux, sigma)

    # Start index and duration
    assert result_ref[0] == result_win[0]
    assert result_ref[1] == result_win[1]

    # Depth and chi-square
    assert result_ref[2:] == pytest.approx(result_win[2:])

def test_fitter_noise():

    rng = np.random.default_rng(8225094)

    date = np.arange(720)
    flux = 1 + rng.normal(0, 0.03, size=len(date))

    detected, start, end, depth, delta_chi = \
        tf.fit_transit(date, flux)

    assert not detected
    assert start is None
    assert end is None
    assert depth is None
    assert delta_chi < 50

def test_fitter_transit():
    true_start = 0.3
    true_end = 0.35
    true_depth = 0.01
    interval_start = 0
    interval_end = 1
    interval_length = interval_end - interval_start
    duration = (true_end - true_start)
    count = 1000
    date = np.linspace(interval_start, interval_end, count)

    rng = np.random.default_rng(42)

    # Generate synthetic transit
    # now we need to transform to indices
    start_ind = int((true_start - interval_start) * count)
    duration_ind = int((true_end - true_start) * count)

    flux = tf.generate_flux(len(date), start_ind, duration_ind, 
                            true_depth, 0.005, rng)

    detected, start, end, depth, chi = \
        tf.fit_transit(date, flux)

    # Verify parameter recovery

    assert detected == True

    assert depth == pytest.approx(true_depth, rel=0.15)

    assert start == pytest.approx(true_start, rel=0.15)

    assert end == pytest.approx(true_end, rel=0.15)    