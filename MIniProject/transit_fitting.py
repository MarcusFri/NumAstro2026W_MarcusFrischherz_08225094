
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2, median_abs_deviation
from numpy.lib.stride_tricks import sliding_window_view
from codetiming import Timer
from contextlib import nullcontext

# Investigate noise
def estimate_sigma(flux):
    """
    Robustly estimate the standard deviation of Gaussian
    measurement noise using consecutive flux differences.
    IN:    array with flux value
    OUT:   standard deviation 
    """
    return median_abs_deviation(
        np.diff(flux),
        scale="normal"
    ) / np.sqrt(2)

def generate_flux(count, startT, duration, depth, noise, rng):
    """
    Generate synthetic transit data with Gaussian noise.
    IN:
        number of points
        start time (index in flux array)
        duration (delta in index)
        depth of transit
        noise level
        random number generator
    OUT:
        array of flux values
    """

    flux = np.ones(count)
    flux += rng.normal(0, noise, size=count)

    flux[startT:startT + duration] -= depth

    return flux

def chi_sq(flux, startT, dur, sigma):
    """
    Calculate chi-square and optimal transit depth for a
    transit starting at index startT with duration dur
    (measured in number of data points).
    IN:
        array with flux levels
        start time (index in array)
        duration (delta in index)
        noise level (standard deviation) in flux
    OUT:
        chi^2 of flux with the modelled transit
        estimated depth of transit
    """

    # Extract in-transit measurements
    F_transit = flux[startT:startT + dur]

    # Calculate optimal nonnegative transit depth
    depth = np.clip(1 - F_transit.mean(), 0, 1)

    # Generate model transit
    model = np.ones_like(flux)
    model[startT:startT + dur] -= depth

    # Calculate chi-square
    chi = np.sum(((flux - model) / sigma)**2)

    return chi, depth

""" 
Now we optimize: we look at all start times simultaneously, and only need a loop
over the duration
"""

def chi_sq_windows(flux, dur, sigma):
    """
    Calculate chi-square and optimal transit depth
    for all possible start indices at a fixed duration.
    IN:
        array with flux levels
        duration (delta in index)
        noise level (standard deviation) in flux
    OUT:
        chi^2 of flux with the modelled transit (array for all start times)
        estimated depth of transit (array for all start times)    
    """

    chi_null = np.sum(((flux - 1) / sigma)**2)

    windows = sliding_window_view(flux, window_shape=dur)

    depths = np.clip(1 - windows.mean(axis=1), 0, 1)

    chi_inside_null = np.sum(
        ((windows - 1) / sigma)**2,
        axis=1
    )

    chi_inside_transit = np.sum(
        ((windows - (1 - depths[:, None])) / sigma)**2,
        axis=1
    )

    chis = chi_null - chi_inside_null + chi_inside_transit

    return chis, depths

def find_best_chi2(flux, sigma, do_plot=False, profile=False):
    """ 
    Find the best fitting model for a given flux
    IN:
        array with flux levels
        noise level (standard deviation) in flux
        do_plot (boolean, default False): create a plot och chi^2
        profile (boolean, default False): create performance profile
    OUT:
        estimated stat time (index in flux)
        estimated duration (delta in index)
        estimated depth of transit (array for all start times) 
        chi^2 of best transit model
    """
    def phase(name):
        if profile:
            return Timer(
                name=f"grid.{name}",
                logger=None
            )
        return nullcontext()

    with phase("0_grid"):   

        count = len(flux)
        # Sampling of transit start times
        time_grid = np.arange(0, count)

        # Sampling of transit durations
        dur_min = 3
        dur_max = count // 2

        dur_grid = np.arange(dur_min, dur_max + 1)

        # Generate parameter meshgrid
        start, duration = np.meshgrid(time_grid, dur_grid)

    with phase("1_init"):

        # Initialize result arrays
        chi = np.full(start.shape, np.inf)
        depth = np.full(start.shape, np.nan)

    with phase("2_evaluation"):

        # Evaluate all parameter combinations
        for idx in np.ndindex(start.shape):

            s = start[idx]
            d = duration[idx]

            # Skip physically invalid transit intervals
            if s + d > count:
                continue

            chi[idx], depth[idx] = chi_sq(flux, s, d, sigma)

    with phase("3_minimum"):

        # Find the index of the minimum chi-square
        best_idx = np.unravel_index(np.argmin(chi), chi.shape)

    with phase("4_extraction"):

        # Extract best-fitting parameters
        best_start = start[best_idx]
        best_duration = duration[best_idx]
        best_depth = depth[best_idx]
        best_chi = chi[best_idx]

    if do_plot:
        plt.pcolormesh(
            start,
            duration,
            np.ma.masked_invalid(chi),
            shading="auto",
            cmap="viridis"
        )

        plt.colorbar(label=r"$\chi^2$")

        plt.scatter(best_start, best_duration,
                    color="red", marker="x",
                    label="Best fit")

        plt.xlabel("Transit starting index")
        plt.ylabel("Transit duration [samples]")
        plt.legend()
        plt.show()
    
    return best_start, best_duration, best_depth, best_chi

def find_best_chi2_windows(flux, sigma, do_plot=False, profile=False):
    """ 
    Find the best fitting model for a given flux
    using the sliding window mechanism
    IN:
        array with flux levels
        noise level (standard deviation) in flux
        do_plot (boolean, default False): create a plot och chi^2
        profile (boolean, default False): create performance profile
    OUT:
        estimated stat time (index in flux)
        estimated duration (delta in index)
        estimated depth of transit (array for all start times) 
        chi^2 of best transit model
    """
    def phase(name):
        if profile:
            return Timer(
                name=f"window.{name}",
                logger=None
            )
        return nullcontext()
    
    with phase("0_grid"):

        count = len(flux)

        # Sampling of transit start times
        time_grid = np.arange(0, count)

        # Sampling of transit durations
        dur_min = 3
        dur_max = count // 2

        dur_grid = np.arange(dur_min, dur_max + 1)

        # Generate parameter meshgrid
        start, duration = np.meshgrid(time_grid, dur_grid)

    with phase("1_init"):

        # Initialize result arrays
        chi = np.full(start.shape, np.inf)
        depth = np.full(start.shape, np.nan)

    with phase("2_evaluation"):

        for i, d in enumerate(dur_grid):

            chis_w, depths_w = chi_sq_windows(flux, d, sigma)

            chi[i, :len(chis_w)] = chis_w
            depth[i, :len(depths_w)] = depths_w
    
    with phase("3_minimum"):
    
        # Find the index of the minimum chi-square
        # we are simply looking for the cell with the smallest value of chi
        best_idx = np.unravel_index(np.argmin(chi), chi.shape)

    with phase("4_extraction"):

        # Extract best-fitting parameters
        best_start = start[best_idx]
        best_duration = duration[best_idx]
        best_depth = depth[best_idx]
        best_chi = chi[best_idx]

    if do_plot:
        plt.pcolormesh(
            start,
            duration,
            np.ma.masked_invalid(chi),
            shading="auto",
            cmap="viridis"
        )

        plt.colorbar(label=r"$\chi^2$")

        plt.scatter(best_start, best_duration,
                    color="red", marker="x",
                    label="Best fit")

        plt.xlabel("Transit starting index")
        plt.ylabel("Transit duration [samples]")
        plt.legend()
        plt.show()
    
    return best_start, best_duration, best_depth, best_chi

def fit_transit(date, flux, sigma=None, chi_threshold=50):
    """
    Fit a rectangular transit model and evaluate its significance.

    If sigma is not provided, estimate the noise level
    directly from the flux data.
    IN:
        array of start times
        array of flux values
        standard deviation of flux, or None (default)
            when None is passed, the function will estimate the noise
        detection threshold on required chi^2 improvement (default = 50)
    OUT:
        detected a transit (boolean)
        if YES:
            date value of estimated start
            end date value of transit
            estimated depth
        if NO:
            None
            None
            None
        chi^ improvement
    """

    if sigma is None:
        sigma = estimate_sigma(flux)

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma must be finite and positive.")

    best_start, best_duration, best_depth, best_chi = \
        find_best_chi2_windows(flux, sigma, do_plot=False)

    chi_null = np.sum(((flux - 1) / sigma)**2)
    delta_chi = chi_null - best_chi

    if delta_chi >= chi_threshold:
        return True, date[best_start], \
            date[best_start + best_duration - 1], \
            best_depth, delta_chi

    return False, None, None, None, delta_chi