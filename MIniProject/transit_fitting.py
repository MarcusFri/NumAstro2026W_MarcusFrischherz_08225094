
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2, median_abs_deviation
from numpy.lib.stride_tricks import sliding_window_view

# Investigate noise
def estimate_sigma(flux):
    """
    Robustly estimate the standard deviation of Gaussian
    measurement noise using consecutive flux differences.
    """
    return median_abs_deviation(
        np.diff(flux),
        scale="normal"
    ) / np.sqrt(2)

def chi_sq(flux, startT, dur, sigma):
    """
    Calculate chi-square and optimal transit depth for a
    transit starting at index startT with duration dur
    (measured in number of data points).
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

def find_best_chi2(flux, sigma, do_plot=False):
    """ 
    Find the best fitting model for a given flux
    """
    count = len(flux)
    # Sampling of transit start times
    time_grid = np.arange(0, count)

    # Sampling of transit durations
    dur_min = 3
    dur_max = count // 2

    dur_grid = np.arange(dur_min, dur_max + 1)

    # Generate parameter meshgrid
    start, duration = np.meshgrid(time_grid, dur_grid)

    # Initialize result arrays
    chi = np.full(start.shape, np.inf)
    depth = np.full(start.shape, np.nan)

    # Evaluate all parameter combinations
    for idx in np.ndindex(start.shape):

        s = start[idx]
        d = duration[idx]

        # Skip physically invalid transit intervals
        if s + d > count:
            continue

        chi[idx], depth[idx] = chi_sq(flux, s, d, sigma)

    # Find the index of the minimum chi-square
    best_idx = np.unravel_index(np.argmin(chi), chi.shape)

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

def find_best_chi2_windows(flux, sigma, do_plot=False):
    """ 
    Find the best fitting model for a given flux
    using the sliding window mechanism
    """
    count = len(flux)

    # Sampling of transit start times
    time_grid = np.arange(0, count)

    # Sampling of transit durations
    dur_min = 3
    dur_max = count // 2

    dur_grid = np.arange(dur_min, dur_max + 1)

    # Generate parameter meshgrid
    start, duration = np.meshgrid(time_grid, dur_grid)

    # Initialize result arrays
    chi = np.full(start.shape, np.inf)
    depth = np.full(start.shape, np.nan)

    for i, d in enumerate(dur_grid):

        chis_w, depths_w = chi_sq_windows(flux, d, sigma)

        chi[i, :len(chis_w)] = chis_w
        depth[i, :len(depths_w)] = depths_w
    
    # Find the index of the minimum chi-square
    # we are simply looking for the cell with the smallest value of chi
    best_idx = np.unravel_index(np.argmin(chi), chi.shape)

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