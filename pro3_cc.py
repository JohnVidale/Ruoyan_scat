#!/usr/bin/env python
# coding: utf-8

# In[1]:
import numpy as np
import os
import xarray as xr
import scipy as sp
from scipy import signal
import scipy.ndimage
import salvus.namespace as sn
import salvus.toolbox.toolbox as st
import matplotlib.pyplot as plt
import operator
from obspy.core import read
from obspy.core import Trace
from obspy.core import Stream
from salvus.flow import api
from salvus.flow import simple_config as sc
from salvus.mesh import simple_mesh as sm
from obspy.signal.trigger import classic_sta_lta, trigger_onset, recursive_sta_lta


def cc_measure_tshift(tr1='',tr2='',tarr_beg=0,cc_twin=1,cc_len=0.3, cc_delta=0.1, cc_interp1d=10):
    '''
    compute the cc measurement of time shift and cc coefficients

    Args:
        tr1 (obspy.Trace): First seismic trace.
        tr2 (obspy.Trace): Second seismic trace.
        tarr_beg (float): Start time of the trace array (seconds).
        cc_twin (float): Time window for cross-correlation (seconds).
        cc_len (float): Time window shift to compute CC (fraction of the whole time window).
        cc_delta (float): Time interval for CC (seconds).
        cc_interp1d (int): Interpolation factor.

    Returns:
        cc_ttt (numpy.ndarray): Time series of CC time values.
        cc_coeff (numpy.ndarray): CC coefficient series.
        cc_tshift (numpy.ndarray): Measured time shift series.
    '''
    import numpy as np
    from obspy.signal.cross_correlation import correlate
    from scipy.interpolate import interp1d
    from scipy.interpolate import CubicSpline
    import matplotlib.pyplot as plt

    ttt = np.arange(tr1.stats.npts)*tr1.stats.delta + tarr_beg

    if cc_delta < tr1.stats.delta or cc_delta < tr2.stats.delta:
        print('cc_delta is not greater than or equal to trace dt, quitting')
        return -1
    
    #% specify cc time series
    cc_ttt_beg = ttt[0]  + cc_twin/2 + cc_delta
    cc_ttt_end = ttt[-1] - cc_twin/2 - cc_delta
    cc_ttt_npts = int((cc_ttt_end - cc_ttt_beg)/cc_delta) + 1
    cc_ttt = cc_ttt_beg + np.arange(cc_ttt_npts)*cc_delta

    # transfer cc time series to seismic trace time index
    cc_ttt_indx = np.around((cc_ttt-tarr_beg)/tr1.stats.delta) + 1

    #% form cc time series & time shift arrays
    cc_coef = np.zeros(len(cc_ttt))
    cc_tshift = np.zeros(len(cc_ttt))

    ntwin = np.around(cc_twin/tr1.stats.delta) # number of cc seismogram samples

    #% loop through all lags to correlate
    for ii in range(cc_ttt_npts):
        # generate indices of starting and ending points
        nbeg = int(round(cc_ttt_indx[ii] - int(ntwin/2)))
        nend = int(round(cc_ttt_indx[ii] + int(ntwin/2)))
        # print(nbeg,nend)
        ntt = nend - nbeg
        # extract seismogram segment for correlation
        arr1 = tr1.data[nbeg:nend]
        arr2 = tr2.data[nbeg:nend]

        tt = np.arange(ntt)*tr1.stats.delta
        # f1 = interp1d(tt, arr1, kind='cubic') # interpolated function
        # f2 = interp1d(tt, arr2, kind='cubic')
        f1 = CubicSpline(tt, arr1) # interpolated function
        f2 = CubicSpline(tt, arr2)

        cc_ntt = (ntt-1)*cc_interp1d + 1
        cc_tt = np.linspace(tt[0], tt[-1], cc_ntt) # interpolated cc time series
        arr1_new = f1(cc_tt) # interpolate seismogram
        arr2_new = f2(cc_tt) # interpolate seismogram

        nshift = int((cc_twin * cc_len) / tr1.stats.delta) # cc shift number
        nshift_new = nshift * cc_interp1d
        cc = correlate(arr1_new, arr2_new, nshift_new); # cc with interpolation

        cc_coef[ii] = np.amax(cc)   # peak cc coefficient
        cc_max_indx = np.argmax(cc)   # cc max
        # convert cc shift from index to seconds
        cc_tshift[ii] = -(cc_max_indx-1-int(nshift_new))*tr1.stats.delta / cc_interp1d

    return cc_ttt, cc_coef, cc_tshift

# %%
def calculate_score(on_off, known_arrivals, tolerance=0.5):
    """
    Calculate a score for STA/LTA trigger based on known event arrivals.
    
    Parameters:
        on_off (array): Array of trigger on and off indices from STA/LTA.
        known_arrivals (list): List of known event arrival times in seconds.
        tolerance (float): Time tolerance in seconds for matching detections.
    
    Returns:
        int: The score representing the performance of the STA/LTA parameters.
    """
    score = 0
    matched_detections = 0
    
    # Check each known arrival to see if it has been detected
    for arrival in known_arrivals:
        # Convert the arrival time to index
        arrival_index = int(arrival * srate)
        
        # Check if any detection is within the tolerance window of the known arrival
        if any((on <= arrival_index <= off for on, off in on_off)):
            matched_detections += 1
        else:
            # Penalize the score for a missed event (false negative)
            score -= 1
    
    # Add the number of matched detections to the score
    score += matched_detections
    
    # Penalize the score for any false positives (extra detections not matching known arrivals)
    false_positives = len(on_off) - matched_detections
    score -= false_positives
    
    return score
#%% align

def detect_first_arrival(trace, srate, sta_window, lta_window, threshold_on, threshold_off):
    """
    Detect the first significant arrival on a seismic trace using STA/LTA algorithm.

    Parameters:
        trace (Trace): The seismic trace to analyze.
        srate (float): Sample rate of the trace.
        sta_window (float): Short-term average window in seconds.
        lta_window (float): Long-term average window in seconds.
        threshold_on (float): STA/LTA ratio threshold for triggering an event.
        threshold_off (float): STA/LTA ratio threshold for turning off the event.

    Returns:
        float: The arrival time in seconds since the start of the trace.
    """
    # Calculate the STA/LTA
    sta_samples = int(sta_window * srate)
    lta_samples = int(lta_window * srate)
    sta_lta_ratio = recursive_sta_lta(trace.data, sta_samples, lta_samples)
    plt.plot(sta_lta_ratio)
    # Detect triggers
    on_of = trigger_onset(sta_lta_ratio, threshold_on, threshold_off)
    if len(on_of) == 0:
        # No triggers found
        return None
    # Convert the sample index of the first trigger to time
    arrival_sample = on_of[0][0]
    arrival_time = arrival_sample / srate
    return arrival_time + trace.stats.starttime.timestamp

# %%
def empirical_threshold_tuning(trace, srate, sta_window, lta_window, min_threshold, max_threshold, step):
    """
    Empirically find an appropriate threshold for triggering events based on STA/LTA ratio.
    
    Parameters:
        trace (Trace): The seismic trace to analyze.
        srate (float): Sample rate of the trace.
        sta_window (float): Short-term average window in seconds.
        lta_window (float): Long-term average window in seconds.
        min_threshold (float): Minimum threshold to start testing.
        max_threshold (float): Maximum threshold to end testing.
        step (float): Step size for threshold testing.
        
    Returns:
        float: An empirically determined threshold value.
    """
    sta_samples = int(sta_window * srate)
    lta_samples = int(lta_window * srate)
    
    best_threshold = min_threshold
    lowest_jump_count = float('inf')

    for threshold in np.arange(min_threshold, max_threshold, step):
        sta_lta_ratio = classic_sta_lta(trace.data, sta_samples, lta_samples)
        trigger_indices = trigger_onset(sta_lta_ratio, threshold, threshold / 2)

        # Count the number of 'jumps' in the STA/LTA ratio
        jump_count = sum(np.diff(sta_lta_ratio[trigger_indices[:, 0]]) > threshold)

        # We prefer fewer 'jumps' as it may indicate more stable event detection
        if jump_count < lowest_jump_count:
            lowest_jump_count = jump_count
            best_threshold = threshold

    return best_threshold

#%% Define a function to automate STA/LTA parameter testing
def test_sta_lta_parameters(trace, srate, sta_windows, lta_windows, thresholds_on, thresholds_off):
    best_params = None
    highest_score = 0  # Define a scoring system based on your criteria
    for sta_window in sta_windows:
        for lta_window in lta_windows:
            for threshold_on in thresholds_on:
                for threshold_off in thresholds_off:
                    sta_samples = int(sta_window * srate)
                    lta_samples = int(lta_window * srate)
                    sta_lta_ratio = classic_sta_lta(trace.data, sta_samples, lta_samples)
                    on_off = trigger_onset(sta_lta_ratio, threshold_on, threshold_off)
                    score = calculate_score(on_off)  # Implement this function based on your scoring criteria
                    
                    if score > highest_score:
                        highest_score = score
                        best_params = (sta_window, lta_window, threshold_on, threshold_off)
    return best_params



if __name__ == "__main__":
    
    # Usage
    sta_window = 0.5  # STA window in seconds
    lta_window = 5  # LTA window in seconds
    threshold_on = 3.5  # Trigger on threshold
    threshold_off = 0.5  # Trigger off threshold
    srate = 100  # Sample rate of your data

    my_trace = st_right[0][90]
    # Assuming you have a trace object `my_trace`
    first_arrival_time = detect_first_arrival(my_trace, srate, sta_window, lta_window, threshold_on, threshold_off)

    if first_arrival_time is not None:
        print(f"First significant arrival detected at: {first_arrival_time} seconds")
    else:
        print("No significant arrival detected.")
    # plt.plot(my_trace)
    # plt.scatter(srate*first_arrival_time,0,color='r')

    step = 0.1
    empirical_threshold_tuning(my_trace, srate, sta_window, lta_window, threshold_off, threshold_off, step)
    # Assuming you have a 'trace' and 'srate'
    sta_windows = np.linspace(0.5, 2, 4)  # Example: test 0.5s to 2s in 4 steps
    lta_windows = np.linspace(5, 20, 4)   # Example: test 5s to 20s in 4 steps
    thresholds_on = np.linspace(1.5, 3, 4)   # Example: test threshold on from 1.5 to 3 in 4 steps
    thresholds_off = np.linspace(1, 2, 4)    # Example: test threshold off from 1 to 2 in 4 steps

    best_parameters = test_sta_lta_parameters(trace, srate, sta_windows, lta_windows, thresholds_on, thresholds_off)



    pass