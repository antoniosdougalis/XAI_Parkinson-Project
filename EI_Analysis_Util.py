# -*- coding: utf-8 -*-
"""
Created on Thu Feb 12 16:38:59 2026

@author: Antonios Dougalis, Feb 2026, Kozani, Greece
antoniosdougalis(at)gmail.com
"""

import numpy as np
import os


#%% 1. compute DFA at different frequency bands 

# Import the function for computing fluctuation analyses
from scipy.signal import butter, filtfilt, hilbert
from neurodsp.aperiodic import compute_fluctuations

def deoverlap_epochedSignal(epoched_EEG, overlap = None):
    
    '''
    De overlap epoched signal (epochs x n_chans x n_pnts) to chans x continuous data points
    epoched_EEG: data as n_epochs, n_chans, n_pnts 
    overlap: franctional overlpa of the epochs in the signal (default to 0.2)
    
    '''
    
    if overlap is None:
        overlap = 0.2
    else:
        overlap= overlap
        
    # de overlap the epoched data    
    n_epochs, n_chans, n_pnts = epoched_EEG.shape
    total_pnts = n_epochs*n_pnts
    
    # define overlap parameters
    n_overlap = int(n_pnts * overlap);         # = 250
    validLen  = int(n_pnts - n_overlap);        # = 1000
    
    # flatten the subject data into channels x total_points per channel 
    deoverlaped_cont_EEG = np.zeros( (n_chans, total_pnts) )
    
    # paste indexes for the continuous signal generated
    startPasteEp, stopPasteEp = [np.zeros( (2,), dtype = int ) for _ in range(2)];
    
    # initialize first paste
    startPasteEp[0] = 0;
    stopPasteEp[0]  = n_pnts;      # take full first epoch
    
    # loop and get the data for each epoch simultaneously for each channel
    for epochi in range(n_epochs):
        data = epoched_EEG[epochi, :, :] # extract first epoch for all channels (chans x n_pnts)
        
        if epochi == 0:
            
            # --- first epoch use full 1250 points ---
            deoverlaped_cont_EEG[:, startPasteEp[0]:stopPasteEp[0]] = data.copy()
            
            # prepare the second epoch window paste start stop
            startPasteEp[1] = startPasteEp[0] + n_pnts;
            stopPasteEp[1]  = stopPasteEp[0] + validLen;
        
        else:
            
            # take ONLY samples 251:1250
            deoverlaped_cont_EEG[:, startPasteEp[1]:stopPasteEp[1]] = data[:, n_overlap:] ;
    
            # prepare next window (if exists)
            startPasteEp[1] = startPasteEp[1] + validLen;
            stopPasteEp[1]   = stopPasteEp[1] + validLen;
    
    return deoverlaped_cont_EEG
  
  
def compute_DFA_exponent(epoched_EEG, fs, n_scales = None, min_scales = None, max_scales =None):
    
    '''
    Peforms multifrequency (at 5 freq bands) DFA analysis on signal using the Neurodsp library.
    
    INPUTS: epoched data as epochs x channels time points
    NB function calls deoverlap_epochedSignal to deoverlap epoched data and is applied to continuous data
    Filtering is done by Butterworth band pass filters and hilbert extactions of envelope from the analytical signal
    
    fs: sampling frequency in Hz
    n_scales: the number of time scales to be used for calcluation of DFA
    min_scale: the min time scale in seconds
    max_scale: the max time scale in seconds
    
    OUTPUT: fitted DFA_exp for mulitlple frequencies requested from fluctuations at the scales requested
    '''
    
    # get saome parameters out
    n_epochs, n_chans, n_pnts = epoched_EEG.shape
    
    if n_scales is None or min_scales is None or max_scales is None:
        
        # initialise outputs
        n_scales  = 10;
        min_scale = 2; 
        max_scale = 90;
        
    else:
        n_scales  = n_scales;
        min_scale = min_scale; 
        max_scale = max_scale;
    
    # PRE-STEP....DE-OVERLAP EPOCHED DATA INTO A CONTINUOUS SIGNAL------chans x total time points
    flat_epoched_EEG = deoverlap_epochedSignal(epoched_EEG, overlap = 0.2)
    _, total_sample_points = flat_epoched_EEG.shape
    
    # one more check in case the EEG total length is smaller than the requested max scale
    if max_scale*fs > total_sample_points:
        max_scale = total_sample_points/fs
    
    
    # DEFINE MULTI BAND frequencies
    lowF  = [1, 4, 8,  12, 30]
    highF = [4, 8, 12, 30, 45]
    freqBandNames = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    num_Freq = len(freqBandNames)
                
    # MAIN STEP----DFA EXP COMPUTATIONS
    
    # initialise containers
    DFA_exp =  np.zeros((num_Freq, n_chans), dtype=np.float64) 
    flucs = np.zeros( (num_Freq, n_chans, n_scales ) );

    for freqi in range(num_Freq ):
        
        # filter lfp_raw at different frequency bands
        b, a = butter(3, [lowF[freqi]/(fs/2), highF[freqi]/(fs/2)], btype="band")
    
        lfp_filt = filtfilt(b, a, flat_epoched_EEG, axis = -1)
        
        # extract the envelope
        lfp_env = abs( hilbert(lfp_filt, axis = -1) )
        
        # compute DFA
        for channi in range( n_chans ):
            ts, flucs[freqi, channi, :], DFA_exp[freqi, channi]= compute_fluctuations( 
                lfp_env[channi, :], fs, n_scales=n_scales, min_scale=min_scale, max_scale=max_scale)

    print('\n Detrended Fluctuation Analysis of data has been computed')
    
    return DFA_exp 

#%% 2. fEI for different frequency bands

# import functions for filtering and fEI analysis
os.chdir(r'C:\Users\anton\Documents\Python Scripts\Frontiers Manuscript Code')
import bruining_filt_fEI_Util_v1 as BRUN 

def compute_Bruining_fEI(epoched_EEG, fs, w_pnts= None, w_overlap= None):
    
    '''
    Calls three functions 1: deoverlap_epochedSigna,  2:filterFGx and 3. calculateFEI
        Perform Multifrequency fEI computation according to the method of Bruining.
        Gaussian Filtering is applied to the signal according to the method of Cohen
        Signal is depeoched and de overlapped beforE filtering
    
    INPUTS:
        epoched_EEG: data as epochs x chans x time points
        fs: sampling frequency in Hz
        w_npnts: the window to apply the analysis (in samples, default equal to the size of an epoch)
        w_overlap: winodw overlpa to aply for the amplitide normalisation of the fluctuation function
        
    '''
    
    # get the data parameters out
    n_epochs, n_chans, n_pnts = epoched_EEG.shape
    
    if w_pnts is None or w_overlap is None:
        # parameters for the EI
        w_pnts = n_pnts # window points for the DFA procedure = to 5s 
        w_overlap = 0.8; # fractional overlap of the windows to be analysed
    else:
        w_pnts = w_pnts # window points for the DFA procedure = to 5s 
        w_overlap = w_overlap; # fractional overlap of the windows to be analysed
        
        
    # window offset parameter for the for wAMP and nFTs ()
    w_offset = np.floor(w_pnts * (1-w_overlap));
    
    # frequency filtering parameters
    peakFreq = [3, 6, 10, 20, 40 ]  # central frequency of the filter
    fwhm =  [1, 2, 3, 10, 15] # in Hz
    num_Freq = len(peakFreq)   
    
    # calculate Windows for every signal they are different depending on the max signal length
    numWindows = np.zeros( (n_chans,) ); 
    tempSize = n_epochs*n_pnts
    for channi in range( n_chans):
        numWindows[channi] = len(  np.arange(1, tempSize - w_pnts + 2, w_offset) - 1)
    
    # PRE-STEP....DE-OVERLAP EPOCHED DATA INTO A CONTINUOUS SIGNAL------
    flat_epoched_EEG = deoverlap_epochedSignal(epoched_EEG, overlap = 0.2) # data are chans by continuous signal samples
        
    # initiliase outputs   
    fEI   = np.zeros((num_Freq, n_chans))
    
    for freqi in range( num_Freq ):
        lfp_filt, empVals = BRUN.filterFGx(flat_epoched_EEG, fs, peakFreq[freqi], fwhm[freqi], showplot=False) # input must be chans x samples
        lfp_env = abs( hilbert(lfp_filt, axis = -1) )
        
        fEI_val, _, _ = BRUN.calculateFEI(lfp_env.T, w_pnts, w_overlap)  # data dimensions must be num_samples x channels
        fEI[freqi, : ] = fEI_val
     
    print('Excitation Inhibition for Multiple frequency ranges completed')
    return fEI
    


#%% Calculate Power using the Filter above

def get_relativePower(epoched_EEG, fs):
    
    '''
    Get absolute and relative Power (as % of total POwer) via a Gaussian filter from the Entire continuous signal (not epoch mean)
        NB: Calls two functions 1: deoverlap_epochedSignal and 2:filterFGx 
        Gaussian Filtering is applied to the signal according to the method of Cohen
        Signal is depeoched and de overlapped beforE filtering
    
    INPUT: 
        epoched_EEG: data as epochs x chans x time points
        fs: sampling frequency in Hz
    
    '''
    
    # get the data parameters out
    n_epochs, n_chans, n_pnts = epoched_EEG.shape
    
    # PRE-STEP....DE-OVERLAP EPOCHED DATA INTO A CONTINUOUS SIGNAL------
    flat_epoched_EEG = deoverlap_epochedSignal(epoched_EEG, overlap = 0.2) # data are chans x continuous signal samples
    
    # frequency filtering parameters
    peakFreq = [3, 6, 10, 20, 40 ]  # central frequency of the filter
    fwhm =  [1, 2, 3, 10, 15] # in Hz
    num_Freq = len(peakFreq)   
    
    # initiliase outputs        
    lfp_pow, lfp_norm   = [ np.zeros((num_Freq, n_chans)) for _ in range(2) ]
    
    
    for freqi in range(num_Freq ):
        lfp_filt, empVals = BRUN.filterFGx(flat_epoched_EEG, fs, peakFreq[freqi], fwhm[freqi], showplot=False) # input must be chans x samples
        lfp_env = np.abs( hilbert(lfp_filt, axis = -1) )**2 # note that Hilber construct an ONE sided spectra so no need to doulbel for negative frequencies
        
        # get Power 
        lfp_pow[freqi, :]  =  np.mean(lfp_env, axis = -1)  
    
    # compute relative power to total power across bands
    total_power = np.sum(lfp_pow, axis=0)          # sum over all freq bands
    lfp_norm= lfp_pow / total_power  # normalize all bands at once BASD ON THE ABSOLUtE RAW POWER
    lfp_pow  = 10*np.log10(lfp_pow) # overwrite and normalise to dB after total power conversion due negative sign with dB   
        
    print('Relative Power Spectral for the continuous spectrum on has been completed')

    return lfp_pow, lfp_norm
             
    
#%% compute Avalance distributions and kappaSize

def extract_avalanche_distributions(time_series, threshold):
    
    '''
    INPUT: time_series as a continuous data filtered as n_chans, n_pnts
        
    time series is an 1D data for each channel
    
    OUTPUT
    avalance size and durations
    '''
    
    # get the boolean vector
    bool_vec = time_series > threshold

    # Find positive crossings of threshold
    avalanche_starts = np.where( np.diff( np.concatenate( ([0], bool_vec.astype(int)) ) ) == 1)[0]
    
    # Find negative crossings of threshold
    avalanche_stops = np.where( np.diff( np.concatenate((bool_vec.astype(int), [0]))) == -1)[0]

    avalanche_durations = 1 + (avalanche_stops - avalanche_starts)

    avalanche_sizes = np.zeros( (len(avalanche_durations),))

    for i in range(len(avalanche_durations)):
        start = avalanche_starts[i]
        stop  = avalanche_stops[i]

        avalanche_sizes[i] = np.sum(time_series[start:stop+1])

    return avalanche_sizes, avalanche_durations


def compute_avalanche_KappaSize(epoched_EEG, perthres = None, number_bins= None):
    
    '''
    Algoritm adopted from 
    Shew WL, Yang H, Petermann T, Roy R, Plenz D. 
    Neuronal avalanches imply maximum dynamic range in cortical networks at criticality.
    J Neurosci. 2009 Dec 9;29(49):15595-600. doi: 10.1523/JNEUROSCI.3864-09.2009. PMID: 20007483; PMCID: PMC3862241.
    
    INPUTS:
    epoched_EEG as n_epochs, n:chans, n_pnts: 
    NB it will call function 'deoverlap_epochedSignal' to linearise signal to chans x total time points      
    
    avalanche_distribution: this is either the avalanche_size or the duration that will be used to compare cdf distributions 
    NB it is calculated by calling fucntion 'extract_avalanche_distributions'
    
    perthres: fractional threshold for calculation of avalances: it will mulitlply the max value of timeseries to give the threshold: Defaults at 0.05
    
    number_bins: number_bins for the comparison of the reference(expected) and empiritcal cdfs
    
    OUTPUTS:
    kappaSize: the deviation of the empirical distribution from the powerlaw expected reference distribution
    
    '''
    # get the data parameters out
    n_epochs, n_chans, n_pnts = epoched_EEG.shape
    
    # check inputs
    if  perthres is None or number_bins is None:
        perthres= 0.05
        number_bins = 10
    else:
        perthres= perthres
        number_bins = number_bins
        
        
    # PRE-STEP....DE-OVERLAP EPOCHED DATA INTO A CONTINUOUS SIGNAL------chans x total time points
    flat_epoched_EEG = deoverlap_epochedSignal(epoched_EEG, overlap = 0.2)
    n_chans, total_sample_points = flat_epoched_EEG.shape
    
    # initialise output
    kappaSize = np.zeros( (n_epochs, n_chans ))
    mean_aval_size, mean_aval_durs = [ np.zeros( (n_epochs, n_chans ) ) for _ in range(2) ]
    
    for ep in range(n_epochs):
    
        # loop though channels calculate avalances on raw data
        for chani in range(n_chans):
            
            # grab some daya for a single electrode first
            time_series = epoched_EEG[ep, chani, :].copy()
            threshold   = perthres*np.max(time_series)
            
            # compute avalance sizes and durations
            aval_sizes, aval_durs = extract_avalanche_distributions(time_series, threshold)
            
            # take the mean of the sizes and durations
            mean_aval_size[ep, chani] = np.nanmean(aval_sizes)
            mean_aval_durs[ep, chani] = np.nanmean(aval_durs)
            
            # choose here to use aval sizes or durations
            aval_sizes = aval_sizes
            
            # define min and max Aval size based on 5th and 05th percentile
            if len(aval_sizes) < 3:
                kappaSize[ep, chani] = np.nan
                continue
            else:
                min_AvalSize = np.percentile(aval_sizes, 5 )
                max_AvalSize = np.percentile(aval_sizes, 95)
            
            # use aval_sizes or duration for kappa calculation
            avalanche_distribution = aval_sizes[ (aval_sizes >= min_AvalSize) & (aval_sizes <= max_AvalSize) ]
        
            number_avalanches = len(avalanche_distribution)
        
            avalanche_bins = 10 ** np.linspace( np.log10(min_AvalSize), np.log10(max_AvalSize), number_bins )
        
            reference_cdf = np.zeros( (number_bins, ))
            empirical_cdf = np.zeros( (number_bins, ))
        
            for i in range(number_bins):
        
                reference_cdf[i] = ( (1 - (min_AvalSize/max_AvalSize)**0.5)**-1  * (1 - (min_AvalSize/avalanche_bins[i])**0.5) )
                empirical_cdf[i] = np.count_nonzero( avalanche_distribution < avalanche_bins[i] )
        
            
            empirical_cdf = empirical_cdf / number_avalanches
            kappaSize[ep, chani] = 1 + np.sum(reference_cdf - empirical_cdf)/number_bins
            
    print('Avalance kappaSize for the continuous signal has been completed')

    return mean_aval_size, mean_aval_durs, kappaSize



