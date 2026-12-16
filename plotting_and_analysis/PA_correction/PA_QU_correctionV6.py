#
# Date:  6/06/2025
# Author: Ryan Craft
#



# New with Version 6
"""
We identified that stokes V also has some characteristic offpulse spectrum,
which we remove from the data when writing out to V. This involves an update to
PA_correction_methods.py, into PA_correction_methodsV1.py so that V5 still works.
"""

"""
Purpose:
Takes in a singe subintegration or T-scrunched fits file and 
attempts to correct for Q/U deviation from a constant value for all frequencies.
Assumes that the expectation of a PA is to be constant when corrected for RM and other effects.

Depends on:
GLEAM-X Dynspec Tools 
at https://github.com/GLEAM-X/dynspec_tools/blob/main/src/dynspec_tools/pa_uncertainties.py

See other imports down below for package usage.

This version of the code is modified from leakage_correction_PA_screen.py.
Its job is to loop over all single pulses in a directory and correct the PA based on the notion
that the uncalibrated PA will approximate at quadratic.

Not sure of the validity of this in bands other than Band 3 uGMRT data. Almost certainly 
not valid for other instrumentation.

feed this python script a T scrunched version fits of the single pulse fits files in a folder and it will 
correct the PA of the individual single pulses in that same folder.

If you dont have a T scrunched version of you archives, then use psradd -o <output filename> -T <filenames>.

File structure should be:

    Folder;
        <T-scrunched archive>.<extension>
        <pulse 1>.fits
        ...
        <pulse N>.fits

"""

import numpy as np
import argparse
from tqdm import tqdm
from astropy.io import fits
from pa_uncertainties import precalc_pa_unc
from pa_uncertainties import pa_uncertainty
from PA_correction_methodsV1 import *  # moved functions to this python file.
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import multiprocessing
from functools import partial


def main():

    # parse flags
    # Current flags:
    # -C <int> shift bins by number of integers to the right (later) in phase
    # -help: displays flags and terminates program before running anything

    parser = argparse.ArgumentParser(description="""Script for correcting uGMRT stokes U&V data which has not 
                                     been calibrated.""")

    parser.add_argument('-C', type=int, help="Rotate profiles in data by integer number of phase bins.")
    parser.add_argument('input_file', type=str, help="location of the t-scrunched fits file to scan, local directory \
                        also contains the single pulse fits it consists of.")
    args = parser.parse_args()

    if args.C == None:
        shift=None
        pass
    elif args.C != None:
        shift = int(args.C)
        print("\n Preprocessing by shifting phase by " + str(shift) + " phase bins to the right.\n")


    # reference values for fitting:
    w2_ref = 0.4
    N_channels = 2048 # data specific value !!!
    channel_array = np.linspace(0,N_channels, N_channels)
    freq_array = (N_channels - channel_array)*(200.0/N_channels) + 300.0 # band 3 specific value!!!!!


    # take argument to mean the T-scrunched fits, all single pulse fits in the same dir.
    pathtofits = args.input_file
    directory = pathtofits.rsplit("/", 1)[0] # is where the single pulse fits should be stored
    print("directory: ", directory)
    print("psrshell file: ", pathtofits)

    # extract stokes parameters from the fits file
    hdul = fits.open(pathtofits)
    subinttable = hdul['SUBINT'].data
    data = subinttable[0][-1:]

    offsets = hdul['SUBINT'].data['DAT_OFFS']
    scale = hdul['SUBINT'].data['DAT_SCL']
    hdul.close()
    # we have extracted the useful data, no need to hold this in memory any longer than we need to.

    # also they store it flattened for each IQUV, but you can reshape it to be the same shape as the stokes storage arrays with the following reshape
    offsets = np.reshape(offsets, (4,2048))
    scale = np.reshape(scale, (4,2048)) 

    I = data[0][0,:]
    Q = data[0][1,:]
    Q = Q.astype(float)
    U = data[0][2,:]
    U = U.astype(float)
    V = data[0][3,:]
    N_phasebins = np.shape(Q)[1]    


    # rescale and offset the arrays
    # every frequency channels is weighted the same so go by phase bin
    
    for i in range(0,N_phasebins):
        I[:,i] = I[:,i]*scale[0,:] + offsets[0,:]
        Q[:,i] = Q[:,i]*scale[1,:] + offsets[1,:]
        U[:,i] = U[:,i]*scale[2,:] + offsets[2,:]
        V[:,i] = V[:,i]*scale[3,:] + offsets[3,:]


    if args.C != None:
        I = rotate_phase(I, shift)
        Q = rotate_phase(Q, shift)
        U = rotate_phase(U, shift)
        V = rotate_phase(V, shift)
    else:
        pass


### Section runs through the integrated file and performs correction and modelling
    # assess for zeros and replace with np.nan for removal later, important for fitting with minimize
    # all 0,0 values are the result of frequency channel or subintegration zapping which has already been performed
    
    I_clean, Q_clean, U_clean, V_clean, freq_array  = clean_flagged(N_channels, freq_array, I, Q, U, V)
    #remove baseline
    # compute off pulse spectral noise profile for each phase bin
    # and subtract this characteristis noise from all phase bins
    # normalise to L

    I_clean, Q_clean, U_clean, V_clean = remove_baseline(I_clean, Q_clean, U_clean, V_clean)

    LHS_offpulse_index, index = offpulse_detect2(I_clean)
    Q_clean, U_clean, V_clean = offpulse_spectral_noise(Q_clean, U_clean, V_clean, LHS_offpulse_index)

    
    # compute L
    Q_Fscrunched = np.sum(Q_clean, axis=0)/(np.shape(Q_clean)[0])
    U_Fscrunched = np.sum(U_clean, axis=0)/(np.shape(U_clean)[0])
    L_Fscrunched = np.sqrt(Q_Fscrunched**2 + U_Fscrunched**2)
    Q_clean, U_clean, Q_uncerts, U_uncerts = QU_normtoL_uncertainty(Q_clean, U_clean, LHS_offpulse_index)


    print(Q_uncerts)

    print("Q_uncert shape: ", np.shape(Q_uncerts))

    # ask for manual input of phase bin where OPM changes, I dont like this but its the fastest
    # way to implement this for now

    I_Fscrunched = np.sum(I_clean, axis=0)/(np.shape(I_clean)[0])

    plt.plot(I_Fscrunched)
    plt.plot(L_Fscrunched)
    plt.show()

    middle = int(input("Enter phase bin dividing the two peaks of the double peaked profile stokes L, then close plot: "))
    #print("\nMiddle index: ", middle)


    ## Calculate the model paramaters for each phase bin
    param_array = parameter_fitting(freq_array, LHS_offpulse_index,
    index, Q_clean, U_clean, Q_uncerts, U_uncerts, w2_ref)
    freq_array_clean = freq_array
    

    """
    The QU and PA have been produced and can now be applied to the single pulses contained in the /fits subdir
    """
    freq_array = (N_channels - channel_array)*(200.0/N_channels) + 300.0
    param_average_list = []
    #print(index)

    ## identify lhs OPM parameters and average them

    for i in range(LHS_offpulse_index, middle):
        param_average_list.append(param_array[i].x)
    param_ave_array = np.array(param_average_list)

    param_ave_array = reject_outliers(param_ave_array, 1)
    ave_params = np.sum(param_ave_array,axis=0)/len(param_ave_array)    

    #### perform phase scrunching for some number of phase bins on pulse and compare the fit to the raw data
    
    phase_start = LHS_offpulse_index
    phase_stop = LHS_offpulse_index + middle - LHS_offpulse_index
    #print(LHS_offpulse_index)
    
    plt.plot(I_Fscrunched)
    plt.plot(L_Fscrunched)
    plt.axvline(x=phase_start, color='r', linestyle='--')
    plt.axvline(x=phase_stop, color='r', linestyle='--')
    plt.show()


    Q_sample = Q_clean[:,phase_start: phase_stop]
    Q_samp_len = np.shape(Q_sample)[1]
    U_sample = U_clean[:,phase_start: phase_stop]
    U_samp_len = np.shape(U_sample)[1]

    bin_plot = int((phase_start + phase_stop)/2)


    Q_data = Q_clean[:,bin_plot]#np.sum(Q_sample, axis=1)/(Q_samp_len)
    U_data = U_clean[:,bin_plot]#np.sum(U_sample, axis=1)/(U_samp_len)


    w2 = freq_to_wavelengthsquared(freq_array_clean)
    w2_model = np.linspace(0.35,0.95,1024)

    adj_const = 0#np.deg2rad(140)

    Q_fit = Q_model(w2_model, ave_params[0], ave_params[1], ave_params[2] + adj_const , w2_ref=w2_ref)
    U_fit = U_model(w2_model, ave_params[0], ave_params[1], ave_params[2] + adj_const, w2_ref=w2_ref)

    PA_fit = 0.5*np.atan2(U_fit,Q_fit)
    PA_fit_deg = np.rad2deg(PA_fit)
    

    PA_data = 0.5*np.atan2(U_data,Q_data)
    PA_data_deg = np.rad2deg(PA_data)

    print("mean PA_data_deg: ", np.mean(PA_data_deg))
    print(np.rad2deg(ave_params[0]) % 360)

    L = np.sqrt(Q_clean**2 + U_clean**2)


    # compute L_true:

    PA_uncert = pa_uncertainty(L)


    fig = plt.figure(figsize=(5,8))
    gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.0)
    #fig.suptitle("Squared Wavelength vs Q, U and PA")


   
    ax = fig.add_subplot(gs[0,0])
    ax.errorbar(w2,PA_data_deg, yerr= PA_uncert[:,bin_plot],label=" PA Data", color="black",linestyle="none", marker='.', 
                markersize=0.75, elinewidth=0.25)
    ax.plot(w2_model, PA_fit_deg, label="Fit", color="red")
    ax.set_xticklabels([])
    ax.set_ylabel("Ψ (degrees)")
    
    ax1 = fig.add_subplot(gs[1,0])
    ax1.errorbar(w2, Q_data, yerr=Q_uncerts, color="black", label="Q Data", linestyle="none", marker='.', elinewidth=0.25, 
                 markersize=0.75, ecolor="blue", errorevery=5)
    ax1.plot(w2_model, Q_fit, color="red")
    ax1.set_xticklabels([])
    ax1.set_ylabel("Stokes Q/L")

    ax2 = fig.add_subplot(gs[2,0])
    ax2.errorbar(w2, U_data, yerr=U_uncerts, color="black", label="U Data", linestyle="none", marker='.', elinewidth=0.25, 
                 markersize=0.75, ecolor="blue", errorevery=5)
    ax2.plot(w2_model, U_fit, color="red")
    ax2.set_ylabel("Stokes U/L")
    ax2.set_xlabel("Squared Wavelength ($m^{2}$)")
    plt.savefig("PA_fit_plot.png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()
    


    """
    files_list = fits_dir_read(directory, "fits")

    if __name__ == '__main__':

        func = partial(correct_single_pulse, directory=directory, LHS_offpulse_index=LHS_offpulse_index, param_array=ave_params, 
                       freq_array=freq_array, index=index, shift=shift)
        
        with multiprocessing.Pool() as pool:
            with tqdm(total=len(files_list)) as pbar:
                for result in pool.imap_unordered(func, files_list):
                    pbar.update()
        
    """

if __name__ == "__main__":
    main()
