"""
Auth: Ryan Craft
Date: Sept 9th 2025

Use:
For performing flux weighted average phase calculation and inter-sub band offset calculation.
Uses frequentist statistics to assess uncertainty in the weighted means and phase offsets.

Must be conducted for individual scans as phase alignment varies from scan to scan.

Input:
 
    1. folder name containing 8 fits files. 4 subbands matching subbands of two different modes.

Planning:

 1. take a folder with 4, 50 MHz sub-bands in it of modes A and B (8 files total)
 2. perform cross correlation lag analysis
 3. append the center frequencies and phase offsets between modes to a csv (append so we can do this for multiple scans)

 

"""

import numpy as np
import argparse
from astropy.io import fits
import os
import pandas as pd
import matplotlib.pyplot as plt
import scipy as sp
import matplotlib.gridspec as gridspec

def fits_dir_read(directory, extension):
    try:
        files_list = []
        for i in os.listdir(directory):
            if i.endswith("." + extension):
                files_list.append(i)
                #print(i)

    except FileNotFoundError as p:
        print("\n !! Something went wrong when collecting names of fits files in:\n", directory, "\n")
        print(p)

    return files_list

def rotate_phase(data, shift):
    shifted_data = np.roll(data, shift, axis=1)
    shifted_data[0,0:shift] = 0.0
    return shifted_data


def find_uncertainty(corr_array, lags_array, max_lag):

    offpulse_corr = corr_array[0:100]
    std_temp = np.std(offpulse_corr)
    std_under_max = max(corr_array) - std_temp

    under = std_under_max - 0.0005*std_under_max
    over = std_under_max + 0.0005*std_under_max

    x = np.linspace(-360,360,20000)
    xp = lags_array
    fp = corr_array
    interp_corr = np.interp(x,xp,fp)

    search_result = np.where((interp_corr > under) & (interp_corr <= over))

    lag_min = x[search_result[0][0]]
    lag_max = x[search_result[0][-1]]

    
    uncertneg = np.sqrt((lag_min - max_lag)**2)
    uncertpos = np.sqrt((lag_max - max_lag)**2)

    return uncertneg, uncertpos


def main():

    

    ### Take a folder with 4 subbands and rotate them if needed (in case of wrapping phase)
    parser = argparse.ArgumentParser(description="""Script for determining the mean phase separation of two different drift modes over 4 frequency
                                     sub-bands.""")

    parser.add_argument('-C', type=int, help="Rotate profiles in data by integer number of phase bins.")
    parser.add_argument('input_file', type=str, help="directory name containing the subbanded profiles")
    args = parser.parse_args()

    if args.C == None:
        shift=None
        pass
    elif args.C != None:
        shift = int(args.C)
        print("\n Preprocessing by shifting phase by " + str(shift) + " phase bins to the right.\n")


    # parse folder name and read file names inside it
    directory = args.input_file
    extension = "T"

    # get file locations in the target directory

    print(directory)

    files_list = fits_dir_read(directory, extension)
    files_df = pd.DataFrame(files_list)

    print(files_df)

    files_df = files_df.sort_values(by=0)
    print(files_df)
    



    # Set up pairs of mode A and B in same subband
    
    offset_array = np.zeros((4,4), dtype=float)

    """
    offset array contains

    | frequency mean | offset | offset uncert + | offset uncert -|
    | - - - - 
    | - - - - 
    | - - - -
    | - - - - 
    | - - - - 
    ...
    """

    fig = plt.figure(figsize=(16,12))
    #fig.suptitle("Mode A and B stokes I profiles vs frequency, " \
    gs = gridspec.GridSpec(4, 2, figure=fig, wspace=0.25, hspace=0.1)

    phases = np.linspace(0,360,1024)

    axes = []
    axes1 = []

    for k in range(0,4):

       

        hdulA = fits.open(directory+files_df.iloc[k,0])
        hdulB = fits.open(directory+files_df.iloc[k+4,0])
        
        #print(hdulA[0].header)

        subinttableA = hdulA['SUBINT'].data
        dataA = subinttableA[0][-1:]
        subinttableB = hdulB['SUBINT'].data
        dataB = subinttableB[0][-1:]

        offsetsA = hdulA['SUBINT'].data['DAT_OFFS']
        scaleA = hdulA['SUBINT'].data['DAT_SCL']
        offsetsB = hdulB['SUBINT'].data['DAT_OFFS']
        scaleB = hdulB['SUBINT'].data['DAT_SCL']

        hdulA.close()
        hdulB.close()

        #print(subinttableA)
        N_channels = 512
        channel_array = np.linspace(0,N_channels, N_channels)
        offsetsA = np.reshape(offsetsA, (4,512))
        scaleA = np.reshape(scaleA, (4,512)) 

        offsetsB = np.reshape(offsetsB, (4,512))
        scaleB = np.reshape(scaleB, (4,512))

        I_A = dataA[0][0,:]
        I_B = dataB[0][0,:]

        N_phasebins = np.shape(I_A)[1]

        for i in range(0,N_phasebins):
            I_A[:,i] = I_A[:,i]*scaleA[0,:] + offsetsA[0,:]
            I_B[:,i] = I_B[:,i]*scaleB[0,:] + offsetsB[0,:]

        if args.C != None:
            I_A = rotate_phase(I_A, shift)
            I_B = rotate_phase(I_B, shift)

        # now F scrunch and phase scrunch
        I_A_Fscrunched = np.sum(I_A, axis=0)/(np.shape(I_A)[1])
        I_B_Fscrunched = np.sum(I_B, axis=0)/(np.shape(I_B)[1])

        I_A_Pscrunched = np.sum(I_A, axis=1)/(np.shape(I_A)[0])
        #I_B_Pscrunched = np.sum(I_B, axis=1)/(np.shape(I_B)[0])


        # normalise I_A and I_B to max of either
        max_B = np.max(I_B_Fscrunched)
        max_A = np.max(I_A_Fscrunched)
        I_A_Fscrunched = I_A_Fscrunched/max_A
        I_B_Fscrunched = I_B_Fscrunched/max_B


        start = 300 + 50*(4-k)
        end   = start - 50

        # channel frequencies (centered within band)
        freq_array = np.linspace(start, end, N_channels, endpoint=False) + (50/N_channels)/2

        #print(freq_array)
        freq_array_clean = freq_array[I_A_Pscrunched != 0]
        #print(freq_array[freq_array_clean])

        offset_array[k,0] = np.mean(freq_array_clean)

        # calculate cross corerlation phase lags
        corr_array = np.zeros((2047), dtype=float)
        lags_array = np.zeros((2047), dtype=float)

        corr_array = sp.signal.correlate(I_A_Fscrunched, I_B_Fscrunched)
        lags_array = sp.signal.correlation_lags(len(I_A_Fscrunched), len(I_B_Fscrunched))*(360/len(I_A_Fscrunched))

        max_corr = np.argmax(corr_array)
        max_lag = lags_array[max_corr]

        offset_array[k,1] = max_lag


        #################### PLOTTING ZONE

        # F scrunched modes A and B

        if k == 0:
            ax = fig.add_subplot(gs[k, 0])
            ax1 = fig.add_subplot(gs[k, 1])
            ax.text(220,0.8, s=str("{:.2f}".format(offset_array[k,0])) + " MHz")
            ax1.axvline(max_lag,label="Maximum correlation", linestyle="dotted")

            

            fig.text(0.08, 0.4, s="Flux Density (arbitrary units)", rotation=90, fontsize=14)
            fig.text(0.52, 0.45, "Correlation", rotation=90, fontsize=14)
            

        else:
            ax = fig.add_subplot(gs[k, 0], sharex=axes[0], sharey = axes[0])
            ax1 = fig.add_subplot(gs[k, 1], sharex=axes1[0], sharey = axes1[0])
            ax.text(220,0.8, s=str("{:.2f}".format(offset_array[k,0])) + " MHz")
            ax1.axvline(max_lag, label="Maximum correlation", linestyle="dotted")

        axes.append(ax)
        axes1.append(ax1)

        # Left column plot
        ax.plot(phases, I_A_Fscrunched, label="Mode A Total Intensity", color="red", linestyle=":")
        ax.plot(phases, I_B_Fscrunched, label="Mode B Total Intensity", color="blue", linestyle="-")
        
        if k == 0:
            ax.legend()

        if k < 3:

            ax.tick_params(labelbottom=False)   # hide x tick labels for plots other that the bottom one
            ax1.tick_params(labelbottom=False)


        # Right column plot

        ax1.plot(lags_array, corr_array, color="black", label="Cross correlation")
        offset_array[k,2], offset_array[k,3] = find_uncertainty(corr_array, lags_array, max_lag)

        if k ==0:
            ax1.legend()

        ax1.grid(True, 'both')


    axes[0].set_xlim(200, 310)
    axes[0].set_ylim(0, 1.2)
    #axes[3].set_xlabel("Rotation Phase (deg)")
    #axes[0].set_ylabel("Flux Density (arbitrary units)")

    axes1[0].set_xlim(-40, 40)
    axes1[0].set_ylim(-0.2, 60)
    #axes1[3].set_xlabel("Phase offset (deg)")
    #axes1[0].set_ylabel("Correlation")

    ax.set_xlabel("Rotation Phase (deg)", fontsize=14)
    ax1.set_xlabel("Phase offset (deg)", fontsize=14)

    
    #print([offset_array[:,2], offset_array[:,3]])
    #plt.show()
    plt.savefig(directory + "/crosscorr_offset.png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()    

    outputtxt = directory + "/output.txt"
    with open(outputtxt, "w") as f:
            np.savetxt(f, offset_array, fmt="%.3f", delimiter=",")

    print(offset_array)



if __name__ == "__main__":
    main()
