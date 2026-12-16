"""
Auth: Ryan Craft
Date: Sept 9th 2025

Use:
We apply a savitsky-golay filter on the 

Input:
 
    1. folder name containing 8 fits files. 4 subbands matching subbands of two different modes.

Planning:

1. take a folder with 4, 50 MHz sub-bands in it of modes A and B (8 files total)
2. make savgol filter on the profiles in each subband
3. identify the FWHM edges of each mode in each subband
4. plot the FWHM edges vs frequency for each mode   
5. plot the FWHM widths vs frequency for each mode
6. track the centre of the FWHM vs frequency for each mode
7. also perform bootstrapping on for central values


"""
from tqdm import tqdm
import numpy as np
import argparse
from astropy.io import fits
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import scipy.signal as sig
from PA_correction_methodsV1 import offpulse_detect2

def fits_dir_read(directory, extension):
    try:
        files_list = []
        for i in os.listdir(directory):
            if i.endswith("." + extension):
                files_list.append(i)
                

    except FileNotFoundError as p:
        print("\n !! Something went wrong when collecting names of fits files in:\n", directory, "\n")
        print(p)

    return files_list

def rotate_phase(data, shift):
    shifted_data = np.roll(data, shift, axis=1)
    shifted_data[0,0:shift] = 0.0
    return shifted_data


def main():    

    ### Take a folder with 4 subbands and rotate them if needed (in case of wrapping phase)
    parser = argparse.ArgumentParser(description="""Script for determining the mean phase separation of two different drift modes over 4 frequency
                                     sub-bands.""")

    parser.add_argument('-C', type=int, help="Rotate profiles in data by integer number of phase bins.")
    parser.add_argument('input_file', type=str, help="directory name containing the subbanded profiles")
    parser.add_argument('-w', type=float, default=0.5, help="set % width to test as a float between 0 and 1. Default is 0.5 (FWHM).")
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
    
    center_freq = []
    sidesA = np.zeros((4,2), dtype=float)
    sidesB = np.zeros((4,2), dtype=float)

    A_med_uncert = []
    B_med_uncert = []

    A_med = []
    B_med = []

    A_widths = []
    B_widths = []

    A_widths_uncert = []
    B_widths_uncert = []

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

        I_A_Fscrunched = np.sum(I_A, axis=0)/(np.shape(I_A)[1])
        I_B_Fscrunched = np.sum(I_B, axis=0)/(np.shape(I_B)[1])

        I_A_Pscrunched = np.sum(I_A, axis=1)/(np.shape(I_A)[0])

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
        center_freq.append(np.mean(freq_array_clean))

        x = np.linspace(0,1024,1024)


        FWHM_A = sig.peak_widths(I_A_Fscrunched, [np.argmax(I_A_Fscrunched)], rel_height=args.w)
        FWHM_B = sig.peak_widths(I_B_Fscrunched, [np.argmax(I_B_Fscrunched)], rel_height=args.w)

        sidesA[k,0] = FWHM_A[2][0]* (360/1024)
        sidesA[k,1] = FWHM_A[3][0]* (360/1024)

        sidesB[k,0] = FWHM_B[2][0]* (360/1024)
        sidesB[k,1] = FWHM_B[3][0]* (360/1024)

        A_med.append((sidesA[k,1] + sidesA[k,0])/2)
        B_med.append((sidesB[k,1] + sidesB[k,0])/2)

        A_widths.append((sidesA[k,1] - sidesA[k,0])* (360/1024))
        B_widths.append((sidesB[k,1] - sidesB[k,0])* (360/1024))

        #compute a bootstrap for the centre position
        iterations = 1000
        A_std = np.std(I_A_Fscrunched[0:100])
        B_std = np.std(I_B_Fscrunched[0:100])

        A_med_temp = []
        B_med_temp = []

        A_widths_temp = []
        B_widths_temp = []

        print(A_std)

        for j in range(0, iterations):
            I_A_temp = I_A_Fscrunched + np.random.normal(0,3*A_std, len(I_A_Fscrunched))
            I_B_temp = I_B_Fscrunched + np.random.normal(0,3*B_std, len(I_B_Fscrunched))

            FWHM_A = sig.peak_widths(I_A_temp, [np.argmax(I_A_temp)], rel_height=args.w)
            FWHM_B = sig.peak_widths(I_B_temp, [np.argmax(I_B_temp)], rel_height=args.w)

            sidesA1 = FWHM_A[2][0]* (360/1024)
            sidesA2 = FWHM_A[3][0]* (360/1024)

            sidesB1 = FWHM_B[2][0]* (360/1024)
            sidesB2 = FWHM_B[3][0]* (360/1024)

            A_med_temp.append((sidesA2 + sidesA1)/2)
            B_med_temp.append((sidesB2 + sidesB1)/2)

            A_widths_temp.append((sidesA1 - sidesA2)* (360/1024))
            B_widths_temp.append((sidesB1 - sidesB2)* (360/1024))


        #print(A_med_temp)

        A_med_uncert.append(np.std(A_med_temp))
        B_med_uncert.append(np.std(B_med_temp))

        A_widths_uncert.append(np.std(A_widths_temp))
        B_widths_uncert.append(np.std(B_widths_temp))

    fig = plt.figure(figsize=(5.5,8))
    gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.0, right=0.9, top=0.916)
   
    ax = fig.add_subplot(gs[0,0])
       
    ax.errorbar(center_freq, A_med, yerr=A_med_uncert, marker='^', label=f"Mode A $W_{{{int(100 - (args.w * 100))}}}$ Centre", color='darkorange', linestyle='dotted', elinewidth=1.2, capsize=1.4)
    ax.errorbar(center_freq, B_med, yerr=B_med_uncert, marker='x', label=f"Mode B $W_{{{int(100 - (args.w * 100))}}}$ Centre", color='darkblue', linestyle='dashed', elinewidth=1.2, capsize=1.4)
    ax.set_ylabel("Rotation Phase (degrees)")
    ax.set_xticklabels([])
    
    plt.grid(True)

    ax1 = fig.add_subplot(gs[1,0])
    uncert_diff = np.sqrt(np.array(A_med_uncert)**2 + np.array(B_med_uncert)**2)
    ax1.errorbar(center_freq, np.array(A_med)-np.array(B_med), yerr=uncert_diff, color='black', marker='o', \
                 linestyle=':', label=f"Mode A - Mode B $W_{{{int(100 - (args.w * 100))}}}$ Centre")
    ax1.set_xlim(300,500)
    ax1.set_xticklabels([])
    ax1.set_ylabel("Rotation Phase (degrees)")
    ax1.legend()
    plt.grid(True)
    
    ax2 = fig.add_subplot(gs[2,0])

    ax2.errorbar(center_freq, A_widths, yerr=A_widths_uncert, marker='^', label=f"Mode A $W_{{{int(100 - (args.w * 100))}}}$", color='black', linestyle='dotted', elinewidth=1.2, capsize=1.4)
    ax2.errorbar(center_freq, B_widths, yerr=B_widths_uncert, marker='x', label=f"Mode B $W_{{{int(100 - (args.w * 100))}}}$", color='black', linestyle='dashed', elinewidth=1.2, capsize=1.4)
    ax2.set_ylabel(f"$W_{{{int(100 - (args.w * 100))}}}$ (degrees)")

    ax.set_xlim(300,500)
    ax2.set_xlim(300,500)
    ax.minorticks_on()
    ax.legend()
    ax2.minorticks_on()
    ax2.set_xlabel("Frequency (MHz)")

    ax2.legend()
    plt.grid(True)
    plt.savefig(f"W{int(100 - (args.w * 100))}_track.png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()

    
    


if __name__ == "__main__":
    main()
