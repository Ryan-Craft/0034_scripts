"""
Auth: Ryan Craft
Date: Sept 9th 2025

Use:
To plot the pulse profile and its T and F scrunched polarisation angle together


input:
An F scrunched psrfits archive in stokes parameters (only 1 frequency channel)


plan:
 - take F scrunched pulse profile and make plot of stokes I L and PA
 - F-scrunching does not necessarily need to have been done
"""

from turtle import st

import numpy as np
import argparse
from astropy.io import fits
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PA_correction_methodsV1 import *
from pa_uncertainties import precalc_pa_unc
from pa_uncertainties import pa_uncertainty

def rotate_phase(data, shift):

    shifted_data = np.roll(data, shift, axis=1)
    #shifted_data[0,shift:shift-1] = 0.0
    return shifted_data

def main():

    precalc_pa_unc()

    ### Take a folder with 4 subbands and rotate them if needed (in case of wrapping phase)
    parser = argparse.ArgumentParser(description="""Script for determining the mean phase separation of two different drift modes over 4 frequency
                                     sub-bands.""")

    parser.add_argument('input_file', type=str, help="directory name containing the subbanded profiles", nargs='+')
    args = parser.parse_args()

    iterator = 0

    fig = plt.figure(figsize=(10,5))
    gs = gridspec.GridSpec(2, 4, figure=fig, wspace=0.01, hspace=0, height_ratios=[3,1])

    for fname in args.input_file:
        print(fname)


        # parse folder name and read file names inside it
        filename = fname

        hdul = fits.open(filename)
        subinttable = hdul['SUBINT'].data
        data = subinttable[0][-1:]

        offsets = hdul['SUBINT'].data['DAT_OFFS']
        scale = hdul['SUBINT'].data['DAT_SCL']
        print(np.shape(offsets)[1])
        nchan = int(np.shape(offsets)[1]/4)
        hdul.close()
        
        # we have extracted the useful data, no need to hold this in memory any longer than we need to.
        # also they store it flattened for each IQUV, but you can reshape it to be the same shape as the stokes storage arrays with the following reshape
        offsets = np.reshape(offsets, (4,nchan))
        scale = np.reshape(scale, (4,nchan)) 

        I = data[0][0,:]
        I = I.astype(float)
        Q = data[0][1,:]
        Q = Q.astype(float)
        U = data[0][2,:]
        U = U.astype(float)
        V = data[0][3,:]
        V = V.astype(float)
        N_phasebins = np.shape(I)[1]    


        # rescale and offset the arrays
        # every frequency channels is weighted the same so go by phase bin
        
        for i in range(0,N_phasebins):
            I[:,i] = I[:,i]*scale[0,:] + offsets[0,:]
            Q[:,i] = Q[:,i]*scale[1,:] + offsets[1,:]
            U[:,i] = U[:,i]*scale[2,:] + offsets[2,:]
            V[:,i] = V[:,i]*scale[3,:] + offsets[3,:]

        N_channels = np.shape(I)[0]
        channel_array = np.linspace(0,N_channels, N_channels)
        freq_array = (N_channels - channel_array)*(200.0/N_channels) + 300.0 # band 3 specific value!!!!!
        
        I_clean, Q_clean, U_clean, V_clean, freq_array  = clean_flagged(N_channels, freq_array, I, Q, U, V)

        I_Fscr = np.sum(I_clean, axis=0)/np.shape(I)[0]
        Q_Fscr = np.sum(Q_clean, axis=0)/np.shape(Q)[0]
        U_Fscr = np.sum(U_clean, axis=0)/np.shape(U)[0]
        V_Fscr = np.sum(V_clean, axis=0)/np.shape(V)[0]
        PA_Fscr = 0.5*np.arctan2(U_Fscr, Q_Fscr)*(180.0/np.pi)
        L_Fscr = np.sqrt(Q_Fscr**2 + U_Fscr**2)

        nchan = np.shape(I)[0]
        print("nchan: ", nchan)
        print("# PA generated: ", len(PA_Fscr))



        LHS_offpulse_index, index = offpulse_detect2(I_clean)

        # SNR screening based on Lorimer and Kramer 2005
        L_true = np.copy(L_Fscr)
        I_std = np.std(abs(I_Fscr[0:LHS_offpulse_index]))
        PA_uncert = np.empty(len(L_true))
        
        
        for k in range(0, len(L_Fscr)):
            if L_Fscr[k]/I_std >= 1.57:
                L_true[k] = I_std*np.sqrt((L_Fscr[k]/I_std)**2 -1)
                PA_uncert[k] = 28.65 * (I_std/L_true[k])

            else:
                L_true[k] = L_Fscr[k]
                PA_uncert[k] = np.nan
                PA_Fscr[k] = np.nan

        PA_uncert = pa_uncertainty(L_true) * 180/np.pi

        
        lhs = 360/1024 * LHS_offpulse_index 
        rhs = 360/1024* (LHS_offpulse_index + 2*index)

        phase = np.linspace(0,360,1024)

        #normalise I_Fscr and L_Fscr for easy viewing
        I_Fscr_norm = I_Fscr/np.max(I_Fscr)

        ratio = np.max(I_Fscr_norm)/np.max(I_Fscr)

        L_Fscr = L_Fscr*ratio
        V_Fscr = V_Fscr*ratio

         
        row = (iterator // 4)
        col = (iterator % 4)

        ax1 = fig.add_subplot(gs[0,iterator])
        ax2 = fig.add_subplot(gs[1,iterator])

        ax1.plot(phase, I_Fscr_norm, color='black', label='Stokes I')
        ax1.plot(phase, L_Fscr, color='red', label='Stokes L')
        ax1.plot(phase, V_Fscr, color='blue', label='Stokes V')
        
        ax1.set_xlim(lhs-10,rhs+10)
        ax1.set_ylim(-0.30, 1.1)
        ax1.set_xticklabels([])
            
        ax2.errorbar(phase, PA_Fscr, yerr=PA_uncert, markersize=0.75, color='black', label='PA', linestyle='None', elinewidth=0.5)
        ax2.set_xlim(lhs-10,rhs+10)
        ax2.set_ylim(-100,120)
        ax2.set_yticks([-90, -45, 0, 45, 90])

        if iterator == 0:
            ax1.set_ylabel("Flux Density (arb. units)", fontsize=12)
            ax2.set_ylabel("PPA (degrees)", fontsize=12)
            ax1.text(0.18, 0.85, "A", fontsize=16, weight='bold', ha='center', va='bottom', transform=ax1.transAxes)

        if iterator != 0:
            ax1.set_yticklabels([])
            ax2.set_yticklabels([])

        # calculate mean frequency for each subband for labelling

        freq_labels = ["472", "426", "378", "321"]

        ax1.text(0.5, 1, freq_labels[iterator] + " MHz", fontsize=12, weight='bold', ha='center', va='bottom', transform=ax1.transAxes)

        iterator = iterator + 1
        
       
    fig.supxlabel("Rotation Phase (degrees)")

    
    
    plt.subplots_adjust(hspace=0.0, left=0.1, right=0.95, top=0.95, bottom=0.1)
    plt.savefig("PA_profiles_panels.png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()


if __name__ == "__main__":


    main()
