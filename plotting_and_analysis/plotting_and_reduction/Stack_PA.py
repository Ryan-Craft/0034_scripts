"""
Auth: Ryan Craft
Date: Sept 9th 2025

Use:
To plot the pulse stack of a fits file and its single pulse polarisation angle side by side.


input:
A psrfits archive in stokes parameters (not coherence)


plan:
 - take F scrunched pulse stack and make colourplots of stokes I L and PA
 - requires that F scrunching has already been done.
"""

import math

import numpy as np
import argparse
from astropy.io import fits
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def rotate_phase(data, shift):

    shifted_data = np.roll(data, shift, axis=1)
    #shifted_data[0,shift:shift-1] = 0.0
    return shifted_data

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
    filename = args.input_file

    hdul = fits.open(filename)
    subinttable = hdul['SUBINT'].data
    offsets = hdul['SUBINT'].data['DAT_OFFS']
    scale = hdul['SUBINT'].data['DAT_SCL']
    N_phasebins = hdul['SUBINT'].header['NBIN']
    

    # subinttable[x] contains the x'th subintegration, for us this mean it carries one pulsw
    length = np.shape(subinttable[:].data)[0]
    print(length)

    print(np.shape(offsets))

    stokes_I = np.zeros((N_phasebins,length), dtype=np.float32)
    stokes_L = np.zeros((N_phasebins,length), dtype=np.float32)
    stokes_V = np.zeros((N_phasebins,length), dtype=np.float32)
    PA = np.zeros((N_phasebins,length))

    for i in range(0,length):

        # get subintegration
        data = subinttable[i][-1:]
        
        # get stokes parameters out of the subint
        I = data[0][0,:]
        Q = data[0][1,:]
        U = data[0][2,:]
        V = data[0][3,:]
        #print(np.shape(I)) # (1,N_phasebins)
        N_phasebins = np.shape(I)[1]

        # apply offsets and scales

        for k in range(0,N_phasebins):
            I[0,k] = I[0,k]*scale[i,0] + offsets[i,0]
            Q[0,k] = Q[0,k]*float(scale[i,1]) + float(offsets[i,1])
            U[0,k] = U[0,k]*float(scale[i,2]) + float(offsets[i,2])
            V[0,k] = V[0,k]*float(scale[i,3]) + float(offsets[i,3])
        
        if args.C != None:
            I = rotate_phase(I, shift)
            Q = rotate_phase(Q, shift)
            U = rotate_phase(U, shift)
            V = rotate_phase(V, shift)
        else:
            pass

        I = np.array(I, dtype=np.float32)
        Q = np.array(Q, dtype=np.float32)
        U = np.array(U, dtype=np.float32)
        V = np.array(V, dtype=np.float32)

        # do some calculations if you need to (ie PA from Q and U)
        for k in range(0,N_phasebins):
            
            stokes_L[k,i] = np.sqrt(np.float32(Q[0,k]**2) + np.float32(U[0,k]**2))
            PA[k,i] = np.rad2deg(0.5*np.arctan2(U[0,k],Q[0,k]))

        # throw into appropiate external array 

        stokes_I[:,i] = I
        stokes_V[:,i] = V
        #single pulse offpulse noise:

    hdul.close()


    # get standard deviation of offpulse for stokes I to set dynamic range for easy viewing
    

    # perform S/N assessment and set pixel to np.nan if SN is too low
    I_std = np.std(stokes_I[:100,:100])
    L_std = np.std(stokes_L[100,:100])

    for i in range(0,length):

        for j in range(0,N_phasebins):

            if stokes_L[j,i] <= 3.5* L_std:
                PA[j,i] = np.nan



    phaserng = np.array([0,N_phasebins])
    xpos = np.linspace(phaserng[0], phaserng[1], 15)
    xdeg = xpos*(360/N_phasebins)
    cmap_string = "Greys"

    fig = plt.figure(figsize=(11,12))
    fig.supxlabel("Rotation Phase (degrees)")
    fig.suptitle("Single Pulse Stokes Parameters and Polarisation Angle", fontsize=14)
    gs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1,1,1,1], wspace=0.00, hspace=0.01)
    from matplotlib.colors import LogNorm
    ax = fig.add_subplot(gs[0,0])
    ax.set_ylabel("Pulse Number")
    im = ax.imshow(stokes_I.T[:, phaserng[0]:phaserng[1]], aspect="auto", interpolation="none", origin="lower", cmap=cmap_string,
                   norm=LogNorm())
    ax.set_xticks(xpos)


    x_low = (1024/360)*231
    x_high = (1024/360)*308

    ax.set_xlim(x_low, x_high)
    ax.set_xticklabels([f"{d:.1f}" for d in xdeg], fontsize=10)


    ax1 = fig.add_subplot(gs[0,1],sharex=ax, sharey=ax)
    ax1.tick_params(labelleft=False)
    im1 = ax1.imshow(stokes_L.T[:, phaserng[0]:phaserng[1]], aspect="auto", interpolation="none", origin="lower", cmap=cmap_string, norm=LogNorm())

    ax2 = fig.add_subplot(gs[0,2],sharex=ax, sharey=ax)
    ax2.tick_params(labelleft=False)
    im2 = ax2.imshow(stokes_V.T[:, phaserng[0]:phaserng[1]],aspect="auto", interpolation="none", origin="lower", cmap=cmap_string, norm=LogNorm())

    ax3 = fig.add_subplot(gs[0,3],sharex=ax, sharey=ax)
    ax3.tick_params(labelleft=False)
    im3 = ax3.imshow(PA.T[:, phaserng[0]:phaserng[1]], cmap="twilight_shifted", aspect="auto", origin="lower", interpolation='none')

    yplace = [7, 59, 70, 87, 95, 204, 275, 375]
    modeA = [204,375]
    modeB = [59,87,275,400]
    null = [7,95,70]
    for axs in [ax, ax1, ax2, ax3]:
        for p in yplace:
            axs.axhline(p, color="red", linestyle="dashed", linewidth=0.5)
        
        for j in modeA:
            axs.text(835, j-10, "A", fontsize=12, color="black", weight="bold")
        for j in modeB:
            axs.text(835, j-10, "B", fontsize=12, color="black", weight="bold")
        for j in null:
            axs.text(835, j-7, "Null", fontsize=12, color="black", weight="bold")


    cbar0 = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, location="top", shrink=0.9)
    cbar0.set_label("Stokes I (arb.)")

    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.02, location="top",shrink=0.9)
    cbar1.set_label("Stokes L (arb.)")

    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02, location="top",shrink=0.9)
    cbar2.set_label("Stokes V (arb.)")

    cbar3 = fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.02, location="top",shrink=0.9)
    cbar3.set_label("PPA (degrees)")



    plt.show()
    plt.savefig("Stacks.png", dpi=300, bbox_inches='tight', pad_inches=0.05)



if __name__ == "__main__":
    main()
