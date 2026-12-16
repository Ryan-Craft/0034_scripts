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

Note on this version:
 - Instead of a translucent scatter cloud of single-pulse PA points coloured
   by linear power, each phase bin is turned into a power-weighted histogram
   over PA, and the resulting 2D (phase x PA) map is Gaussian-smoothed. This
   gives a continuous density surface where brightness represents how much
   linear power sits at that PA, at that pulse phase - the same information
   the scatter cloud carried, just read as a smooth distribution instead of
   thousands of semi-transparent dots.
"""

import numpy as np
import argparse
from astropy.io import fits
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.cm as cm
from scipy.ndimage import gaussian_filter
import pa_uncertainties


def rotate_phase(data, shift):

    shifted_data = np.roll(data, shift, axis=1)
    # shifted_data[0,shift:shift-1] = 0.0
    return shifted_data


def load_file(filename):
    """Read one psrfits file and compute all the per-file quantities we need
    for plotting. Returns a dict so we can do a first pass over every file
    before touching matplotlib at all."""

    hdul = fits.open(filename)
    subinttable = hdul['SUBINT'].data
    offsets = hdul['SUBINT'].data['DAT_OFFS']
    scale = hdul['SUBINT'].data['DAT_SCL']
    cent_freq = np.mean(hdul['SUBINT'].data['DAT_FREQ'])
    print(cent_freq)

    length = np.shape(subinttable[:].data)[0]

    stokes_I = np.zeros((1024, length), dtype=np.float32)
    stokes_Q = np.zeros((1024, length), dtype=np.float32)
    stokes_U = np.zeros((1024, length), dtype=np.float32)
    stokes_V = np.zeros((1024, length), dtype=np.float32)
    stokes_L = np.zeros((1024, length), dtype=np.float32)
    PA = np.zeros((1024, length))

    for i in range(0, length):

        data = subinttable[i][-1:]

        I = data[0][0, :]
        Q = data[0][1, :]
        U = data[0][2, :]
        V = data[0][3, :]
        N_phasebins = np.shape(I)[1]

        for k in range(0, N_phasebins):
            I[0, k] = I[0, k] * scale[i, 0] + offsets[i, 0]
            Q[0, k] = Q[0, k] * float(scale[i, 1]) + float(offsets[i, 1])
            U[0, k] = U[0, k] * float(scale[i, 2]) + float(offsets[i, 2])
            V[0, k] = V[0, k] * float(scale[i, 3]) + float(offsets[i, 3])

        I = np.array(I, dtype=np.float32)
        Q = np.array(Q, dtype=np.float32)
        U = np.array(U, dtype=np.float32)
        V = np.array(V, dtype=np.float32)

        for k in range(0, N_phasebins):
            stokes_L[k, i] = np.sqrt(np.float32(Q[0, k] ** 2) + np.float32(U[0, k] ** 2))
            stokes_Q[k, i] = np.float32(Q[0, k])
            stokes_U[k, i] = np.float32(U[0, k])
            stokes_V[k, i] = np.float32(V[0, k])
            PA[k, i] = np.rad2deg(0.5 * np.arctan2(U[0, k], Q[0, k]))

        stokes_I[:, i] = I

    hdul.close()

    I_fscr = np.sum(stokes_I, axis=1) / stokes_I.shape[1]
    Q_Fscr = np.sum(stokes_Q, axis=1) / np.shape(stokes_Q)[1]
    U_Fscr = np.sum(stokes_U, axis=1) / np.shape(stokes_U)[1]
    V_Fscr = np.sum(stokes_V, axis=1) / np.shape(stokes_V)[1]
    L_Fscr = np.sqrt(Q_Fscr ** 2 + U_Fscr ** 2)
    PA_Fscr = 0.5 * np.arctan2(U_Fscr, Q_Fscr) * (180.0 / np.pi)
    ellipt = 0.5 * np.arctan2(V_Fscr, L_Fscr) * (180.0 / np.pi)

    # get standard deviation of offpulse for stokes I to set dynamic range for easy viewing
    I_std_perpulse = np.std(stokes_I.T[0:100, 0:100])

    # perform S/N assessment and set pixel to np.nan if SN is too low
    for i in range(0, length):
        for j in range(0, 1024):
            if stokes_L[j, i] <= 5 * I_std_perpulse:
                stokes_L[j, i] = 0
                PA[j, i] = np.nan

    # SNR screening based on Lorimer and Kramer 2005
    L_true = np.copy(L_Fscr)
    I_std_fscr = np.std(abs(I_fscr[0:50]))
    PA_uncert = np.empty(len(L_true))
    pa_uncertainties.precalc_pa_unc()

    for k in range(0, len(L_Fscr)):
        if L_Fscr[k] / I_std_fscr >= 5:
            L_true[k] = I_std_fscr * np.sqrt((L_Fscr[k] / I_std_fscr) ** 2 - 1)
            PA_uncert[k] = np.rad2deg(pa_uncertainties.pa_uncertainty(L_true[k], sigma=1))
        else:
            L_true[k] = L_Fscr[k]
            PA_uncert[k] = np.nan
            PA_Fscr[k] = np.nan
            ellipt[k] = np.nan

    return {
        "filename": filename,
        "cent_freq": cent_freq,
        "stokes_L": stokes_L,
        "stokes_I": stokes_I,
        "I_std_perpulse": I_std_perpulse,
        "PA": PA,
        "I_fscr": I_fscr,
        "L_Fscr": L_Fscr,
        "V_Fscr": V_Fscr,
        "PA_Fscr": PA_Fscr,
        "PA_uncert": PA_uncert,
    }


def build_density_map(PA, stokes_L, stokes_I, pa_edges, i_std, i_sigma_cut=5.0, pa_sigma_bins=1.5, phase_sigma_bins=1.5):
    """Turn per-pulse (PA, linear power) samples into a smoothed 2D density
    map of shape (n_pa_bins, n_phase_bins).

    For each phase bin, the PA values across all pulses are histogrammed
    with linear power as the weight - so a phase bin with lots of high-L
    pulses clustered at one PA produces a tall, narrow peak there, exactly
    like the scatter cloud but summed into a distribution rather than drawn
    as individual translucent points. A Gaussian filter is then applied
    across both axes to turn the discrete histogram into a smooth surface.
    """

    n_phase = PA.shape[0]
    n_pa_bins = len(pa_edges) - 1
    density = np.zeros((n_pa_bins, n_phase), dtype=np.float64)
    i_floor = i_std * i_sigma_cut

    for i in range(n_phase):
        pa_col = PA[i, :]
        L_col = stokes_L[i, :]
        I_col = stokes_I[i, :]
        valid = (~np.isnan(pa_col)) & (L_col > 0) & (I_col > 0) & (I_col > i_floor)
        if np.any(valid):
            frac_col = L_col[valid] / I_col[valid]
            weighted_hist, _ = np.histogram(pa_col[valid], bins=pa_edges, weights=frac_col)
            count_hist, _ = np.histogram(pa_col[valid], bins=pa_edges)
            with np.errstate(divide='ignore', invalid='ignore'):
                mean_hist = np.where(count_hist > 0, weighted_hist / count_hist, 0.0)
            density[:, i] = mean_hist

    # sigma is (axis0, axis1) = (PA axis, phase axis)
    density = gaussian_filter(density, sigma=(pa_sigma_bins, phase_sigma_bins))

    return density


def main():

    parser = argparse.ArgumentParser(description="""Script for determining the mean phase separation of two different drift modes over 4 frequency
                                     sub-bands.""")

    parser.add_argument('input_file', type=str, help="directory name containing the subbanded profiles", nargs='+')
    parser.add_argument('--pa-bin-deg', type=float, default=1.0,
                         help="width of each PA bin in degrees for the density map (default: 1.0)")
    parser.add_argument('--pa-smooth', type=float, default=1.5,
                         help="Gaussian smoothing sigma in PA bins (default: 1.5)")
    parser.add_argument('--phase-smooth', type=float, default=1.5,
                         help="Gaussian smoothing sigma in phase bins (default: 1.5)")
    parser.add_argument('--i-sigma-cut', type=float, default=5.0,
                         help="minimum I significance (in units of off-pulse sigma) required before a pulse contributes to the L/I map (default: 5.0)")
    args = parser.parse_args()

    # --- Pass 1: read every file and compute quantities, but don't plot yet.
    results = [load_file(fname) for fname in args.input_file]

    # --- Build the PA bin grid and turn each file's (PA, stokes_L) samples
    # into a smoothed density map.
    pa_edges = np.arange(-90, 90 + args.pa_bin_deg, args.pa_bin_deg)
    pa_extent = (pa_edges[0], pa_edges[-1])

    for r in results:
        r["density"] = build_density_map(
            r["PA"], r["stokes_L"], r["stokes_I"], pa_edges, r["I_std_perpulse"],
            i_sigma_cut=args.i_sigma_cut,
            pa_sigma_bins=args.pa_smooth, phase_sigma_bins=args.phase_smooth,
        )

    # --- One global, shared colour scale built from the real (nonzero)
    # density values across every panel, so brightness means the same thing
    # in every subplot and in the colourbar. A high percentile (rather than
    # the raw max) keeps one hot pixel from blowing out the whole scale, and
    # PowerNorm stretches the faint end so low-level structure survives.
    all_density = np.concatenate([r["density"].ravel() for r in results])
    nonzero_density = all_density[all_density > 0]
    norm = colors.PowerNorm(gamma=0.5, vmin=0, vmax=1)
    cmap = "viridis"

    # --- Pass 2: plot everything with the shared norm.
    fig = plt.figure(figsize=(12, 6))
    fig.suptitle("Mode A PPA Density and Profile", fontsize=14)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.05], wspace=0.1, hspace=0.05)

    x = np.linspace(0, 1023, 1024) * (360 / 1024)
    x_edges = np.linspace(x[0], x[-1] + (x[1] - x[0]), 1025)  # bin edges for pcolormesh

    for index, r in enumerate(results):

        ax = fig.add_subplot(gs[0, index])
        ax1 = fig.add_subplot(gs[1, index])
        ax.set_title(f"{r['cent_freq']:.0f} MHz", fontsize=12)

        ax.pcolormesh(
            x_edges, pa_edges, r["density"],
            cmap=cmap, norm=norm, shading="auto",
        )

        ax.set_ylim(-90, 90)
        ax.set_xlim(215, 305)
        ax.set_xticklabels([])
        ax.errorbar(x, r["PA_Fscr"], yerr=r["PA_uncert"], color="red", label="Mean PA",
                    markersize=1.5, elinewidth=0.9, capsize=0, fmt=".", alpha=0.8)

        ax1.plot(x, r["L_Fscr"], color="red", label="Linear Polarisation", linestyle='dashed')
        ax1.plot(x, r["I_fscr"], color="black", label="Total Intensity")
        ax1.plot(x, r["V_Fscr"], color="blue", label="Circular Polarisation", linestyle='dotted')
        ax1.set_xlabel("Rotation Phase (degrees)")
        ax1.set_xlim(215, 305)

        if index == 0:
            ax.set_yticks(np.arange(-90, 91, 20))
            ax.set_ylabel("PPA (degrees)")
            ax1.set_ylabel("Flux Density (arbitrary units)")
        else:
            ax.set_yticklabels([])
            ax1.set_yticklabels([])

    # single shared colourbar, built from the same norm used in every panel
    cax = fig.add_subplot(gs[:, 4])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Fractional Linear Polarisation (L/I)")

    out_name = results[-1]["filename"] + ".density_4panel.png"
    plt.savefig(out_name, dpi=300, bbox_inches="tight", pad_inches=0.01)

    plt.show()


if __name__ == "__main__":
    main()