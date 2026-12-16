# updated oct 15th 16:57


import numpy as np
import scipy as sp
import os
from astropy.io import fits
import matplotlib.pyplot as plt

def wrapped_shift(y, shift):
    return(((y + shift + 90) % 180) - 90)


def Q_model(w2, A, B, C, w2_ref):
    w_norm = w2_ref/w2

    fun = A*(1/w_norm) + B*np.sqrt(1/w_norm) + C

    Q = np.cos(2*fun)
    return Q


def U_model(w2, A, B, C, w2_ref):
    w_norm = w2_ref/w2

    fun = A*(1/w_norm) + B*np.sqrt(1/w_norm) + C
    
    U = np.sin(2*fun)
    return U


def QU_model(w2, A, B, C, w2_ref):
    
    w_norm = w2_ref/w2
    
    fun = A*(1/w_norm) + B*np.sqrt(1/w_norm) + C

    Q = np.cos(2*fun)
    U = np.sin(2*fun)

    out = np.vstack([Q, U])
    return out

def rms(array):
    N = len(array)
    sq_sum = np.float64(0)
    for i in range(0, N):
        sq_sum = sq_sum + array[i]**2.0

    return np.sqrt((1/N)*sq_sum)

def loglikelihood(theta, x, y, uncert, f_ref):
    A, B, C = theta

    t = (y-QU_model(x, A, B, C ,f_ref))/(uncert/np.sqrt(len(uncert)))
    #print(np.shape(uncert)[1])

    free = np.shape(uncert)[1]-3

    llike = np.sum(-(free+1)/2 * np.log(1+t**2 / free))
    
    return llike

def negloglikelihood(theta, x, y, uncert, f_ref):
    return -1 * loglikelihood(theta, x, y, uncert, f_ref)


def freq_to_wavelengthsquared(freq):
    c = 3E8
    return np.float64((c/(freq*1E6))**2.0)

def linearmodel(x, a ,b):
    return a*x + b

def clean_flagged(N_channels, freq_array, I, Q, U, V):

    Q_clean = []
    U_clean = []
    I_clean = []
    V_clean = []
    flagged_chans = []

    for k in range(0, N_channels):
        
        if abs(Q[k,:].any()) == 0.0:
            Q[k,:] = np.nan
        else:
            pass
            
        if abs(U[k,:].any())  == 0.0:
            U[k,:] = np.nan
        else:
            pass

        Q_mask = ~np.isnan(Q[k,:])
        U_mask = ~np.isnan(U[k,:])

        mask = np.logical_and(Q_mask, U_mask)

        Q_t = Q[k,:][mask]
        U_t = U[k,:][mask]
        I_t = I[k,:][mask]
        V_t = V[k,:][mask]
        

        if  len(U_t) + len(Q_t) == 0:
            pass
        else:
            Q_clean.append(Q_t)
            U_clean.append(U_t)
            I_clean.append(I_t)
            V_clean.append(V_t)
            flagged_chans.append(k)

    freq_array = freq_array[flagged_chans]

    Q_clean = np.array(Q_clean)
    U_clean = np.array(U_clean)
    I_clean = np.array(I_clean)
    V_clean = np.array(V_clean)

    return I_clean, Q_clean, U_clean, V_clean, freq_array

def remove_baseline2(I, Q, U, V, LHS_offpulse_index, index, shift):

    RHS_offpulse_index = LHS_offpulse_index + 2*index
    LHS_offpulse_index = LHS_offpulse_index 

    print(RHS_offpulse_index, LHS_offpulse_index)


    # preprocessing:
    # !!!! Need to rotate the profile as well as the RHS and LHS of the profile markers

    if shift == None:
        shift = 0

    LHS_shift = LHS_offpulse_index - shift
    if LHS_shift < 0:
        LHS_shift = 1024 + (LHS_offpulse_index -  shift) # we love hardcoded values

    RHS_shift = RHS_offpulse_index - shift
    if RHS_shift < 0:
        RHS_shift = 1024 + (LHS_offpulse_index -  shift) # we love hardcoded values


    print("LHS_offpulse_index: ", LHS_offpulse_index, " RHS_offpulse_index: ", RHS_offpulse_index)
    print("LHS_shift: ", LHS_shift, " RHS_shift: ", RHS_shift)
    
    N_channels = Q.shape[0]
    N_phasebins = np.shape(Q)[1]  
    # we assume I Q and U have the same channels

    I_tofit = I.copy()
    I_tofit[:,LHS_offpulse_index:RHS_offpulse_index] = np.nan

    Q_tofit = Q.copy()
    Q_tofit[:,LHS_offpulse_index:RHS_offpulse_index] = np.nan

    U_tofit = U.copy()
    U_tofit[:,LHS_offpulse_index:RHS_offpulse_index] = np.nan

    V_tofit = V.copy()
    V_tofit[:,LHS_offpulse_index:RHS_offpulse_index] = np.nan


    x = np.linspace(0, N_phasebins-1, N_phasebins)

    for i in range(0,N_channels):

        # assumes number of phase bins is same for I Q U V
        # and has particular shape
        
        #plt.plot(I_tofit[i,:])
        #plt.show()

        fit_params = sp.optimize.curve_fit(linearmodel, x, I_tofit[i,:], 
                                           maxfev=10000, nan_policy='omit')
        y = linearmodel(x, fit_params[0][0], fit_params[0][1])
        I[i,:] = I[i,:] - y
       

        fit_params = sp.optimize.curve_fit(linearmodel, x, Q_tofit[i,:], 
                                           maxfev=10000, nan_policy='omit')
        y = linearmodel(x, fit_params[0][0], fit_params[0][1])
        Q[i,:] = Q[i,:] - y

        fit_params = sp.optimize.curve_fit(linearmodel, x, U_tofit[i,:], 
                                           maxfev=10000, nan_policy='omit')
        y = linearmodel(x, fit_params[0][0], fit_params[0][1])
        U[i,:] = U[i,:] - y

        fit_params = sp.optimize.curve_fit(linearmodel, x, V_tofit[i,:], 
                                           maxfev=10000, nan_policy='omit')
        y = linearmodel(x, fit_params[0][0], fit_params[0][1])
        V[i,:] = V[i,:] - y

        # plt.plot(I[i,:])
        # plt.show()



    return I, Q, U, V

def remove_baseline(I, Q, U, V):
     
    N_channels = Q.shape[0]
    # we assume I Q and U have the same channels

    for i in range(0,N_channels):

        # assumes number of phase bins is same for I Q U 
        # and has particular shape
        N_phasebins = np.shape(Q)[1]    

        Q_i = Q[i,0]
        Q_f = Q[i,-1]
        params = sp.stats.linregress([0, N_phasebins-1], y=[Q_i, Q_f])
        x = np.linspace(0,N_phasebins, N_phasebins)
        y = linearmodel(x, params[0], params[1]) 
        Q[i,:] = Q[i,:] - y


        #needs to be done for U as well
        U_i = U[i,0]
        U_f = U[i,-1]
        params = sp.stats.linregress([0, N_phasebins-1], y=[U_i, U_f])
        x = np.linspace(0,N_phasebins, N_phasebins)
        y = linearmodel(x, params[0], params[1]) 
        U[i,:] = U[i,:] - y

        # also needs to be done for I
        I_i = I[i,0]
        I_f = I[i,-1]
        params = sp.stats.linregress([0, N_phasebins-1], y=[I_i, I_f])
        x = np.linspace(0,N_phasebins, N_phasebins)
        y = linearmodel(x, params[0], params[1]) 
        I[i,:] = I[i,:] - y


        # also needs to be done for V
        V_i = V[i,0]
        V_f = V[i,-1]
        params = sp.stats.linregress([0, N_phasebins-1], y=[V_i, V_f])
        x = np.linspace(0,N_phasebins, N_phasebins)
        y = linearmodel(x, params[0], params[1]) 
        V[i,:] = V[i,:] - y

    return I, Q, U, V                                                                                                      

def offpulse_detect(I):
    
    # An algorithm to find the offpulse region
    I_Fscrunch = np.sum(I, axis=0)/len(I) # requires total intensity data

    #plt.plot(I_Fscrunch)
    #plt.show()

    found = False
    index = 0
    while found == False:
        I_temp = I_Fscrunch
        
        maximum = np.argmax(I_Fscrunch)
        #print(maximum)
        
        sides = np.linspace(maximum-index, maximum+index, 2*index + 1, dtype=int)
        I_subtract = np.zeros(len(I_Fscrunch))
        I_subtract[sides] = I_Fscrunch[sides] 

        I_temp = I_temp - I_subtract

        #plt.plot(I_temp)
        #plt.show()

        std = np.std(I_temp)
        #print(std)
        max_I = np.max(I_temp)
        #print(max_I)


        if max_I >= 5*std:
            found = False
            #print("False")
            

        else:
            found = True
            #print(maximum-index, maximum+index)
            LHS_offpulse_index = maximum-index
            #print("True")

        index += 1

        if index >= 1000:
            print("\n Failed to find offpulse region within 1000 iterations.\n")
            found = True
            exit() # bit dodgy but we vibe with it (this is actually abhorrent)


    return LHS_offpulse_index, index

def offpulse_detect2(I):
    
    # An algorithm to find the offpulse region
    I_Fscrunch = np.sum(I, axis=0)/len(I) # requires total intensity data

    #plt.plot(I_Fscrunch)

    std = np.std(I_Fscrunch)
    above = I_Fscrunch > 0.5*std
    indicies = np.where(above)[0]

    LHS_offpulse_index = int(indicies[0])
    RHS_offpulse_index = int(indicies[-1])
    index = int((RHS_offpulse_index - LHS_offpulse_index)/2)

    print(LHS_offpulse_index, " ", RHS_offpulse_index)


    return LHS_offpulse_index, index

def offpulse_spectral_noise(Q_clean, U_clean, V_clean, LHS_offpulse_index):

    Q_off = np.sum(Q_clean[:,0:LHS_offpulse_index-10], axis=1)/(LHS_offpulse_index-10)
    U_off = np.sum(U_clean[:,0:LHS_offpulse_index-10], axis=1)/(LHS_offpulse_index-10)
    V_off = np.sum(V_clean[:,0:LHS_offpulse_index-10], axis=1)/(LHS_offpulse_index-10)

    N_phasebins = np.shape(Q_clean)[1]    

    # assumes Q and U same shape

    for i in range(0,N_phasebins):
        Q_clean[:,i] = Q_clean[:,i] - Q_off
        U_clean[:,i] = U_clean[:,i] - U_off
        V_clean[:,i] = V_clean[:,i] - V_off

    return Q_clean, U_clean, V_clean

def QU_normtoL_uncertainty(Q_clean, U_clean, LHS_offpulse_index):
    # normalise the output of Q and U to L
    L_clean = np.sqrt(Q_clean**2 + U_clean**2)
    Q_clean = np.divide(Q_clean, L_clean)
    U_clean = np.divide(U_clean, L_clean)


    Q_uncerts = np.zeros(np.shape(Q_clean)[0])
    U_uncerts = np.zeros(np.shape(U_clean)[0])

    for i in range(0, len(Q_uncerts)):
        Q_uncerts[i] = rms(Q_clean[i,:LHS_offpulse_index-10])
        U_uncerts[i] = rms(U_clean[i,:LHS_offpulse_index-10])

    #return Q_uncerts, U_uncerts
    return Q_clean, U_clean, Q_uncerts, U_uncerts


def parameter_fitting(freq_array, LHS_offpulse_index, index, Q_clean, U_clean, Q_uncerts, U_uncerts, w2_ref):
    ## Calculate the model paramaters for each phase bin
    
    w2 = freq_to_wavelengthsquared(freq_array)
    N_phasebins = np.shape(Q_clean)[1]    
    param_array = np.zeros((N_phasebins), dtype=object)

    # for each phase bin calculate the QU_model fit and store the fitting parameters in the array
    for i in range(0, N_phasebins):
        QU_data = np.vstack([Q_clean[:,i], U_clean[:,i]])
        uncerts = np.vstack([Q_uncerts, U_uncerts])


        f_results_minimize = sp.optimize.minimize(negloglikelihood,[1,1,1],args=(w2, QU_data, uncerts, w2_ref), method="Nelder-Mead"\
                                              , options={'fatol':1E-5, })
        param_array[i] = f_results_minimize

    # just priting some parameters because its interesting
    for i in range(LHS_offpulse_index, LHS_offpulse_index+2*index):
       print(i, " ::: ", param_array[i].x)

    return param_array

def fits_dir_read(directory, extension):
    try:
        files_list = []
        for i in os.listdir(directory):
            if i.endswith("." + extension):
                files_list.append(i)
        #print(files_list)
    except FileNotFoundError as p: # idk what exception would happen so lets just catch them all haha.
        print("\n !! Something went wrong when collecting names of fits files in:\n", directory, "\n")
        print(p)
    
    return files_list

def rotate_phase(data, shift):

    shifted_data = np.roll(data, shift, axis=1)
    shifted_data[0,0:shift] = 0.0
    return shifted_data

def rotate_back(data, shift):
    shifted_data = np.roll(data, shift, axis=1)
    length = len(data)
    shifted_data[-1,length-shift] = 0.0

def correct_single_pulse(file, directory, LHS_offpulse_index, param_array, freq_array, index, shift=None):

    from copy import deepcopy
    w2_ref = 0.4 ## HARDCODED 
    w2 = freq_to_wavelengthsquared(freq_array)
    
    print("\n HARDCODED REFERENCE wavelength OF 0.4 in correct_single_pulse from PA_correction_methods.py!!!\n")

    #for item in files_list:
        
    try:
        file = directory + "/" + file

        # open file and extract the contents
        hdul = fits.open(file)
        hdul_copy = deepcopy(hdul)

        subinttable = hdul_copy['SUBINT'].data
        data = subinttable[0][-1:]

        offsets = hdul['SUBINT'].data['DAT_OFFS']
        scale = hdul['SUBINT'].data['DAT_SCL']
        
    
    except FileNotFoundError:
        print("!! File: ", file, " was not found. (FileNotFoundError)\n")


    except:
        print("!! An exception occurred.\n")

    # do the rotations and then copy the rotations into the hdul object and use
        # hdul_copy.writeto(...) to export it as a new fits file.
    
    print("Performing operation on : ", file , "\n")

    offsets = np.reshape(offsets, (4,2048))
    scale = np.reshape(scale, (4,2048))
    

    Q = data[0][1,:]
    Q = Q.astype(float)
    U = data[0][2,:]
    U = U.astype(float)
    I = data[0][0,:]
    I = I.astype(float)
    V = data[0][3,:]
    V = V.astype(float)

    N_phasebins = np.shape(Q)[1]
    N_channels = np.shape(Q)[0]

    
    for i in range(0, N_phasebins):
        I[:,i] = I[:,i]*scale[0,:] + offsets[0,:]
        Q[:,i] = Q[:,i]*scale[1,:] + offsets[1,:]
        U[:,i] = U[:,i]*scale[2,:] + offsets[2,:]
        V[:,i] = V[:,i]*scale[3,:] + offsets[3,:]


    if shift != None:
        I = rotate_phase(I, shift)
        Q = rotate_phase(Q, shift)
        U = rotate_phase(U, shift)
        V = rotate_phase(V, shift)
    
    I, Q, U, V = remove_baseline2(I, Q, U, V, LHS_offpulse_index, index, shift)

    # I, Q, U, V = remove_baseline(I, Q, U, V)
    # !!! potential problem code ^ here if the single pulse SN is too low, will result in 
    # bad fitting to first and last points and actually introduce a slope to the baseline 
    # rather than removing it.

    #plt.plot(np.sum(I, axis=0)/np.shape(I)[0])
    #plt.show()


    Q_corrected = np.zeros(np.shape(Q))
    U_corrected = np.zeros(np.shape(U))
    V_corrected = V
    I_corrected = I

    Q_fit = Q_model(w2, *param_array, w2_ref)
    U_fit = U_model(w2, *param_array, w2_ref)
    
    # apply rotation to Q and U
    for i in range(0, N_phasebins):
        for k in range(0, N_channels):

            Q_U_obs = np.array([Q[k,i], U[k,i]])
            theta = np.arctan2(U_fit[k], Q_fit[k])

            muller = [[np.cos(theta), -np.sin(theta)],\
                    [np.sin(theta), np.cos(theta)]]
            muller_inv = np.linalg.inv(muller)

            Q_U_exct = np.matmul(muller_inv, Q_U_obs)

            Q_corrected[k,i] = Q_U_exct[0]
            U_corrected[k,i] = Q_U_exct[1]

    Q_Fscrun  = np.sum(Q_corrected,axis=0)
    U_Fscrun  = np.sum(U_corrected,axis=0)

    Q_Fscrun  = Q_Fscrun/np.shape(Q_corrected)[0]
    U_Fscrun  = U_Fscrun/np.shape(U_corrected)[0]

    
    int16_min, int16_max = np.iinfo(np.int16).min, np.iinfo(np.int16).max
    values_range = int16_max - int16_min
    
    for k in range(0,N_channels):
        
        Q_min, Q_max = np.nanmin(Q_corrected[k,:]), np.nanmax(Q_corrected[k,:])
        U_min, U_max = np.nanmin(U_corrected[k,:]), np.nanmax(U_corrected[k,:])
        V_min, V_max = np.nanmin(V_corrected[k,:]), np.nanmax(V_corrected[k,:])
        I_min, I_max = np.nanmin(I_corrected[k,:]), np.nanmax(I_corrected[k,:])

        # if Q_max = Q_min = 0 (same goes for U), its probably because that channel of the data has been flagged
        if Q_max == Q_min:
            
            Q_scale = 1
            U_scale = 1
            Q_offset = 0
            U_offset = 0
            # above scale and offsets should keep flagged channels as zeros
            
        else:
            Q_scale = (Q_max - Q_min)/values_range
            U_scale = (U_max - U_min)/values_range

            Q_offset =  Q_min - int16_min*Q_scale
            U_offset =  U_min - int16_min*U_scale

        Q_corrected[k,:] = (Q_corrected[k,:] - Q_offset) / Q_scale
        U_corrected[k,:] = (U_corrected[k,:] - U_offset) / U_scale    

        
        # the process for correcting V is slightly different to QU because 
        if V_min == V_max:
            V_scale=1
            V_offset=0

        else:
            V_scale = (V_max - V_min)/values_range
            V_offset =  V_min - int16_min*V_scale
        
        
        if I_min == I_max:
            I_scale = 1
            I_offset = 0

        else:
            I_scale = (I_max - I_min)/values_range
            I_offset =  I_min - int16_min*I_scale

        
        
        V_corrected[k,:] = (V_corrected[k,:] - V_offset) / V_scale
        I_corrected[k,:] = (I_corrected[k,:] - I_offset) / I_scale
        
        
        scale[0,k] = np.float64(I_scale)
        scale[1,k] = np.float64(Q_scale)
        scale[2,k] = np.float64(U_scale)
        scale[3,k] = np.float64(V_scale)


        offsets[0,k] = np.float64(I_offset)
        offsets[1,k] = np.float64(Q_offset)
        offsets[2,k] = np.float64(U_offset)
        offsets[3,k] = np.float64(V_offset)

    #plt.plot(np.sum(V_corrected, axis=1)/np.shape(V_corrected)[1])
    #plt.show()

    I_corrected = I_corrected.astype(np.int16)
    Q_corrected = Q_corrected.astype(np.int16)
    U_corrected = U_corrected.astype(np.int16)
    V_corrected = V_corrected.astype(np.int16)

    if shift != None:
        I_corrected = rotate_phase(I_corrected, -shift)
        Q_corrected = rotate_phase(Q_corrected, -shift)
        U_corrected = rotate_phase(U_corrected, -shift)
        V_corrected = rotate_phase(V_corrected, -shift)

    subinttable[0][-1][0] = I_corrected
    subinttable[0][-1][1] = Q_corrected
    subinttable[0][-1][2] = U_corrected
    subinttable[0][-1][3] = V_corrected


    hdul_copy['SUBINT'].data = subinttable
    hdul_copy['SUBINT'].data['DAT_OFFS'] = offsets.flatten()
    hdul_copy['SUBINT'].data['DAT_SCL'] = scale.flatten()
    print("Written to:: ", str(file)+"_corrected")
    hdul_copy.writeto(str(file)+"_corrected", overwrite=True)
    hdul.close()
    hdul_copy.close()

    return

def reject_outliers(data, m):

    col_1 = data[:,0]
    col_2 = data[:,1]
    col_3 = data[:,1]

    value_1 = abs(col_1 - np.mean(col_1)) < m * np.std(col_1)
    value_2 = abs(col_2 - np.mean(col_2)) < m * np.std(col_2)
    value_3 = abs(col_3 - np.mean(col_3)) < m * np.std(col_3)

    mask1 = value_1==True
    mask2 = value_2==True
    mask3 = value_3==True

    mask = mask1*mask2*mask3

    data = data[mask]

    print(data)

    return data
