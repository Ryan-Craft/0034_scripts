"""
Auth: Ryan Craft
Date: Sept 9th 2025

Use:
We apply a savitsky-golay filter on the 

Input:
 
    txt file formatted like:

    472.036,-5.625,0.513,0.243
    425.766,-4.922,0.352,0.404
    378.627,-4.219,0.335,0.385
    320.519,-3.164,0.346,0.410

    col 1: frequency (MHz)
    col 2: phase offset (degrees)
    col 3: positive uncertainty (degrees)
    col 4: negative uncertainty (degrees)

output:
    plot of data and power law fit

 

"""
import numpy as np
import argparse
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import scipy.optimize as opt


def power_model(x,a,b):

    model = a*x**b

    return model


def jacobian(x, a, b):

    df_da = x**b
    df_db = a*x**b * np.log(x)

    J = np.array([df_da, df_db])
    
    return np.atleast_2d(J).T



def main():    

    parser = argparse.ArgumentParser(description="""Script for determining the mean phase separation of two different drift modes over 4 frequency
                                     sub-bands.""")
    parser.add_argument('input_file', type=str, help="directory name containing the subbanded profiles")
    args = parser.parse_args()

    data_file = args.input_file
    data = np.loadtxt(data_file, delimiter=",", dtype=float)

    
    data = np.flip(data,axis=0)

    print(data)


    uncerts = np.zeros((len(data)))


    for i in range(0, len(data)):

        if data[i,2] > data[i,3]:
            uncerts[i] = data[i,2]

        else:
            uncerts[i] = data[i,3]


    print(data[:,0], data[:,1])

    popt, pcov = opt.curve_fit(power_model, data[:,0], data[:,1], sigma=uncerts)
    print(popt, pcov)

    x = np.linspace(1,600, 100)

    model = power_model(x, *popt)
    J = jacobian(x, *popt)
    sigma = np.sqrt([J[k,:] @ pcov @ J[k,:].T for k in range(J.shape[0])])

    y1 = model-sigma
    y2 = model+sigma

    #plt.title("Phase Lead of Mode A to B \n vs Frequency with Power Law Fit")

    plt.errorbar(data[:,0], data[:,1], yerr=uncerts, fmt=".", elinewidth=0.5, color="black", capsize=1, label="Cross Correlation Phase Offsets")
    plt.plot(x, model, linestyle="dashed", label="Best Fit Power Law", color="black")
    plt.fill_between(x, y1,y2, alpha=0.65, linestyle="None", label="1-σ Boundary", color="gray")

    plt.ylabel("Phase offset (degrees)")
    plt.xlabel("Frequency (MHz)")
    
    plt.legend()
    plt.grid()
    

    plt.savefig("powerlawplot.png", dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.show()
    
    
    print(popt, "\n",pcov)






    










if __name__ == "__main__":
    main()
