"""
Code to run bootstrapping function in smaller chunks and append the data to a single .csv file per storm list

Runs several small bootstrapping functions, saves the mean data to separate files, then bootstraps the data files, treating each one as if it were a subsample

subsample_chunk size = 50 (the bootstrapping is run 50 times, using 50 different random seeds)
initial subsample size = size of storm list
initial number of subsamples = 500

This results in 50 .csv files containing the mean distribution data

secondary subsample size = 50
secondary number of subsamples = FILL THIS IN LATER

This results in 3 .csv files, which contain the mean, standard deviation, and probability distribution data of the 500 mean distribution files

"""
import numpy as np
from itertools import chain
import cdflib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import math


rng = np.random.default_rng(92631) # seed was generated randomly
seeds = rng.integers(low = 0, high = 10000, size = (75))


colours = {"Walach80_0" : "#c92424",
           "Walach80_15" : "#c96e24",
           "Walach50_0" : "#e3be1b",
           "Walach50_15" : "#9fbf0d",
           "Thomas" : "#5cbd13",
           "Murphy" : "#26b564",
           "Kataoka" : "#29c2b0",
           "Turner" : "#1879b5",
           "Echer" : "#372885"}




x_axis_ranges = {"BY_GSM" : np.arange(-25, 25, 1),
                 "BX_GSE" : np.arange(-20, 20, 1),
                 "SYM_H" : np.arange(-300, 90, 10),
                 "proton_density" : np.arange(0, 40, 1),
                 "pressure" : np.arange(0, 16, 0.5),
                 "flow_speed" : np.arange(200, 1000, 20),
                 "PC_N_INDEX" : np.arange(-5, 15, 1),
                 "AU_INDEX" : np.arange(-25, 500, 15),
                 "AL_INDEX" : np.arange(-1100, 0, 25),
                 "BZ_GSM" : np.arange(-25, 20, 1)}

error_x_axis_ranges = {"BY_GSM" : np.arange(-25, 24, 1) + 0.5,
                 "BX_GSE" : np.arange(-20, 19, 1) + 0.5,
                 "SYM_H" : np.arange(-300, 80, 10) + 5,
                 "proton_density" : np.arange(0, 39, 1) + 0.5,
                 "pressure" : np.arange(0, 15.5, 0.5) + 0.25,
                 "flow_speed" : np.arange(200, 980, 20) + 10,
                 "PC_N_INDEX" : np.arange(-5, 14, 1) + 0.5,
                 "AU_INDEX" : np.arange(-25, 485, 15) + 7.5,
                 "AL_INDEX" : np.arange(-1100, -25, 25) + 12.5,
                 "BZ_GSM" : np.arange(-25, 19, 1) + 0.5}

error_y_axis_ranges = {"BY_GSM" : np.arange(-0.075, 0.075, 0.01),
                 "BX_GSE" : np.arange(-0.075, 0.08, 0.01),
                 "SYM_H" : np.arange(-0.03, 0.035, 0.005),
                 "proton_density" : np.arange(-0.25, 0.25, 0.05),
                 "pressure" : np.arange(-0.45, 0.45, 0.1),
                 "flow_speed" : np.arange(-0.003, 0.0045, 0.001),
                 "PC_N_INDEX" : np.arange(-0.3, 0.3, 0.05),
                 "AU_INDEX" : np.arange(-0.01, 0.011, 0.002),
                 "AL_INDEX" : np.arange(-0.004, 0.0045, 0.001),
                 "BZ_GSM" : np.arange(-0.09, 0.1, 0.02)}


y_axis_ranges = {"BY_GSM" : np.arange(0, 0.14, 0.02),
                 "BX_GSE" : np.arange(0, 0.14, 0.02),
                 "SYM_H" : np.arange(0, 0.04, 0.005),
                 "proton_density" : np.arange(0, 0.3, 0.05),
                 "pressure" : np.arange(0, 0.6, 0.1),
                 "flow_speed" : np.arange(0, 0.006, 0.001),
                 "PC_N_INDEX" : np.arange(0, 0.5, 0.05),
                 "AU_INDEX" : np.arange(0, 0.015, 0.001),
                 "AL_INDEX" : np.arange(0, 0.012, 0.001),
                 "BZ_GSM" : np.arange(0, 0.18, 0.02)}

time_deriv_x = {"BY_GSM" : np.arange(-10, 10, 1),
                 "BX_GSE" : np.arange(-10, 10, 1),
                 "SYM_H" : np.arange(-10, 10, 1),
                 "proton_density" : np.arange(-10, 10, 1),
                 "pressure" : np.arange(-10, 10, 1),
                 "flow_speed" : np.arange(-10, 10, 1),
                 "PC_N_INDEX" : np.arange(-10, 10, 1),
                 "AU_INDEX" : np.arange(-10, 10, 1),
                 "AL_INDEX" : np.arange(-10, 10, 1),
                 "BZ_GSM" : np.arange(-10, 10, 1)}

fill_vals = {"BY_GSM" : 9999.99,
             "BX_GSE" : 9999.99,
             "SYM_H" : 99999,
             "proton_density" : 999.99,
             "pressure" : 99.99,
             "flow_speed" : 99999,
             "PC_N_INDEX" : 999.99,
             "AU_INDEX" : 99999,
             "AL_INDEX" : 99999,
             "BZ_GSM" : 9999.99}

units = {"BY_GSM" : "nT",
         "BX_GSE" : "nT",
         "SYM_H" : "nT",
         "proton_density" : "n/cc",
         "pressure" : "nPa",
         "flow_speed" : "km/s",
         "PC_N_INDEX" : "",
         "AU_INDEX" : "nT",
         "AL_INDEX" : "nT",
         "BZ_GSM" : "nT"}

bin_widths = {"BY_GSM" : 1,
              "BX_GSE" : 1,
              "SYM_H" : 10,
              "proton_density" : 1,
              "pressure" : 0.5,
              "flow_speed" : 20,
              "PC_N_INDEX" : 1,
              "AU_INDEX" : 15,
              "AL_INDEX" : 25,
              "BZ_GSM" : 1}

reshape_sizes = {"BY_GSM" : 49,
                 "BX_GSE" : 39,
                 "SYM_H" : 38,
                 "proton_density" : 39,
                 "pressure" : 31,
                 "flow_speed" : 39,
                 "PC_N_INDEX" : 19,
                 "AU_INDEX" : 34,
                 "AL_INDEX" : 43,
                 "BZ_GSM" : 44}

deriv_reshape_sizes = {"BY_GSM" : 19,
                 "BX_GSE" : 19,
                 "SYM_H" : 19,
                 "proton_density" : 19,
                 "pressure" : 19,
                 "flow_speed" : 19,
                 "PC_N_INDEX" : 19,
                 "AU_INDEX" : 19,
                 "AL_INDEX" : 19,
                 "BZ_GSM" : 19}

subsample_sizes = {"Walach80_0" : 485,
                   "Walach80_15" : 538,
                   "Walach50_0" : 1101,
                   "Walach50_15" : 1449,
                   "Thomas" : 139,
                   "Murphy" : 610,
                   "Kataoka" : 55,
                   "Turner" : 51,
                   "Echer" : 1516}

"""
subsample_no = {"Walach80_0" : 3498, # the number of subsamples for each storm list were calculated using the formula N~n(logn)^2
              "Walach80_15" : 4012,
              "Walach50_0" : 10187,
              "Walach50_15" : 14479,
              "Thomas" : 638,
              "Murphy" : 4732} """


subsample_no = {"Walach80_0" : 500, # reduced number of subsamples to allow for code to run faster
              "Walach80_15" : 500,
              "Walach50_0" : 500,
              "Walach50_15" : 500,
              "Thomas" : 500,
              "Murphy" : 500}


KDE_bandwidths = {"Murphy" : 1.5,
                  "Walach50_0" : 1.5,
                  "Walach50_15" : 1.5,
                  "Walach80_0" : 1.5,
                  "Walach80_15" : 1.5,
                  "Thomas" : 1.5}


storm_list_starts = {"Walach80_0" : "../../Data_Files/Storm list csv files/mine80_quiet0_starts.csv",
                     "Walach80_15" : "../../Data_Files/Storm list csv files/mine80_quiet15_starts.csv",
                     "Walach50_0" : "../../Data_Files/Storm list csv files/mine50_quiet0_starts.csv",
                     "Walach50_15" : "../../Data_Files/Storm list csv files/mine50_quiet15_starts.csv",
                     "Murphy" : "../../Data_Files/Storm list csv files/start_mins_Murphy_1996to2022.csv",
                     "Thomas" : "../../Data_Files/Storm list csv files/initial_mins_Thomas.csv",
                     "Kataoka" : "../../Data_Files/Storm list csv files/initial_mins_Kataoka.csv",
                     "Turner" : "../../Data_Files/Storm list csv files/initial_mins_Turner.csv",
                     "Echer" : "../../Data_Files/Storm list csv files/initial_mins_Echer.csv"}

storm_list_epochs = {"Walach80_0" : "../../Data_Files/Storm list csv files/mine80_quiet0_epochs.csv",
                     "Walach80_15" : "../../Data_Files/Storm list csv files/mine80_quiet15_epochs.csv",
                     "Walach50_0" : "../../Data_Files/Storm list csv files/mine50_quiet0_epochs.csv",
                     "Walach50_15" : "../../Data_Files/Storm list csv files/mine50_quiet15_epochs.csv",
                     "Murphy" : "../../Data_Files/Storm list csv files/epoch_mins_Murphy_1996to2022.csv",
                     "Thomas" : "../../Data_Files/Storm list csv files/epoch_mins_Thomas.csv",
                     "Kataoka" : "../../Data_Files/Storm list csv files/epoch_mins_Kataoka.csv",
                     "Turner" : "../../Data_Files/Storm list csv files/epoch_mins_Turner.csv",
                     "Echer" : "../../Data_Files/Storm list csv files/epoch_mins_Echer.csv"}

storm_list_ends = {"Walach80_0" : "../../Data_Files/Storm list csv files/mine80_quiet0_ends.csv",
                   "Walach80_15" : "../../Data_Files/Storm list csv files/mine80_quiet15_ends.csv",
                   "Walach50_0" : "../../Data_Files/Storm list csv files/mine50_quiet0_ends.csv",
                   "Walach50_15" : "../../Data_Files/Storm list csv files/mine50_quiet15_ends.csv",
                   "Murphy" : "../../Data_Files/Storm list csv files/end_mins_Murphy_1996to2022.csv",
                   "Thomas" : "../../Data_Files/Storm list csv files/end_mins_Thomas.csv",
                   "Kataoka" : "../../Data_Files/Storm list csv files/end_mins_Kataoka.csv",
                   "Turner" : "../../Data_Files/Storm list csv files/end_mins_Turner.csv",
                   "Echer" : "../../Data_Files/Storm list csv files/end_mins_Echer.csv"}






def run_initial_bootstrapping():
    #value = 0 # this shows which chunk of subsamples is currently being calculated
    storm_data = get_subsample_data(a, var, starts, epochs, ends, value)
    #storm_list_datafile(storm_data, value, "storm_data")
    prob_dens, mean, st_dev = calc_prob_density(storm_data)
    storm_list_datafile(prob_dens, value, "prob_dens")
 
# there are now 50 .csv files which contain the subsample probability density data for 50 different bootstrapping instances
# this means we have the effective probability density data of 50*500 subsamples
 
# reshape size = 50*500 subsamples by the reshape size


def pre_post_pdf():
    prob_dens_file = "../../Figures/Unorganised/Weeks 50 - 59/PDF/PROB_DENS_pre_epoch_" + a + "_" + var + ".csv"
    mean_file = "../../Figures/Unorganised/Weeks 50 - 59/PDF/MEAN_pre_epoch_" + a + "_" + var + ".csv"
    stdev_file = "../../Figures/Unorganised/Weeks 50 - 59/PDF/ST_DEV_pre_epoch_" + a + "_" + var + ".csv"
    PRE_pd = np.genfromtxt(prob_dens_file, delimiter = ",", dtype = "float")
    PRE_mean = np.genfromtxt(mean_file, delimiter = ",", dtype = "float")
    PRE_stdev = np.genfromtxt(stdev_file, delimiter = ",", dtype = "float")
    
    PRE_mean = PRE_mean[15:-3]
    
    prob_dens_file = "../../Figures/Unorganised/Weeks 50 - 59/PDF/PROB_DENS_post_epoch_" + a + "_" + var + ".csv"
    mean_file = "../../Figures/Unorganised/Weeks 50 - 59/PDF/MEAN_post_epoch_" + a + "_" + var + ".csv"
    stdev_file = "../../Figures/Unorganised/Weeks 50 - 59/PDF/ST_DEV_post_epoch_" + a + "_" + var + ".csv"
    POST_pd = np.genfromtxt(prob_dens_file, delimiter = ",", dtype = "float")
    POST_mean = np.genfromtxt(mean_file, delimiter = ",", dtype = "float")
    POST_stdev = np.genfromtxt(stdev_file, delimiter = ",", dtype = "float")
    
    POST_mean = POST_mean[15:-3]
    
    






def secondary_bootstrapping():
    value = 0
    

    #flat_data = []
    square_data = np.zeros((1, reshape_sizes[var]))
    means = []
    stdevs = []
    stdevs_squared = []
    
    for value in range(0, 75):
        #filename_flat = "../../Data_Files/csv files/Bootstrapping groups/" + a + "_" + var + "_" + str(value) + "_prob_dens_flat.csv"
        filename_shaped = "../../Data_Files/csv files/Bootstrapping groups/" + a + "_" + var + "_" + str(value) + "_prob_dens_shaped.csv"
        #flattened_data = np.genfromtxt(filename_flat, delimiter = ",", dtype = "float")
        shaped_data = np.loadtxt(filename_shaped, delimiter = ",", dtype = "float")
        #flat_data.append(flattened_data)
        #np.concatenate((square_data, shaped_data), axis=0)
        
        mean = np.nanmean(shaped_data, axis = 0)
        print(mean)
        st_dev = np.nanstd(shaped_data, axis = 0)
        stdev_sqrd = st_dev ** 2
        
        means.append(mean)
        stdevs.append(st_dev)
        stdevs_squared.append(stdev_sqrd)

        
    overall_mean = np.nanmean(means, axis = 0)
    overall_stdev = np.sqrt(((np.sum(stdevs_squared, axis = 0))/75))
    
    print(overall_mean)
    
    plt.rcParams['xtick.labelsize']= 3
    plt.rcParams['ytick.labelsize']= 3
    fig, ax = plt.subplots(1, sharex = False, figsize=(4.5,4))
    width = x_axis_ranges[var]
    x = error_x_axis_ranges[var]
    ax.stairs(overall_mean, width, linewidth = 0.8, color = colours[a])
    ax.set_title(a)
    ax.errorbar(x, overall_mean, yerr = overall_stdev, fmt = "none", capsize = 1, elinewidth = 0.5, capthick = 0.5, ecolor = "lightgrey")
    
    
def get_subsample_data(a, var, starts, epochs, ends, value): #a is the storm list that is being used
    rng = np.random.default_rng(seeds[value]) # selects the correct seed for the current group of subsamples, out of a list that were generated randomly
    sample_size = subsample_sizes[a]
    print(sample_size)
    indices = rng.integers(low = 0, high = sample_size-1, size = (subsamples, sample_size)) # generates 500 sets of random indices, that are the same size os the original storm list
    
    subsample_starts = np.zeros((subsamples, sample_size)) # makes empty arrays to store the start and ends of the storms in each subsample
    subsample_ends = np.zeros((subsamples, sample_size))
    start_time = np.genfromtxt(starts, delimiter = ",", dtype = "float") # gets the start and end of the storms in the list from the .csv files
    end_time = np.genfromtxt(ends, delimiter = ",", dtype = "float")
    for i in range(0, subsamples):
        for j in range(0, sample_size):
            subsample_starts[i][j] = start_time[indices[i][j]] # saves the start and end of the storms in the subsamples to the pre-defined arrays
            subsample_ends[i][j] = end_time[indices[i][j]]   
    cdf_file = cdflib.CDF("../../Data_Files/OMNI data files/omni_hros_1min_19810101000000_20231031235900.cdf")
    data = cdf_file.varget(var, startrec = 0)
    data = data.astype("float")
    for i in range(0, len(data)):
        if data[i] >= fill_vals[var]: # removes any values that aren't actual data
            data[i] = "NaN"
    storm_data = []
    for i in range(0, subsamples):
        #print(i)
        subsample = []
        for j in range(0, sample_size): # gets the OMNI data for each storm in the subsamples
            a= int(subsample_starts[i][j])
            b = int(subsample_ends[i][j])
            storm = data[a:b] # extracts the data from the OMNI file that corresponds to the storm
            subsample.append(storm) # appends the storm data to the subsample array
        storm_data.append(subsample) # appends the subsample array to the array of all the bootstrapped data
    return storm_data # this can be passed to the KDE function or the histogram function
    
    
def calc_prob_density(storm_data):
    #filename = a + "_" + var + "_" + str(value) + "_storm_data.csv"
    #flattened_data = np.genfromtxt(filename_flat, delimiter = ",", dtype = "float")
    
    #storm_data = np.reshape(flattened_data, (subsamples, reshape_sizes[var]))
    
    
    for i in range(0, subsamples):
        storm_data[i] = list(chain.from_iterable(storm_data[i])) # flattens each subsample into a list of values

        
    prob_dens = []

    for i in range(0, subsamples):
        print(i)
        subsample_dens, a = np.histogram(storm_data[i], density = True, bins = x_axis_ranges[var]) # calculates the probability density of a single subsample
        prob_dens.append(subsample_dens)
        #print(subsample_dens)
        
    prob_dens_reshape = np.reshape(prob_dens, (subsamples, reshape_sizes[var])) # adjusts the shape of the probability density array so that the mean and standard deviation of the subsamples can be calculated
    mean = np.nanmean(prob_dens_reshape, axis = 0)
    st_dev = np.nanstd(prob_dens_reshape, axis = 0)
    #print(mean)
    
    return prob_dens, mean, st_dev 
    
def storm_list_datafile(storm_data, value, param):
    storm_data = np.array(storm_data)
    
    filename_flat = "../../Data_Files/csv files/Bootstrapping groups/" + a + "_" + var + "_" + str(value) + "_" + param + "_flat.csv"
    storm_data.tofile(filename_flat, sep = ",")
    
    filename_shaped = "../../Data_Files/csv files/Bootstrapping groups/" + a + "_" + var + "_" + str(value) + "_" + param + "_shaped.csv"
    np.savetxt(filename_shaped, storm_data, delimiter = ",")
    

#a = "Thomas"
var = "SYM_H"
subsamples = 150
value = 0

storm_lists = ["Walach80_0", "Walach80_15", "Walach50_0", "Walach50_15", "Thomas", "Murphy", "Turner", "Echer", "Kataoka"]

for a in storm_lists:
    starts = storm_list_starts[a]
    epochs = storm_list_epochs[a]
    ends = storm_list_ends[a]
    
    print(a)
    """
    for value in range(0, 75):
        print(value)
        run_initial_bootstrapping()"""


    secondary_bootstrapping()