# -*- coding: utf-8 -*-
"""
Created on Thu Mar  6 13:10:56 2025

@author: w23044267
"""
# Code for plotting all the figures in Paper 1




import numpy as np
from itertools import chain
import cdflib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.dates
import math
from datetime import timedelta
from dateutil.relativedelta import relativedelta
from datetime import  datetime


from sunspot_storms_bartels import *


rng = np.random.default_rng(92631) # seed was generated randomly
seeds = rng.integers(low = 0, high = 10000, size = (75))


colours = {"Hua": "#8d0e9c",
            "Walach80_0": "#eb4d87",
           "Walach80_15": "#d932a7",
           "Walach50_0": "#ed4a1c",
           "Walach50_15": "#d90b0b",
           "Gabrielse" : "#de7423",
           "Murphy_alt" : "#d1be11",
           "Thomas": "#19d132",
           "Turner": "#0d731a",
           "Echer": "#19d4d4",
           "Kataoka": "#1197d1",
           "Murphy" : "#7d7742",
           "Partemies" : "grey"}

titles = {"Walach80_0": "WG19-0",
           "Walach80_15": "WG19",
           "Walach50_0": "WG19-50-0",
           "Walach50_15": "WG19-50",
           "Thomas": "Th16",
           "Murphy": "M18",
           "Murphy_alt" : "M18",
           "Kataoka": "KM06",
           "Turner": "Tu15",
           "Echer": "E11",
           "Gabrielse" : "G19",
           "Hua" : "H22",
           "Partemies" : "P13"}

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
                   "Murphy_alt" : 443,
                   "Kataoka" : 55,
                   "Turner" : 51,
                   "Echer" : 933,
                   "Gabrielse" : 161,
                   "Hua" : 118}


"""subsample_no = {"Walach80_0" : 3498, # the number of subsamples for each storm list were calculated using the formula N~n(logn)^2
              "Walach80_15" : 4012,
              "Walach50_0" : 10187,
              "Walach50_15" : 14479,
              "Thomas" : 638,
              "Murphy" : 4732}


subsample_no = {"Walach80_0" : 50, # reduced number of subsamples to allow for code to run faster
              "Walach80_15" : 54,
              "Walach50_0" : 136,
              "Walach50_15" : 193,
              "Thomas" : 9,
              "Murphy" : 63,
              "Kataoka" : 7,
              "Turner" : 7,
              "Echer" : 200}"""



storm_list_starts = {"Walach80_0" : "../../Data_Files/Storm list csv files/mine80_quiet0_starts.csv",
                     "Walach80_15" : "../../Data_Files/Storm list csv files/mine80_quiet15_starts.csv",
                     "Walach50_0" : "../../Data_Files/Storm list csv files/mine50_quiet0_starts.csv",
                     "Walach50_15" : "../../Data_Files/Storm list csv files\mine50_quiet15_starts.csv",
                     "Murphy" : "../../Data_Files/Storm list csv files/start_mins_Murphy_1996to2022.csv",
                     "Murphy_alt" : "../../Data_Files/Storm list csv files/start_mins_Murphy_alt.csv",
                     "Thomas" : "../../Data_Files/Storm list csv files/initial_mins_Thomas.csv",
                     "Kataoka" : "../../Data_Files/Storm list csv files/initial_mins_Kataoka.csv",
                     "Turner" : "../../Data_Files/Storm list csv files/initial_mins_Turner.csv",
                     "Echer" : "../../Data_Files/Storm list csv files/initial_mins_Echer_alt.csv",
                     "Gabrielse" : "../../Data_Files/Storm list csv files/Gabrielse_starts.csv",
                     "Hua" : "../../Data_Files/Storm list csv files/Hua_starts.csv",
                     "Partemies" : "../../Data_Files/Storm list csv files/init_mins_Partemies.csv"}

storm_list_epochs = {"Walach80_0" : "../../Data_Files/Storm list csv files/mine80_quiet0_epochs.csv",
                     "Walach80_15" : "../../Data_Files/Storm list csv files/mine80_quiet15_epochs.csv",
                     "Walach50_0" : "../../Data_Files/Storm list csv files/mine50_quiet0_epochs.csv",
                     "Walach50_15" : "../../Data_Files/Storm list csv files/mine50_quiet15_epochs.csv",
                     "Murphy" : "../../Data_Files/Storm list csv files/epoch_mins_Murphy_1996to2022.csv",
                     "Murphy_alt" : "../../Data_Files/Storm list csv files/epoch_mins_Murphy_alt.csv",
                     "Thomas" : "../../Data_Files/Storm list csv files/epoch_mins_Thomas.csv",
                     "Kataoka" : "../../Data_Files/Storm list csv files/epoch_mins_Kataoka.csv",
                     "Turner" : "../../Data_Files/Storm list csv files/epoch_mins_Turner.csv",
                     "Echer" : "../../Data_Files/Storm list csv files/epoch_mins_Echer_alt.csv",
                     "Gabrielse" : "../../Data_Files/Storm list csv files/Gabrielse_epochs.csv",
                     "Hua" : "../../Data_Files/Storm list csv files/Hua_epochs.csv",
                     "Partemies" : "../../Data_Files/Storm list csv files/epoch_mins_Partemies.csv"}

storm_list_ends = {"Walach80_0" : "../../Data_Files/Storm list csv files/mine80_quiet0_ends.csv",
                   "Walach80_15" : "../../Data_Files/Storm list csv files/mine80_quiet15_ends.csv",
                   "Walach50_0" : "../../Data_Files/Storm list csv files/mine50_quiet0_ends.csv",
                   "Walach50_15" : "../../Data_Files/Storm list csv files/mine50_quiet15_ends.csv",
                   "Murphy" : "../../Data_Files/Storm list csv files/end_mins_Murphy_1996to2022.csv",
                   "Murphy_alt" : "../../Data_Files/Storm list csv files/end_mins_Murphy_alt.csv",
                   "Thomas" : "../../Data_Files/Storm list csv files/end_mins_Thomas.csv",
                   "Kataoka" : "../../Data_Files/Storm list csv files/end_mins_Kataoka.csv",
                   "Turner" : "../../Data_Files/Storm list csv files/end_mins_Turner.csv",
                   "Echer" : "../../Data_Files/Storm list csv files/end_mins_Echer_alt.csv",
                   "Gabrielse" : "../../Data_Files/Storm list csv files/Gabrielse_ends.csv",
                   "Hua" : "../../Data_Files/Storm list csv files/Hua_ends.csv",
                   "Partemies" : "../../Data_Files/Storm list csv files/end_mins_Partemies.csv"}




lists = ["Hua", "Walach80_15", "Walach50_15", "Gabrielse", "Murphy_alt", "Thomas", "Turner", "Echer", "Kataoka"]
#lists = ["Hua"]
labels = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"]

# Bootstrapped SYM-H Probability Density:
    
def symH_probability_density():
    plt.rcParams['xtick.labelsize']= 6
    plt.rcParams['ytick.labelsize']= 6
    fig, ax = plt.subplots(3,3, sharex = all, sharey = all, figsize=(7.4,6))
    index = 0    
    
    for col in range(0, 3):
        for row in range(0, 3):
            if index == 10:
                break
            storm_list = lists[index]
            print(storm_list + " PDF ")
            
            square_data = []
            means = []
            stdevs = []
            stdevs_squared = []
            
            if storm_list == "Partemies":
                l = 1000
            else:
                l = 75
            
            for value in range(0, l):
                filename_shaped = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_" + var + "_" + str(value) + "_prob_dens_shaped.csv"
                #print(filename_shaped)
                shaped_data = np.loadtxt(filename_shaped, delimiter = ",", dtype = "float")
                
                
                for k in shaped_data:
                    square_data.append(k)        
                mean = np.nanmean(shaped_data, axis = 0)
                st_dev = np.nanstd(shaped_data, axis = 0)
                stdev_sqrd = st_dev ** 2
                
                means.append(mean)
                stdevs.append(st_dev)
                stdevs_squared.append(stdev_sqrd)

    
            overall_mean = np.nanmean(means, axis = 0)
            overall_stdev = np.sqrt(((np.sum(stdevs_squared, axis = 0))/75))
             
            width = x_axis_ranges[var]
            x = error_x_axis_ranges[var]
            
            if storm_list == "Partemies":
                bg_dist = "../../Data_Files/csv files/Bootstrapping groups/Walach80_15_bg_dist.csv"
            else:    
                bg_dist = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_bg_dist.csv"
            bg_data = np.loadtxt(bg_dist, delimiter = ",", dtype = "float")
    
            ax[row][col].stairs(overall_mean[4:], width[4:], linewidth = 0.8, color = colours[storm_list], label = "Mean Distribution")
            ax[row][col].set_title(titles[storm_list], fontsize = 7.5)
            ax[row][col].stairs(bg_data[4:], width[4:], linewidth = 0.6, color = "grey", linestyle = "dotted", label = "Background Distribution")
            
            ax[row][col].errorbar(x[4:], overall_mean[4:], yerr = overall_stdev[4:], fmt = "none", capsize = 1, elinewidth = 0.6, capthick = 0.6, ecolor = "black", label = "Standard Deviation")
            
            #ax[row][col].set_xlabel("SYM-H (nT)", fontsize = 7)
            #ax[row][col].set_ylabel("Probability Density", fontsize = 7)
            ax[row][col].legend(fontsize = 6.3, loc = "upper left")
            
            ax[row][col].annotate(labels[index],xy=(0, 0.2), xycoords='axes fraction',xytext=(+0.5, -0.5), textcoords='offset fontsize',fontsize=5, verticalalignment='top', fontfamily='serif',bbox=dict(facecolor='0.9', edgecolor='none', pad=1.5))
            
            
            index += 1
    
    #fig.delaxes(ax[2][0]) # removes the blank axes
    #fig.delaxes(ax[2][2])            
    
    fig.supxlabel("SYM-H (nT)", fontsize = 8)
    fig.supylabel("Probability Density", fontsize = 8)
    
    fig.suptitle("SYM-H Probability Distributions", fontsize = 9)
    #filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/SymH_PDF.pdf"
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/SymH_PDF_alt_M18.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()
    
    
    
    
    
    
def quiet_time_PDFs():
    plt.rcParams['xtick.labelsize']= 5
    plt.rcParams['ytick.labelsize']= 5
    fig, ax = plt.subplots(3,3, sharex = all, sharey = all, figsize=(4.5,4))
    
    index = 0
    for col in range(0, 3):
        for row in range(0, 3):
            storm_list = lists[index]
            print(storm_list)
            
            starts = storm_list_starts[storm_list]
            epochs = storm_list_epochs[storm_list]
            ends = storm_list_ends[storm_list]
    
            storm_start_time = np.genfromtxt(starts, delimiter = ",", dtype = "float") # gets the start and end of the storms in the list from the .csv files
            storm_end_time = np.genfromtxt(ends, delimiter = ",", dtype = "float")
            storm_epoch_time = np.genfromtxt(epochs, delimiter = ",", dtype = "float")
            quiet_data = []
            
            cdf_file = cdflib.CDF("..\../Data_Files\OMNI data files/omni_hros_1min_19810101000000_20231031235900.cdf")
            data = cdf_file.varget(var, startrec = 0)
            data = data.astype("float")
            
            print(len(data), storm_epoch_time[-1])
            
            for i in range(0, len(data)):
                if data[i] >= fill_vals[var]:
                    data[i] = "NaN"
            for i in range(0, len(storm_start_time)-1):
                quiet_start = int(storm_end_time[i]) # the time that a period of quiet time starts is when a storm ends
                quiet_end = int(storm_start_time[i+1]) # the end time of a period of quiet time is the start of the next storm
                quiet_data.append(data[quiet_start:quiet_end])
            quiet_data = list(chain.from_iterable(quiet_data))
            
            bg_dist = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_bg_dist.csv"
            bg_data = np.loadtxt(bg_dist, delimiter = ",", dtype = "float")
    
            prob_dens, a = np.histogram(quiet_data, density = True, bins = x_axis_ranges[var])
            mean = np.nanmean(prob_dens, axis = 0)
            stdev = np.nanstd(prob_dens, axis = 0)
            
            width = x_axis_ranges[var]
            x = error_x_axis_ranges[var]
            
            ax[row][col].stairs(prob_dens[12:], width[12:], linewidth = 0.8, color = colours[storm_list], label = "Quiet Time")
            
            ax[row][col].set_title(titles[storm_list], fontsize = 6)
            ax[row][col].set_xticks(np.arange(-150, 100, 50))
            ax[row][col].stairs(bg_data[12:], width[12:], linewidth = 0.6, color = "grey", linestyle = "dotted", label = "Background")
            ax[row][col].legend(fontsize = 4.5, loc = "best")
            
            #ax[row][col].set_xlabel("SYM-H (nT)", fontsize = 5)
            #ax[row][col].set_ylabel("Probability Density", fontsize = 5)
            index += 1
            
    fig.suptitle("Quiet Time SYM-H Probability Distributions", fontsize = 7.5)
    fig.supxlabel("SYM-H (nT)", fontsize = 7)
    fig.supylabel("Probability Density", fontsize = 7)     
    
    #filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Quiet_time_PDF.pdf"
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/Quiet_time_PDF_alt_M18.pdf"
    #filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/Quiet_time_PDF_alt_M18_bootstrapped.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
def quiet_time_PDF_bootstrapped():
    plt.rcParams['xtick.labelsize']= 4
    plt.rcParams['ytick.labelsize']= 5
    fig, ax = plt.subplots(3,3, sharex = all, sharey = all, figsize=(5.3,4))
    index = 0
    for col in range(0, 3):
        for row in range(0, 3):
            storm_list = lists[index]
            print(storm_list)
            
            storm_list = lists[index]
            print(storm_list + " PDF ")
            
            square_data = []
            means = []
            stdevs = []
            stdevs_squared = []
            
            for value in range(0, 225):
                filename_shaped = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_" + var + "_" + str(value) + "_QUIET_prob_dens_shaped.csv"
                #print(filename_shaped)
                shaped_data = np.loadtxt(filename_shaped, delimiter = ",", dtype = "float")
                
                print(np.shape(shaped_data))
                #for k in shaped_data:
                #    square_data.append(k)        
                mean = np.nanmean(shaped_data, axis = 0)
                st_dev = np.nanstd(shaped_data, axis = 0)
                stdev_sqrd = st_dev ** 2
                
                means.append(mean)
                stdevs.append(st_dev)
                stdevs_squared.append(stdev_sqrd)

    
            overall_mean = np.nanmean(means, axis = 0)
            overall_stdev = np.sqrt(((np.sum(stdevs_squared, axis = 0))/225))
             
            width = x_axis_ranges[var]
            x = error_x_axis_ranges[var]
            
            #print(means[0])
            
            bg_dist = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_bg_dist.csv"
            bg_data = np.loadtxt(bg_dist, delimiter = ",", dtype = "float")
            
            ax[row][col].stairs(overall_mean[4:], width[4:], linewidth = 0.8, color = colours[storm_list], label = "Mean Distribution")
            ax[row][col].set_title(titles[storm_list], fontsize = 6)
            ax[row][col].stairs(bg_data[4:], width[4:], linewidth = 0.6, color = "grey", linestyle = "dotted", label = "Background Distribution")
            
            ax[row][col].errorbar(x[4:], overall_mean[4:], yerr = overall_stdev[4:], fmt = "none", capsize = 1, elinewidth = 0.6, capthick = 0.6, ecolor = "black", label = "Standard Deviation")
            
            ax[row][col].set_xlabel("SYM-H (nT)", fontsize = 4)
            ax[row][col].set_ylabel("Probability Density", fontsize = 4)
            ax[row][col].legend(fontsize = 4, loc = "best")
            
            print(row, col)

            ax[row][col].annotate(labels[index],xy=(0, 0.2), xycoords='axes fraction',xytext=(+0.5, -0.5), textcoords='offset fontsize',fontsize=5, verticalalignment='top', fontfamily='serif',bbox=dict(facecolor='0.9', edgecolor='none', pad=1.5))
            
            
            index += 1
    
    #fig.delaxes(ax[2][0]) # removes the blank axes
    #fig.delaxes(ax[2][2])
    fig.suptitle("Quiet Time SYM-H Probability Distributions", fontsize = 7.5)         
    
    #filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Quiet_time_PDF.pdf"
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/Quiet_time_PDF_alt_M18_bootstrapped.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()
    
    
    
    
def symH_SEA():
    plt.rcParams['xtick.labelsize']= 7.5
    plt.rcParams['ytick.labelsize']= 7.5
    fig, ax = plt.subplots(3, 3, sharex = all, sharey = all, figsize=(10,6))
    index = 0
    for col in range(0, 3):
        for row in range(0, 3):   
            print(index, col, row)
            if index == 10:
                break
            #if (row == 3) and ((col == 0) or (col == 4)):
             #   print("!!!")
              #  pass
            else:
                storm_list = lists[index]
                print(storm_list, index)
                
                initials = np.genfromtxt(storm_list_starts[storm_list], delimiter = ",", dtype = "float")
                epochs = np.genfromtxt(storm_list_epochs[storm_list], delimiter = ",", dtype = "float")
                ends = np.genfromtxt(storm_list_ends[storm_list], delimiter = ",", dtype = "float")
                
                cdf_file = cdflib.CDF("..\..\Data_Files\OMNI data files/omni_hros_1min_19810101000000_20231031235900.cdf")
                data = cdf_file.varget(var, startrec = 0)
                data = data.astype("float")
                for i in range(0, len(data)):
                    if data[i] >= fill_vals[var]:
                        data[i] = "NaN"
                        
                print(len(data), epochs[-1])
                        
                pre_epoch_data_1 = []
                post_epoch_data_1 = []
                lengths1 = []
                lengths2 = []
                for i in range(0, len(initials)):
                    start = initials[i]
                    epoch = epochs[i]
                    end = ends[i]
                    pre_ep = data[int(start):int(epoch)]
                    post_ep = data[int(epoch):int(end)]
                    pre_epoch_data_1.append(pre_ep)
                    post_epoch_data_1.append(post_ep)
                    lengths1.append(int(epoch) - int(start))
                    lengths2.append(int(end) - int(epoch))
                
                max_len1 = max(lengths1)
                max_len2 = max(lengths2)
                print(max_len1, max_len2)
                
                padded_storms = []
                for i in range(0, len(pre_epoch_data_1)):
                    storm = []
                    length1 = len(pre_epoch_data_1[i])
                    length2 = len(post_epoch_data_1[i])
                    #print(length1, length2)
                    diff1 = max_len1 - length1
                    diff2 = max_len2 - length2
                    #print(diff1, diff2)
                    pad1 = np.full(int(diff1), np.nan)
                    pad2 = np.full(int(diff2), np.nan)
                    a = np.insert(pre_epoch_data_1[i], 0, pad1)
                    b = np.append(post_epoch_data_1[i], pad2)
                    storm = np.append(a, b)
                    #print(np.where(storm != np.nan))
                    # print(np.shape(storm))
                    padded_storms.append(storm)
                    #print(storm)
                    
                print(int((max_len1)-(1*24*60)), int(max_len1 + (24*3*60)))
                    
                if storm_list != "Gabrielse":   
                    quart1 = np.nanquantile(padded_storms, 0.25, axis=0)[int((max_len1)-(1*24*60)):int(max_len1 + (24*3*60))]
                    median = np.nanquantile(padded_storms, 0.5, axis=0)[int((max_len1)-(1*24*60)):int(max_len1 + (24*3*60))]
                    quart2 = np.nanquantile(padded_storms, 0.75, axis=0)[int((max_len1)-(1*24*60)):int(max_len1 + (24*3*60))]
                
                    x = np.arange(-1*24*60, 3*24*60, 1)
                    
                else:
                    quart1 = np.nanquantile(padded_storms, 0.25, axis=0)[:int(max_len1 + (24*3*60))]
                    median = np.nanquantile(padded_storms, 0.5, axis=0)[:int(max_len1 + (24*3*60))]
                    quart2 = np.nanquantile(padded_storms, 0.75, axis=0)[:int(max_len1 + (24*3*60))]
                
                    x = np.arange(-max_len1, 3*24*60, 1)
                
                #for i in range(0, len(padded_storms)):
                    #ax[row][col].plot(x, padded_storms[i][int((max_len1)-(1.5*24*60)):int(max_len1 + (24*3*60))], color = "grey", alpha = 0.1)
                
                ax[row][col].plot(x, quart1, color = colours[storm_list], alpha = 1, linewidth = 0.2, label = titles[storm_list] + " lower quartile")
                ax[row][col].plot(x, median, color = colours[storm_list], alpha = 1, linewidth = 0.5, label = titles[storm_list] + " median")
                ax[row][col].plot(x, quart2, color = colours[storm_list], alpha = 1, linewidth = 0.2, label = titles[storm_list] + " upper quartile")
                ax[row][col].fill_between(x, quart1, quart2, color = colours[storm_list], alpha = 0.2)
                ax[row][col].axhline(0, linewidth = 0.5, linestyle = "dashed", color = "grey")
                ax[row][col].axvline(0, linewidth = 0.5, linestyle = "dashed", color = "grey")
                
                ax[row][col].set_xticks(np.arange(-1*24*60, 24*3*60+12*60, 12*60))
                ax[row][col].set_xticklabels([-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3])
                #ax[row][col].set_yticks(np.arange(0, -200, 25))
                #ax[row][col].set_yticklabels(np.arange(0, -200, 25))
                
                ax[row][col].set_xlabel("Days relative to time of minimum SYM-H", fontsize = 7)
                ax[row][col].set_ylabel("SYM-H (nT)", fontsize = 8)
                ax[row][col].set_title(titles[storm_list], fontsize = 10)
                
    
                ax[row][col].annotate(labels[index],xy=(0, 0.2), xycoords='axes fraction',xytext=(+0.5, -0.5), textcoords='offset fontsize',fontsize=7, verticalalignment='top', fontfamily='serif',bbox=dict(facecolor='0.9', edgecolor='none', pad=1.5))
                index += 1
    
    fig.suptitle("SYM-H Superposed Epoch Analysis of All Storms cropped to 1 day before and 3 days after epoch", fontsize = 11)
    
    #filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/SymH_SEA.pdf"
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/SymH_SEA_all_lists_WG0nT.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()
    
    
    
def walach_SEA():
    plt.rcParams['xtick.labelsize']= 7.5
    plt.rcParams['ytick.labelsize']= 7.5
    fig, ax = plt.subplots(2, 2, sharex = all, sharey = all, figsize=(8,5))
    index = 0
    walachlists = ["Walach80_15", "Walach50_15", "Walach80_0", "Walach50_0"]
    for col in range(0, 2):
        for row in range(0, 2):            
            storm_list = walachlists[index]
            print(storm_list, index)
            
            initials = np.genfromtxt(storm_list_starts[storm_list], delimiter = ",", dtype = "float")
            epochs = np.genfromtxt(storm_list_epochs[storm_list], delimiter = ",", dtype = "float")
            ends = np.genfromtxt(storm_list_ends[storm_list], delimiter = ",", dtype = "float")
            
            cdf_file = cdflib.CDF("..\..\Data_Files\OMNI data files/omni_hros_1min_19810101000000_20231031235900.cdf")
            data = cdf_file.varget(var, startrec = 0)
            data = data.astype("float")
            for i in range(0, len(data)):
                if data[i] >= fill_vals[var]:
                    data[i] = "NaN"
            pre_epoch_data_1 = []
            post_epoch_data_1 = []
            lengths1 = []
            lengths2 = []
            for i in range(0, len(initials)):
                start = initials[i]
                epoch = epochs[i]
                end = ends[i]
                pre_ep = data[int(start):int(epoch)]
                post_ep = data[int(epoch):int(end)]
                pre_epoch_data_1.append(pre_ep)
                post_epoch_data_1.append(post_ep)
                lengths1.append(int(epoch) - int(start))
                lengths2.append(int(end) - int(epoch))
            
            max_len1 = max(lengths1)
            max_len2 = max(lengths2)
            print(max_len1, max_len2)
            
            padded_storms = []
            for i in range(0, len(pre_epoch_data_1)):
                storm = []
                length1 = len(pre_epoch_data_1[i])
                length2 = len(post_epoch_data_1[i])
                #print(length1, length2)
                diff1 = max_len1 - length1
                diff2 = max_len2 - length2
                #print(diff1, diff2)
                pad1 = np.full(int(diff1), np.nan)
                pad2 = np.full(int(diff2), np.nan)
                a = np.insert(pre_epoch_data_1[i], 0, pad1)
                b = np.append(post_epoch_data_1[i], pad2)
                storm = np.append(a, b)
                #print(np.where(storm != np.nan))
                # print(np.shape(storm))
                padded_storms.append(storm)
                #print(storm)
                
            print(int((max_len1)-(1*24*60)), int(max_len1 + (24*3*60)))
                
            if storm_list != "Gabrielse":   
                quart1 = np.nanquantile(padded_storms, 0.25, axis=0)[int((max_len1)-(1*24*60)):int(max_len1 + (24*3*60))]
                median = np.nanquantile(padded_storms, 0.5, axis=0)[int((max_len1)-(1*24*60)):int(max_len1 + (24*3*60))]
                quart2 = np.nanquantile(padded_storms, 0.75, axis=0)[int((max_len1)-(1*24*60)):int(max_len1 + (24*3*60))]
            
                x = np.arange(-1*24*60, 3*24*60, 1)
                
            else:
                quart1 = np.nanquantile(padded_storms, 0.25, axis=0)[:int(max_len1 + (24*3*60))]
                median = np.nanquantile(padded_storms, 0.5, axis=0)[:int(max_len1 + (24*3*60))]
                quart2 = np.nanquantile(padded_storms, 0.75, axis=0)[:int(max_len1 + (24*3*60))]
            
                x = np.arange(-max_len1, 3*24*60, 1)
            
            #for i in range(0, len(padded_storms)):
                #ax[row][col].plot(x, padded_storms[i][int((max_len1)-(1.5*24*60)):int(max_len1 + (24*3*60))], color = "grey", alpha = 0.1)
            
            ax[row][col].plot(x, quart1, color = colours[storm_list], alpha = 1, linewidth = 0.2, label = titles[storm_list] + " lower quartile")
            ax[row][col].plot(x, median, color = colours[storm_list], alpha = 1, linewidth = 0.5, label = titles[storm_list] + " median")
            ax[row][col].plot(x, quart2, color = colours[storm_list], alpha = 1, linewidth = 0.2, label = titles[storm_list] + " upper quartile")
            ax[row][col].fill_between(x, quart1, quart2, color = colours[storm_list], alpha = 0.2)
            ax[row][col].axhline(0, linewidth = 0.5, linestyle = "dashed", color = "grey")
            ax[row][col].axvline(0, linewidth = 0.5, linestyle = "dashed", color = "grey")
            
            ax[row][col].set_xticks(np.arange(-1*24*60, 24*3*60+12*60, 12*60))
            ax[row][col].set_xticklabels([-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3])
            #ax[row][col].set_yticks(np.arange(0, -200, 25))
            #ax[row][col].set_yticklabels(np.arange(0, -200, 25))
            
            
            ax[row][col].set_title(titles[storm_list], fontsize = 10)
            

            ax[row][col].annotate(labels[index],xy=(0, 0.2), xycoords='axes fraction',xytext=(+0.5, -0.5), textcoords='offset fontsize',fontsize=9, verticalalignment='top', fontfamily='serif',bbox=dict(facecolor='0.9', edgecolor='none', pad=1.5))
            index += 1
    fig.supxlabel("Days relative to time of minimum SYM-H", fontsize = 9)
    fig.supylabel("SYM-H (nT)", fontsize = 9)
    fig.suptitle("SYM-H Superposed Epoch Analysis of storms in WG19 lists cropped to 1 day before and 3 days after epoch", fontsize = 11)
    
    #filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/SymH_SEA.pdf"
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/Supporting Info/SymH_SEA_walach_lists.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()
    
    
    
    
    
def DST_SEA():
    plt.rcParams['xtick.labelsize']= 4
    plt.rcParams['ytick.labelsize']= 4
    fig, ax = plt.subplots(2, 1, sharex = all, sharey = all, figsize=(3.5,3))
    index = 0
    dst_storms = ["Kataoka", "Echer"]
    for row in range(0, 2):
        storm_list = dst_storms[index]
            
        initials = np.genfromtxt(storm_list_starts[storm_list], delimiter = ",", dtype = "float")
        epochs = np.genfromtxt(storm_list_epochs[storm_list], delimiter = ",", dtype = "float")
        ends = np.genfromtxt(storm_list_ends[storm_list], delimiter = ",", dtype = "float")
        
        filename = ("../../Data_Files/DST files/19812020_DST.csv")
        data = np.loadtxt(filename, delimiter=",", dtype="float")
        pre_epoch_data_1 = []
        post_epoch_data_1 = []
        lengths1 = []
        lengths2 = []
        for i in range(0, len(initials)):
            start = math.ceil(initials[i]/60)
            epoch = round(epochs[i]/60)
            end = math.floor(ends[i]/60)
            pre_ep = data[int(start):int(epoch)]
            post_ep = data[int(epoch):int(end)]
            pre_epoch_data_1.append(pre_ep)
            post_epoch_data_1.append(post_ep)
            lengths1.append(int(epoch) - int(start))
            lengths2.append(int(end) - int(epoch))
        
        max_len1 = max(lengths1)
        max_len2 = max(lengths2)
        
        padded_storms = []
        for i in range(0, len(pre_epoch_data_1)):
            storm = []
            length1 = len(pre_epoch_data_1[i])
            length2 = len(post_epoch_data_1[i])
            diff1 = max_len1 - length1
            diff2 = max_len2 - length2
            pad1 = np.full(int(diff1), np.nan)
            pad2 = np.full(int(diff2), np.nan)
            a = np.insert(pre_epoch_data_1[i], 0, pad1)
            b = np.append(post_epoch_data_1[i], pad2)
            storm = np.append(a, b)
            # print(np.shape(storm))
            padded_storms.append(storm)
            
        quart1 = np.nanquantile(padded_storms, 0.25, axis=0)[int((max_len1)-(1*24)):int(max_len1 + (24*3))]
        median = np.nanquantile(padded_storms, 0.5, axis=0)[int((max_len1)-(1*24)):int(max_len1 + (24*3))]
        quart2 = np.nanquantile(padded_storms, 0.75, axis=0)[int((max_len1)-(1*24)):int(max_len1 + (24*3))]
        
        x = np.arange(-1*24, 3*24, 1)
        
        ax[row].plot(x, quart1, color = colours[storm_list], alpha = 1, linewidth = 0.2, label = titles[storm_list] + " lower quartile")
        ax[row].plot(x, median, color = colours[storm_list], alpha = 1, linewidth = 0.5, label = titles[storm_list] + " median")
        ax[row].plot(x, quart2, color = colours[storm_list], alpha = 1, linewidth = 0.2, label = titles[storm_list] + " upper quartile")
        ax[row].fill_between(x, quart1, quart2, color = colours[storm_list], alpha = 0.2)
        ax[row].axhline(0, linewidth = 0.5, linestyle = "dashed", color = "grey")
        ax[row].axvline(0, linewidth = 0.5, linestyle = "dashed", color = "grey")
        
        ax[row].set_xticks(np.arange(-1*24, 24*3+12, 12))
        ax[row].set_xticklabels([-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3])
        #ax[row].set_yticks(np.arange(0, -200, 25))
        #ax[row].set_yticklabels(np.arange(0, -200, 25))
        
        ax[row].set_xlabel("Days relative to time of minimum DST", fontsize = 6)
        ax[row].set_ylabel("DST (nT)", fontsize = 5)
        ax[row].set_title(titles[storm_list], fontsize = 6)
        
        labels = ["a", "b", "c", "d", "e", "f"]
        ax[row].annotate(labels[index],xy=(0, 0.25), xycoords='axes fraction',xytext=(+0.5, -0.5), textcoords='offset fontsize',fontsize=5, verticalalignment='top', fontfamily='serif',bbox=dict(facecolor='0.9', edgecolor='none', pad=1.5))
        index += 1
    fig.suptitle("Dst Superposed Epoch Analysis of Dst Storms cropped to 1 day before epoch and 3 days after epoch", fontsize = 6.5)
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/DST_SEA.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()



def pre_post_epoch_PDF():
    plots = ["Hua", "Walach80_15", "Gabrielse", "Murphy_alt", "Thomas", "Turner", "Echer", "Kataoka"]
    row = 0
    plt.rcParams['xtick.labelsize']= 5
    plt.rcParams['ytick.labelsize']= 5
    fig, ax = plt.subplots(8, 3, sharex = all, sharey = all, figsize=(6,10.2))
    for num in range(0, len(plots)):
        storm_list = plots[num]   
        #print(storm_list, row)
        pre_epoch_data = []
        post_epoch_data = []
        pre_epoch_means = []
        post_epoch_means = []
        pre_epoch_stdevs = []
        post_epoch_stdevs = []
        pre_epoch_stdevs_squared = []
        post_epoch_stdevs_squared = [] 
        
        if storm_list == "Partemies":
            l = 1000
        else:
            l = 75
        
        for value in range(0, l):
            #print(value)
            pre_epoch_filename = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_" + var + "_" + str(value) + "_PRE_EPOCH_prob_dens_shaped.csv"
            pre_data = np.loadtxt(pre_epoch_filename, delimiter = ",", dtype = "float")
            post_epoch_filename = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_" + var + "_" + str(value) + "_POST_EPOCH_prob_dens_shaped.csv"
            post_data = np.loadtxt(post_epoch_filename, delimiter = ",", dtype = "float")
            for k in range(0, len(pre_data)):
                pre_epoch_data.append(pre_data[k])
                post_epoch_data.append(post_data[k])
                #print(k)
            pre_epoch_mean = np.nanmean(pre_epoch_data, axis = 0)
            post_epoch_mean = np.nanmean(post_epoch_data, axis = 0)
            pre_epoch_st_dev = np.nanstd(pre_epoch_data, axis = 0)
            post_epoch_st_dev = np.nanstd(post_epoch_data, axis = 0)
            pre_epoch_stdev_sqrd = pre_epoch_st_dev ** 2
            post_epoch_stdev_sqrd = post_epoch_st_dev ** 2
            pre_epoch_means.append(pre_epoch_mean)
            post_epoch_means.append(post_epoch_mean)
            pre_epoch_stdevs.append(pre_epoch_st_dev)
            post_epoch_stdevs.append(post_epoch_st_dev)
            pre_epoch_stdevs_squared.append(pre_epoch_stdev_sqrd)
            post_epoch_stdevs_squared.append(post_epoch_stdev_sqrd)
        pre_overall_mean = np.nanmean(pre_epoch_means, axis = 0)
        pre_overall_stdev = np.sqrt(((np.sum(pre_epoch_stdevs_squared, axis = 0))/75))
        post_overall_mean = np.nanmean(post_epoch_means, axis = 0)
        post_overall_stdev = np.sqrt(((np.sum(post_epoch_stdevs_squared, axis = 0))/75))
        width = x_axis_ranges[var]
        x = error_x_axis_ranges[var]
        a = 10
        b = -1
        ax[row][0].stairs(pre_overall_mean[a:b], width[a:b], linewidth = 0.8, color = colours[storm_list])
        ax[row][0].set_title(titles[storm_list] + " Pre-Epoch Distribution", fontsize = 5.5)
        ax[row][1].stairs(post_overall_mean[a:b], width[a:b], linewidth = 0.8, color = colours[storm_list])
        ax[row][1].set_title(titles[storm_list] + " Post-Epoch Distribution", fontsize = 5.5)
        ax[row][2].stairs(pre_overall_mean[a:b] + post_overall_mean[a:b], width[a:b], linewidth = 0.8, color = colours[storm_list], label = "Pre-epoch Mean + Post-epoch Mean")
        ax[row][2].stairs(pre_overall_mean[a:b], width[a:b], linewidth = 0.6, color = "grey", linestyle = "dashed", label = "Pre-epoch Mean")
        ax[row][2].stairs(post_overall_mean[a:b], width[a:b], linewidth = 0.6, color = "grey", linestyle = "dotted", label = "Post-epoch Mean")
        ax[row][2].set_title(titles[storm_list] + " Overall Distribution", fontsize = 5.5)
        #ax[row][0].set_xlabel("SYM-H (nT)", fontsize = 5.5)
        #ax[row][0].set_ylabel("Probability Density", fontsize = 5.5)
        row += 1
        
    
    num = 0
    for row in range(0, 8):
        for col in range(0, 3):
            ax[row][col].annotate(labels[num],xy=(0, 0.2), xycoords='axes fraction',xytext=(+0.5, -0.5), textcoords='offset fontsize',fontsize=5, verticalalignment='top', fontfamily='serif',bbox=dict(facecolor='0.9', edgecolor='none', pad=1.5))
            num+= 1

    fig.supxlabel("SYM-H (nT)", fontsize = 7)
    fig.supylabel("Probability Density", fontsize = 7)
    ax[1][2].legend(fontsize = 4.6, loc = "best")
    fig.suptitle("Pre- and Post-Epoch SYM-H Probability Distributions", fontsize = 9)
    #filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/pre_post_PDFs.pdf"
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/pre_post_PDFs_alt_M18.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()



def phase_PDFs():
    plt.rcParams['xtick.labelsize']= 5.5
    plt.rcParams['ytick.labelsize']= 5.5
    fig, ax = plt.subplots(4, 2, sharex = all, sharey = all, figsize=(5,5))
    col = 0
    for storm_list in ["Walach80_15", "Walach80_0"]:
        init_data = []
        main_data = []
        rec_data = []
        init_means = []
        main_means = []
        rec_means = []
        init_stdevs = []
        main_stdevs = []
        rec_stdevs = []
        init_stdevs_squared = []
        main_stdevs_squared = []
        rec_stdevs_squared = []
        
        for value in range(0, 75):
            print(value)
            init_filename = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_" + var + "_" + str(value) + "_INITIAL_prob_dens_shaped.csv"
            init = np.loadtxt(init_filename, delimiter = ",", dtype = "float")
            
            main_filename = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_" + var + "_" + str(value) + "_MAIN_prob_dens_shaped.csv"
            main = np.loadtxt(main_filename, delimiter = ",", dtype = "float")
            
            rec_filename = "../../Data_Files/csv files/Bootstrapping groups/" + storm_list + "_" + var + "_" + str(value) + "_RECOVERY_prob_dens_shaped.csv"
            rec = np.loadtxt(rec_filename, delimiter = ",", dtype = "float")
            
            for k in range(0, len(init)):
                init_data.append(init[k])
                main_data.append(main[k])
                rec_data.append(rec[k])
                print(k)
            init_mean = np.nanmean(init_data, axis = 0)
            main_mean = np.nanmean(main_data, axis = 0)
            rec_mean = np.nanmean(rec_data, axis = 0)
            init_st_dev = np.nanstd(init_data, axis = 0)
            main_st_dev = np.nanstd(main_data, axis = 0)
            rec_st_dev = np.nanstd(rec_data, axis = 0)
            init_stdev_sqrd = init_st_dev ** 2
            main_stdev_sqrd = main_st_dev ** 2
            rec_stdev_sqrd = rec_st_dev ** 2
            
            init_means.append(init_mean)
            main_means.append(main_mean)
            rec_means.append(rec_mean)
            init_stdevs.append(init_st_dev)
            main_stdevs.append(main_st_dev)
            rec_stdevs.append(rec_st_dev)
            init_stdevs_squared.append(init_stdev_sqrd)
            main_stdevs_squared.append(main_stdev_sqrd)
            rec_stdevs_squared.append(rec_stdev_sqrd)


        init_overall_mean = np.nanmean(init_means, axis = 0)
        init_overall_stdev = np.sqrt(((np.sum(init_stdevs_squared, axis = 0))/75))
        
        main_overall_mean = np.nanmean(main_means, axis = 0)
        main_overall_stdev = np.sqrt(((np.sum(main_stdevs_squared, axis = 0))/75))
        
        rec_overall_mean = np.nanmean(rec_means, axis = 0)
        rec_overall_stdev = np.sqrt(((np.sum(rec_stdevs_squared, axis = 0))/75))
         
        width = x_axis_ranges[var]
        x = error_x_axis_ranges[var]

        ax[0][col].stairs(init_overall_mean[4:], width[4:], linewidth = 0.8, color = colours[storm_list])
        ax[0][col].set_title(titles[storm_list] + " Initial Phase Distribution", fontsize = 6.5)
        
        ax[1][col].stairs(main_overall_mean[4:], width[4:], linewidth = 0.8, color = colours[storm_list])
        ax[1][col].set_title(titles[storm_list] + " Main Phase Distribution", fontsize = 6.5)
        
        ax[2][col].stairs(rec_overall_mean[4:], width[4:], linewidth = 0.8, color = colours[storm_list])
        ax[2][col].set_title(titles[storm_list] + " Recovery Phase Distribution", fontsize = 6.5)
        
        ax[3][col].stairs((init_overall_mean + main_overall_mean + rec_overall_mean)[4:], width[4:], linewidth = 0.8, color = colours[storm_list], label = "Overall Distribution")
        ax[3][col].stairs(init_overall_mean[4:], width[4:], linewidth = 0.6, color = "grey", linestyle = "dotted", label = "Initial Phase")
        ax[3][col].stairs(main_overall_mean[4:], width[4:], linewidth = 0.6, color = "grey", linestyle = "dashed", label = "Main Phase")
        ax[3][col].stairs(rec_overall_mean[4:], width[4:], linewidth = 0.6, color = "grey", linestyle = "dashdot", label = "Recovery Phase")
        ax[3][col].set_title(titles[storm_list] + " Overall Distribution", fontsize = 6.5)
        ax[3][col].legend(fontsize = 5, loc = "best")
        

        col += 1
        
    labels = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r"]
    num = 0
    for col in range(0, 2):
        for row in range(0, 4):
            ax[row][col].annotate(labels[num],xy=(0, 0.2), xycoords='axes fraction',xytext=(+0.5, -0.5), textcoords='offset fontsize',fontsize=6, verticalalignment='top', fontfamily='serif',bbox=dict(facecolor='0.9', edgecolor='none', pad=1.5))
            num+= 1
        
    fig.suptitle("SYM-H Probability Distributions of Storm Phases in W19 and W19 (0nT)", fontsize = 7.5)
    fig.supxlabel("SYM-H (nT)", fontsize = 6)
    fig.supylabel("Probability Density", fontsize = 6)
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/Walach_Phases.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()


  

def sunspot_storms():
    cdf_file = cdflib.CDF("..\../Data_Files\OMNI data files/omni2_h0s_mrg1hr_19810101003000_20240703233000.cdf") # opens the .cdf file
    sunspot_data = cdf_file.varget("R", startrec = 0) # gets all the sunspot data from the file
    sunspot_data = sunspot_data.astype("float")
    for i in range (0, len(sunspot_data)): # iterates through each element in the array
        if sunspot_data[i] >= 999: # compares each element to the Fill value
            sunspot_data[i] = "NaN"
    
    
    start = datetime.strptime("26/12/1980", "%d/%m/%Y")
    zerotime = datetime.strptime("1981/01/01 00:00:00", '%Y/%m/%d %H:%M:%S')
    rotation_length = relativedelta(days = 27)
    all_dates = []
    for i in range(0,1000):
        date = start + i*rotation_length
        all_dates.append(date)
    end_time = datetime.strptime("2024/07/04", "%Y/%m/%d") 
    bartels_dates = []
    for i in range(0, len(all_dates)):
        if all_dates[i] < end_time:
            bartels_dates.append(all_dates[i])
    bartels_hours = []
    bartels_mins = []
    for i in range(0,len(bartels_dates)):
        bartels_time = bartels_dates[i]
        diff = bartels_time - zerotime
        bartels_min = diff.total_seconds()/60 # converts the time differences to minutes
        bartels_hours.append(int(bartels_min/60))
        bartels_mins.append(bartels_min)
        
    plt.rcParams['xtick.labelsize']= 3
    plt.rcParams['ytick.labelsize']= 3
    fig, ax = plt.subplots(1, sharex = True, sharey = True, figsize=(5,2))
    
    x = np.arange(datetime(1981,1,1), datetime(2023,5,20), timedelta(days=27)).astype(datetime)
    
    window_length = 15
    tot_sunspot = []        
    for i in range(0, len(bartels_hours) - window_length):
        window_start = bartels_hours[i]
        window_end = bartels_hours[i + window_length]
        tot_sunspot.append(sum(sunspot_data[window_start:window_end]))
    sunspot_lists = ["Hua", "Walach80_15", "Walach50_15", "Gabrielse", "Murphy_alt", "Thomas", "Echer", "Kataoka", "Turner"]
    
    starts_index = {"Murphy_alt" : 204,
                    "Murphy" : 204,
              "Thomas" : 270,
              "Echer" : 1,
              "Turner" : 429,
              "Kataoka" : 221,
              "Walach80_15" : 0,
              "Walach50_15" : 0,
              "Gabrielse" : 366,
              "Hua" : 434,
              "Partemies" : 0}
    ends_index = {"Murphy_alt" : 568,
                  "Murphy" : 568,
            "Thomas" : 445,
            "Echer" : 522,
            "Turner" : 462,
            "Kataoka" : 322,
            "Walach80_15" : 574,
            "Walach50_15" : 574,
            "Gabrielse" : 499,
            "Hua" : 512,
            "Partemies" : 574}

    for storm_list in sunspot_lists:
        tot_window_storms = []
        start = starts_index[storm_list]
        end = ends_index[storm_list]
        epochs = np.genfromtxt(storm_list_epochs[storm_list], delimiter = ",", dtype = "float")
        #print(window_length*24*60)
        for i in range(0, len(bartels_mins) - window_length):
            window_start = bartels_mins[i]
            window_end = bartels_mins[i + window_length]
            tot_storms = 0
            for j in epochs:
                if (j > window_start) and (j < window_end):
                    tot_storms += 1
            tot_window_storms.append(tot_storms)
            #print(tot_storms)
        #print(tot_sunspot[0])
        plot_storms = []
        #print(len(tot_window_storms))
        for i in range(0, len(tot_window_storms)):
            if i < start or i > end:
                if tot_window_storms[i] == 0:
                    plot_storms.append(np.nan)
                else:
                    plot_storms.append(tot_window_storms[i])
            else:
                plot_storms.append(tot_window_storms[i])
        ax.plot(x[15:-15], plot_storms[15:-15], color = colours[storm_list], linewidth = 0.6, alpha = 0.7)
        ax2 = ax.twinx()
        ax2.plot(x[1:], tot_sunspot[1:], color = "grey", linewidth = 0.8, linestyle = "dotted", label = "Total sunspot number per " + str(window_length) + "Bartels rotations", alpha = 0.2)
        
    #labels = [1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020]
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(5, month=1, day=1))
    ax.set_ylabel("Number of storms", fontsize = 4)
    ax.set_xlabel("Time", fontsize = 4)
    ax2.set_ylabel("Sunspot Number", fontsize = 4)
    fig.suptitle("Average number of storms per rolling 15 Bartels rotation window compared to average sunspot number", fontsize = 5)
    custom_lines = [Line2D([0], [0], color= colours["Hua"], alpha = 1), Line2D([0], [0], color= colours["Walach80_15"], alpha = 1), Line2D([0], [0], color= colours["Walach50_15"], alpha = 1), Line2D([0], [0], color= colours["Gabrielse"], alpha = 1), Line2D([0], [0], color= colours["Murphy_alt"], alpha = 1), Line2D([0], [0], color= colours["Thomas"], alpha = 1), Line2D([0], [0], color= colours["Turner"], alpha = 1), Line2D([0], [0], color= colours["Echer"], alpha = 1), Line2D([0], [0], color= colours["Kataoka"], alpha = 1), Line2D([0], [0], color = "grey", linewidth = 0.8, linestyle = "dotted", alpha = 1)]
    #ax.legend(custom_lines, ["H22", "W19", "W19-50", "G19", "M18*", "M18", "Th16", "Tu15", "E11", "K06", "Total Sunspot Number Per Window"], loc = "best", fontsize = 3)
    ax.legend(custom_lines, ["Hua (2022)", "Walach and Grocott (2019)", "-50nT Walach and Grocott (2019)", "Gabrielse (2019)", "Murphy (2018)", "Thomas (2016)", "Turner (2015)", "Echer (2011)", "Kataoka and Miyoshi (2006)", "Total Sunspot Number Per Window"], loc = "best", fontsize = 3)
    #filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/storms_sunspots.pdf"
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/storms_sunspots_all_lists.png"
    fig.tight_layout()
    fig.savefig(filename, dpi = 500)
    plt.close()


  
def correlation_coeffs():
    
    plot_coeffs()
    print("!!!")
    fig.suptitle("Cross Correlation of  storms and average sunspot number per 15 Bartels rotation window", fontsize = 5.5)
    
    ax[0].set_xlabel("Bartels rotations (Days) by which the number of storms were shifted", fontsize = 5)
    ax[0].set_ylabel("Correlation Coefficient", fontsize = 5)
    ax[1].set_xlabel("Bartels rotations (Days) by which the number of storms were shifted", fontsize = 5)
    ax[1].set_ylabel("Correlation Coefficient", fontsize = 5)
    
    custom_lines1 = [Line2D([0], [0], color= colours["Walach80_15"], alpha = 1), Line2D([0], [0], color= colours["Walach50_15"], alpha = 1), Line2D([0], [0], color= colours["Murphy_alt"], alpha = 1), Line2D([0], [0], color= colours["Partemies"], alpha = 1), Line2D([0], [0], color= colours["Echer"], alpha = 1), Line2D([0], [0], color = "grey", linewidth = 0.8, linestyle = "dotted", alpha = 0.3), Line2D([0], [0], color = "black", linewidth = 0.5, alpha = 0.5 )]
    #ax[0].legend(custom_lines1, ["WG19", "WG19-50", "M18", "E11", "Maximum Correlation with Sunspot Number", "Zero"], loc = "best", fontsize = 3)
    ax[0].legend(custom_lines1, ["Walach and Grocott (2019)", "-50nT Walach and Grocott (2019)", "Murphy (2018)", "Partemies (2013)", "Echer (2011)", "Maximum Correlation with Sunspot Number", "Zero"], loc = "best", fontsize = 5)
    
    custom_lines2 = [Line2D([0], [0], color= colours["Hua"], alpha = 1), Line2D([0], [0], color= colours["Gabrielse"], alpha = 1), Line2D([0], [0], color= colours["Thomas"], alpha = 1), Line2D([0], [0], color= colours["Turner"], alpha = 1), Line2D([0], [0], color= colours["Kataoka"], alpha = 1), Line2D([0], [0], color = "grey", linewidth = 0.8, linestyle = "dotted", alpha = 0.3), Line2D([0], [0], color = "black", linewidth = 0.5, alpha = 0.5 )]
    #ax[1].legend(custom_lines2, ["H22", "G19", "Th16", "Tu15", "KM06", "Maximum Correlation with Sunspot Number", "Zero"], loc = "best", fontsize = 3)
    ax[1].legend(custom_lines2, ["Hua (2022)", "Gabrielse (2019)", "Thomas (2016)", "Turner (2015)", "Kataoka and Miyoshi (2006)", "Maximum Correlation with Sunspot Number", "Zero"], loc = "best", fontsize = 5)
    
    x = np.arange((-75), 75, 5)
    ax[0].set_xticks(x, labels = x, rotation = 90)
    ax[1].set_xticks(x, labels = x, rotation = 90)
    x_labels = []
    
    for i in range(0, len(x)):
        if x[i] != 0:
            label = str(x[i]) + " (" + str(x[i] * 27) + ")"
            x_labels.append(label)
        else:
            x_labels.append("0")
        
    ax[0].set_xticklabels(x_labels)
    ax[1].set_xticklabels(x_labels)
    
    ax[0].set_yticks(np.arange(-1, 1.2, 0.2))
    ax[0].axvline(0, color = "black", linewidth = 0.5, alpha = 0.5, zorder = 3)
    ax[1].set_yticks(np.arange(-1, 1.2, 0.2))
    ax[1].axvline(0, color = "black", linewidth = 0.5, alpha = 0.5, zorder = 3)
    
    #filename = "..\Figures/Unorganised\Weeks 50 - 59\smoothed_storms_per_bartels.pdf"
    #filename = "..\Figures/Unorganised\Weeks 50 - 59/Bartels_15_window_sunspots.pdf"
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/correlation_coeffs_all_lists_MV2.pdf"
    
    #filename = "..\Figures/Unorganised\Weeks 60 - 69/Bartels_15_window_sunspots_all_lists.pdf"
    
    fig.tight_layout()
    fig.savefig(filename, dpi = 500)
    plt.close()
  

months = {"Hua": [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6],
           "Walach80_15": [43, 43, 43, 43, 43, 43, 43, 42, 42, 42, 42, 42],
           "Walach50_15": [43, 43, 43, 43, 43, 43, 43, 42, 42, 42, 42, 42],
           "Gabrielse" : [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9],
           "Murphy_alt" : [26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26],
           "Thomas": [13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13],
           "Turner": [3, 3, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3],
           "Echer": [63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63],
           "Kataoka": [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
           "Partemies" : [43, 43, 43, 43, 43, 43, 43, 42, 42, 42, 42, 42]}

def storms_per_month(): # add bootstrapping
    plt.rcParams['xtick.labelsize']= 4
    plt.rcParams['ytick.labelsize']= 5
    plt.rcParams['xtick.major.pad']=0
    fig, ax = plt.subplots(3,3, sharex = all, sharey = all, figsize=(4,4))
    
    index = 0
    
    month_counts = []
    for col in range(0, 3):
        for row in range(0, 3):    
            if index == 10:
                break
            storm_list = lists[index]
            
            print(storm_list)
            if storm_list == "Walach80_15":
                start_times, end_times, epoch_times = get_80nT_storm_times()
            elif storm_list == "Walach50_15":
                start_times, end_times, epoch_times = get_50nT_storm_times()
            elif storm_list == "Murphy_alt":
                start_times, end_times, epoch_times = get_Murphy_alt()
            elif storm_list == "Thomas":
                start_times, end_times, epoch_times = get_Thomas()
            elif storm_list == "Echer":
                start_times, end_times, epoch_times = get_Echer()
            elif storm_list == "Turner":
                start_times, end_times, epoch_times = get_Turner()
            elif storm_list == "Kataoka":
                start_times, end_times, epoch_times = get_Kataoka()
            elif storm_list == "Gabrielse":
                start_times, end_times, epoch_times = get_Gabrielse_times()
            elif storm_list == "Hua":
                start_times, end_times, epoch_times = get_Hua_times()
            elif storm_list == "Partemies":
                start_times, end_times, epoch_times = get_Partemies()
                
            month_distribution = np.zeros(12)
            for b in epoch_times:
                month = b.strftime("%m")
                print(month)
                month_distribution[int(month)-1] += 1
                
            #print(month_distribution)
            
            normalised = []
            """
            lastm = 0  
            months= np.zeros(12)
            for b in range(0, len(epoch_times)):
                month = epoch_times[b].strftime("%m")
                if month != lastm:
                    months[int(month)-1] += 1
                lastm = month"""
                    

            
            for i in range(0, len(month_distribution)):
                print(month_distribution[i], months[storm_list][i])
                normalised.append(month_distribution[i]/months[storm_list][i]) # this normalisation isnt correct
                #normalised.append(month_distribution[i]/max(month_distribution))
            
            month_labels = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
            
            ax[row][col].stairs(normalised, color = colours[storm_list], fill = True, alpha = 0.3)
            ax[row][col].stairs(normalised, color = colours[storm_list])
            ax[row][col].set_xticks(np.arange(0,12))
            ax[row][col].set_xticklabels(month_labels)
            
            ax[row][col].set_title(titles[storm_list], fontsize = 6)
            ax[row][col].annotate(labels[index],xy=(0, 0.2), xycoords='axes fraction',xytext=(+0.5, -0.5), textcoords='offset fontsize',fontsize=5, verticalalignment='top', fontfamily='serif',bbox=dict(facecolor='0.9', edgecolor='none', pad=1.5))
            
            ax[row][col].xaxis.set_tick_params(width=0.5, length = 1.5)
            

            # apply offset transform to all x ticklabels.
            for label in ax[row][col].xaxis.get_majorticklabels():
                dx = 3/72.; dy = 0/72. 
                offset = matplotlib.transforms.ScaledTranslation(dx, dy, fig.dpi_scale_trans)
                label.set_transform(label.get_transform() + offset)
            for j in range(0, 13):
                ax[row][col].axvline(j, color = "grey", linestyle = "dashed", linewidth = 0.1, alpha = 0.5)
            
            index += 1
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/storms_per_month.pdf"

    
    fig.tight_layout()
    fig.savefig(filename)
    plt.close()
    
            

















    
var = "SYM_H"
#walach_SEA()
symH_SEA() # plots Figure 2 DONE
#print("SEA done")
#DST_SEA() # plots Figure 3 DONE
#print("SEA done")
#symH_probability_density() # plots Figure 4 DONE
#pre_post_epoch_PDF() # plots Figure 5? DONE

#phase_PDFs() # plots Figure   DONE
    
#quiet_time_PDFs()  #DONE
    
#sunspot_storms()   

#correlation_coeffs()

#storms_per_month()