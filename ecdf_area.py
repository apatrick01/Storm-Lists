# -*- coding: utf-8 -*-
"""
Created on Mon Jul  7 15:29:13 2025

@author: w23044267
"""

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
from scipy import stats, integrate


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

titles = {"Walach80_0": "WG19 (0nT)",
           "Walach80_15": "WG19",
           "Walach50_0": "WG19-50 (0nT)",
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





lists = ["Hua", "Walach80_15", "Walach80_0", "Walach50_15", "Gabrielse", "Murphy_alt", "Thomas", "Turner", "Echer", "Kataoka"]



def get_raw_data(storm_list):
    cdf_file = cdflib.CDF("..\..\Data_Files\OMNI data files/omni_hros_1min_19810101000000_20231031235900.cdf")
    symh_data = cdf_file.varget("SYM_H", startrec = 0)
    symh_data = symh_data.astype("float")
    for i in range(0, len(symh_data)):
        if symh_data[i] >= 99999:
            symh_data[i] = "NaN"
            
    
    starts = storm_list_starts[storm_list]
    ends = storm_list_ends[storm_list]
    
    start_time = np.genfromtxt(starts, delimiter = ",", dtype = "float") # gets the start and end of the storms in the list from the .csv files
    end_time = np.genfromtxt(ends, delimiter = ",", dtype = "float")
    
    list_data = []
    for i in range(0, len(start_time)):
        #print((start_time[i]), (end_time[i]))
        list_data.append(symh_data[int(start_time[i]):int(end_time[i])])
        
    list_data = list(chain.from_iterable(list_data))
    bg = symh_data[int(start_time[0]):int(end_time[-1])]
        
    return list_data, bg

def crop_data(list_data):
    cropped_data = []
    for i in range(0, len(list_data)):
        if (list_data[i] < -135):
            pass
        elif (list_data[i] > 60):
            pass
        else:
            cropped_data.append(list_data[i])
    return cropped_data


def calc_pairs_area(storm_list1, storm_list2):
    data1, bg1 = get_raw_data(storm_list1)
    data2, bg2 = get_raw_data(storm_list2)
    
    #print(min(data1), max(data1))
    
    crop1 = crop_data(data1)
    crop2 = crop_data(data2)
    
    ecdf1 = stats.ecdf(crop1)
    x1 = ecdf1.cdf.quantiles
    y1 = ecdf1.cdf.probabilities
    
    ecdf2 = stats.ecdf(crop2)
    x2 = ecdf2.cdf.quantiles
    y2 = ecdf2.cdf.probabilities

    #x1, y1, x2, y2 = pad_data(x1, y1, x2, y2)
    #print(len(x1), len(y1), len(x2), len(y2))

    """larger = 0
    #print(len(x1), len(x2))
    fig, ax = plt.subplots(1, sharex = True, sharey = True, figsize=(5,3))
    ax.plot(x1,y1, label = storm_list1)
    ax.plot(x2,y2, label = storm_list2)
    ax.legend()
    plt.show()"""
    
    area1 = integrate.trapezoid(y1, x1)
    area2 = integrate.trapezoid(y2, x2)
    
    #print(area1 - area2)

    #fig, ax = plt.subplots(1, sharex = True, sharey = True, figsize=(5,3))
    #ax.plot(x1,y1, label = storm_list1)
    #ax.plot(x2,y2, label = storm_list2)
    #ax.legend()
    #plt.show()
    value = str(abs(area1 - area2))
    print(value)
    #f.write(storm_list1 + " " + storm_list2 + " : " +  str(abs(area1 - area2)))
    f.write(value)
    f.write("\n")
    
    values.append(abs(area1 - area2))
    
    """
    if len(x1) > len(x2):
        for i in range(0, len(x2)):
            print(x2[i], larger)
            if y1[i] > y2[i]:
                if larger != storm_list1:
                    print(storm_list1 + " : " + str(x1[i]) + str(y1[i]))
                    larger = storm_list1
            else:
                if larger != storm_list2:
                    print(storm_list2 + " : " + str(x1[i]) + str(y1[i]))
                    larger = storm_list2
    else:
        for i in range(0, len(x1)):
            print(x2[i], larger)
            if y1[i] > y2[i]:
                if larger != storm_list1:
                    print(storm_list1 + " : " + str(x1[i]) + str(y1[i]))
                    larger = storm_list1
            else:
                if larger != storm_list2:
                    print(storm_list2 + " : " + str(x1[i]) + str(y1[i]))
                    larger = storm_list2
        """
        
    
    #plt.plot(x1, y1)
    #plt.plot(x2, y2)
    #plt.show()
    
    
    
    
def pad_data(x1, y1, x2, y2):
    #print(len(x1), len(y1))
    #print(len(x2), len(y2))
    #print(x1[0], y1[0], x1[-1], y1[-1])
    #print(x2[0], y2[0], x2[-1], y2[-1])
    
    if x1[0] < x2[0]:
        a = (np.where(x1 == x2[0]))#[0][0]
        b = (np.where(x1 == (x2[0] - 1)))#[0][0]
        c = (np.where(x1 == (x2[0] + 1)))#[0][0]
        #print(a[0][0])
        x2 = np.insert(x2, 0, np.arange(x2[0]-(a[0][0]), x2[0], 1))
        y2 = np.insert(y2, 0, np.full(a[0][0], 0))
        
    elif x2[0] < x1[0]:
        a = (np.where(x2 == x1[0]))#[0][0]
        b = (np.where(x2 == (x1[0] - 1)))#[0][0]
        c = (np.where(x2 == (x1[0] + 1)))#[0][0]
        #print(a[0][0])
        x1 = np.insert(x1, 0, np.arange(x1[0]-a[0][0], x1[0], 1))
        y1 = np.insert(y1, 0, np.full(a[0][0], 0))
    
    if x1[-1] < x2[-1]:
        d = (np.where(x2 == x1[-1]))#[0][0]
        e = (np.where(x2 == (x1[-1] - 1)))#[0][0]
        f = (np.where(x2 == (x1[-1] + 1)))#[0][0]
        #print(str(d[0][0]))
        x1 = np.append(x1, np.arange(x1[-1], x1[-1] + (len(x2) - d[0][0]), 1))
        y1 = np.append(y1, np.full(len(x2) - d[0][0], 1))
        
    elif x2[-1] < x1[-1]:
        d = (np.where(x1 == x2[-1]))#[0][0]
        e = (np.where(x1 == (x2[-1] - 1)))#[0][0]
        f = (np.where(x1 == (x2[-1] + 1)))#[0][0]
        #print(d[0][0])
        x2 = np.append(x2, np.arange(x2[-1], x2[-1] + (len(x1) - d[0][0]), 1))
        y2 = np.append(y2, np.full(len(x1) - d[0][0], 1))
        
    #print(x1[0], y1[0], x1[-1], y1[-1])
    #print(x2[0], y2[0], x2[-1], y2[-1])
    
    #print(len(x1), len(y1))
    
    return x1, y1, x2, y2
    
    #print(x1)
    #print(x2)
    
   
    

    
def area_under_ecdf(storm_list):
    data, bg = get_raw_data(storm_list)
    cropped_data = crop_data(data)
    ecdf = stats.ecdf(cropped_data)
    x = ecdf.cdf.quantiles
    y = ecdf.cdf.probabilities
    ax[col][row].plot(x, y, color = colours[storm_list], alpha = 1, linewidth = 0.8)
    ax[col][row].set_title(titles[storm_list], fontsize = 6.5)
    ax[col][row].set_xticks(np.arange(-135, 75, 25))
    
    area = integrate.trapezoid(y, x)
    areas = [storm_list, area]
    return areas
 

#calc_pairs_area("Hua", "Echer")

lowests = []
highests = []

values = []

f = open("../../ecdf_areas_cropped_data.txt", "w", encoding="utf-8")
done_pairs = []
i = 0
for list_a in lists:
    for list_b in lists:
        #print(list_a, list_b)
        if list_a == list_b:
            pass
        elif [list_a, list_b] in done_pairs:
            #print("u")
            pass
        else:
            done_pairs.append([list_a, list_b])
            done_pairs.append([list_b, list_a])
            print(list_a, list_b)
            calc_pairs_area(list_a, list_b)
            print("\n \n")
            i += 1

f.close()

print(len(values))

#print(max(lowests), min(highests))


filename1 = "../../Data_Files/csv files/Wasserstein_Distances.csv"
values = np.array(values)
values.tofile(filename1, sep = ",")
"""
"""
plt.rcParams['xtick.labelsize']= 5.5
plt.rcParams['ytick.labelsize']= 5.5
fig, ax = plt.subplots(5, 5, sharey = all, figsize=(6,4))   
fig.suptitle("SYM-H Empirical Cumulative Distribution Functions cropped from -135nT to 60nT", fontsize = 9)
fig.supxlabel("SYM-H (nT)", fontsize = 7)
fig.supylabel("ECDF", fontsize = 7)

index = 0
for col in range(0, 2):
    for row in range(0, 5):
        storm_list = lists[index]
        print(storm_list, col, row)
        areas = area_under_ecdf(storm_list)
        print(areas)
        index += 1
    #print(areas)
#custom_lines = [Line2D([0], [0], color= colours["Hua"], alpha = 1), Line2D([0], [0], color= colours["Walach80_15"], alpha = 1), Line2D([0], [0], color= colours["Walach50_15"], alpha = 1), Line2D([0], [0], color= colours["Gabrielse"], alpha = 1), Line2D([0], [0], color= colours["Murphy_alt"], alpha = 1), Line2D([0], [0], color= colours["Thomas"], alpha = 1), Line2D([0], [0], color= colours["Turner"], alpha = 1), Line2D([0], [0], color= colours["Echer"], alpha = 1), Line2D([0], [0], color= colours["Kataoka"], alpha = 1)]   
#ax.legend(custom_lines, ["H22", "W19", "W19-50", "G19", "M18*", "Th16", "Tu15", "E11", "K06"], loc = "right", fontsize = 3)
filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/Supporting Info/ecdfs_all_lists.pdf"
fig.tight_layout()
#fig.savefig(filename, bbox_inches = "tight")
plt.close()