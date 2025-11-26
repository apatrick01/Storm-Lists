# -*- coding: utf-8 -*-
"""
Created on Fri Oct  3 14:44:17 2025

@author: w23044267
"""

# storm overlap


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
import seaborn as sns


lists = ["Hua", "Walach80_15", "Walach80_0", "Walach50_15", "Gabrielse", "Murphy_alt", "Thomas", "Turner", "Echer", "Kataoka"]
#lists = ["Kataoka", "Turner"]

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



timespans = {"Walach80_0": [52611.0, 22877279.0],
           "Walach80_15": [52586.0, 22875880.0],
           "Walach50_0": "WG19-50 (0nT)",
           "Walach50_15": [42568.0, 22877279.0],
           "Thomas": [10520718.0, 17326592.0],
           "Murphy": "M18",
           "Murphy_alt" : [7943340.0, 22085880.0],
           "Kataoka": [8606880.0, 12553020.0],
           "Turner": [16696170.0, 17964305.0],
           "Echer": [49260.0, 20302320.0],
           "Gabrielse" : [14244450.0, 19403284.0],
           "Hua" : [16865179.0, 19909802.0],
           "Partemies" : [52586.0, 22875880.0]}



def list_timespans():
    for storm_list in lists:
        start = np.genfromtxt(storm_list_starts[storm_list], delimiter = ",", dtype = "float")
        end = np.genfromtxt(storm_list_ends[storm_list], delimiter = ",", dtype = "float")
        
        print(storm_list, start[0], end[-1])


""" EPOCH OF LIST 2 IS BETWEEN THE START AND END OF LIST 1
percentage_overlaps = []

for storm_list in sunspot_lists:
    overlaps = []
    start = np.genfromtxt(storm_list_starts[storm_list], delimiter = ",", dtype = "float")
    epoch = np.genfromtxt(storm_list_epochs[storm_list], delimiter = ",", dtype = "float")
    end = np.genfromtxt(storm_list_ends[storm_list], delimiter = ",", dtype = "float")
    for list2 in sunspot_lists:
        overlap = 0
        list2_epochs = np.genfromtxt(storm_list_epochs[list2], delimiter = ",", dtype = "float")
        for i in range(0, len(start)):
            storm_start = start[i]
            storm_end = end[i]
            for j in list2_epochs:
                if (j >= storm_start) and (j <= storm_end):
                    overlap += 1
        overlaps.append([storm_list, list2, overlap/len(start)*100])
    percentage_overlaps.append(overlaps)"""

def overlap_whole_lists():
    percentage_overlaps = []
    done_pairs = []
    
    for storm_list in lists:
        overlaps = []
        start = np.genfromtxt(storm_list_starts[storm_list], delimiter = ",", dtype = "float")
        epoch = np.genfromtxt(storm_list_epochs[storm_list], delimiter = ",", dtype = "float")
        end = np.genfromtxt(storm_list_ends[storm_list], delimiter = ",", dtype = "float")
        #print(len(start))
        for list2 in lists:
            print(storm_list, list2)
            overlap = 0
            """if storm_list == list2:
                overlaps.append([storm_list, list2, 1])
                done_pairs.append([storm_list, list2])
            elif [storm_list, list2] in done_pairs:
                #print("u")
                pass
            else:"""
            done_pairs.append([storm_list, list2])
            done_pairs.append([list2, storm_list])
            list2_epochs = np.genfromtxt(storm_list_epochs[list2], delimiter = ",", dtype = "float")
            for i in range(0, len(start)):
                storm_epoch = epoch[i]
                storm_present = 0
                for j in list2_epochs:
                    if (j > storm_epoch - 12*60) and (j < storm_epoch + 12*60):
                        storm_present += 1
                if storm_present > 0:
                    overlap += 1
                        
            percentage_overlaps.append([storm_list, list2, overlap/len(start)*100])
        #percentage_overlaps.append(overlaps)
    return percentage_overlaps
    
    
def cropped_to_shortest_list():
    percentage_overlaps = []
    done_pairs = []
    overlap = 0
    for storm_list in lists:
        overlaps = []
        start = np.genfromtxt(storm_list_starts[storm_list], delimiter = ",", dtype = "float")
        epoch = np.genfromtxt(storm_list_epochs[storm_list], delimiter = ",", dtype = "float")
        end = np.genfromtxt(storm_list_ends[storm_list], delimiter = ",", dtype = "float")
        list1_timespan = timespans[storm_list]
        #print(len(start))
        for list2 in lists:
            print(storm_list, list2)
            #print(overlap)
            window = 0
            list2_timespan = timespans[list2]
            if storm_list == list2:
                #percentage_overlaps.append([storm_list, list2, 100])
                overlap = len(start)
                window = len(start)
                done_pairs.append([storm_list, list2])
            else:
                overlap = 0
                done_pairs.append([storm_list, list2])
                done_pairs.append([list2, storm_list])
                list2_epochs = np.genfromtxt(storm_list_epochs[list2], delimiter = ",", dtype = "float")
                
                if (list1_timespan[0] <= list2_timespan[0]) and (list1_timespan[1] >= list2_timespan[1]):
                    print("a")
                    time0 = list2_timespan[0]
                    time1 = list2_timespan[1]
                    for i in range(0, len(start)):
                        storm_epoch = epoch[i]
                        storm_present = 0
                        if (storm_epoch > time0) and (storm_epoch < time1):
                            window += 1
                            for j in list2_epochs:
                                if (j > storm_epoch - 12*60) and (j < storm_epoch + 12*60):
                                    storm_present += 1
                            if storm_present > 0:
                                overlap += 1
                elif (list1_timespan[0] <= list2_timespan[0]) and (list1_timespan[1] <= list2_timespan[1]):
                    print("b")
                    time0 = list2_timespan[0]
                    time1 = list1_timespan[1]
                    for i in range(0, len(start)):
                        storm_epoch = epoch[i]
                        storm_present = 0
                        if (storm_epoch > time0) and (storm_epoch < time1):
                            window += 1
                            for j in list2_epochs:
                                if (j > storm_epoch - 12*60) and (j < storm_epoch + 12*60):
                                    storm_present += 1
                            if storm_present > 0:
                                overlap += 1
                elif (list2_timespan[0] <= list1_timespan[0]) and (list2_timespan[1] >= list1_timespan[1]):
                    print("c")
                    time0 = list1_timespan[0]
                    time1 = list1_timespan[1]
                    for i in range(0, len(start)):
                        storm_epoch = epoch[i]
                        storm_present = 0
                        if (storm_epoch > time0) and (storm_epoch < time1):
                            window += 1
                            for j in list2_epochs:
                                if (j > storm_epoch - 12*60) and (j < storm_epoch + 12*60):
                                    storm_present += 1
                            if storm_present > 0:
                                overlap += 1
                
                elif (list2_timespan[0] <= list1_timespan[0]) and (list2_timespan[1] <= list1_timespan[1]):
                    print("d")
                    time0 = list1_timespan[0]
                    time1 = list2_timespan[1]
                    for i in range(0, len(start)):
                        storm_epoch = epoch[i]
                        storm_present = 0
                        if (storm_epoch > time0) and (storm_epoch < time1):
                            window += 1
                            for j in list2_epochs:
                                if (j > storm_epoch - 12*60) and (j < storm_epoch + 12*60):
                                    storm_present += 1
                            if storm_present > 0:
                                overlap += 1
                elif (list1_timespan[0] == list2_timespan[0]) and (list1_timespan[1] > list2_timespan[1]):
                    print("e")
                    time0 = list1_timespan[0]
                    time1 = list2_timespan[1]
                    for i in range(0, len(start)):
                        storm_epoch = epoch[i]
                        storm_present = 0
                        if (storm_epoch > time0) and (storm_epoch < time1):
                            window += 1
                            for j in list2_epochs:
                                if (j > storm_epoch - 12*60) and (j < storm_epoch + 12*60):
                                    storm_present += 1
                            if storm_present > 0:
                                overlap += 1
                elif (list1_timespan[0] == list2_timespan[0]) and (list2_timespan[1] > list1_timespan[1]):
                    print("f")
                    time0 = list1_timespan[0]
                    time1 = list1_timespan[1]
                    for i in range(0, len(start)):
                        storm_epoch = epoch[i]
                        storm_present = 0
                        if (storm_epoch > time0) and (storm_epoch < time1):
                            window += 1
                            for j in list2_epochs:
                                if (j > storm_epoch - 12*60) and (j < storm_epoch + 12*60):
                                    storm_present += 1
                            if storm_present > 0:
                                overlap += 1
                else:
                    print("!!!!!")
                    
            if window != 0:
                #print(overlap, window, overlap/window*100)
                pass
            if window > 0:            
                percentage_overlaps.append([storm_list, list2, overlap/window*100])
            else:
                percentage_overlaps.append([storm_list, list2, 0])
    #print(percentage_overlaps)
    return percentage_overlaps
    
    
    
    
def plot_cropped(percentage_overlaps):  
    #print(percentage_overlaps)
    xmin = 0
    xmax = len(lists) - 1
    ymin = 0
    ymax = len(lists) - 1
    
    # set the size of the step for the numpy arrays
    dx = 1
    dy = 1
    
    # make the x and y numpy arrays
    x_init = np.arange(xmin, xmax + 1, dx)
    y_init = np.arange(ymin, ymax + 1, dy)
    
    # make the meshgrid
    xbox, ybox = np.meshgrid(x_init, y_init)
    
    percentages = xbox*ybox*0.0
    notes = [["","","", "","","","","","",""],["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""]]
    print(np.shape(notes))
    
    done = []
    index = 0
    for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            done.append([i, j])
            done.append([j, i])
            print(titles[lists[i]], titles[lists[j]])
            print(i, j)
            #print(percentage_overlaps[index][2])
            percentages[i,j] = float(percentage_overlaps[index][2])
            if percentage_overlaps[index][2] == 0:
                print(percentage_overlaps[index][2])
                notes[j][i] = "No overlap"
                print("$$$$$$$$")
            #percentages[j,i] = float(percentage_overlaps[index][2])
            #print(lists[i], lists[j])
            #print(percentage_overlaps[i][j][2])
            index += 1
    
    """for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            if i == j:
                percentages[i,j] = 100"""
    
    percentages = np.array(percentages)
    
    print(notes)
    percentagesa = np.rot90(percentages)
    
    
    notes= list(zip(*notes[::-1]))
    
    fig, ax = plt.subplots(figsize=(7.5,5.3))
    #sns.heatmap(percentages, cmap="", ax=ax, annot=True, cbar = True)
    im = plt.pcolormesh(xbox, ybox, percentagesa, cmap = "cividis_r")
    cbar = fig.colorbar(im, ax = ax)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_ticks(np.arange(0, 110, 10))
    cbar.set_label("Percentage Overlap", fontsize = 11)
    
    # PERCENTAGE OF THE STORM LIST ON THE Y AXIS THAT OVERLAPS WITH THE LIST ON THE X AXIS
    
    
    #lists = ["Hua", "Walach80_15", "Walach50_15", "Gabrielse", "Murphy_alt", "Thomas", "Turner", "Echer", "Kataoka"]
    labels = []#[""]
    for i in lists:
        labels.append(titles[i])
        
    #labels.append("")
    
    print(labels)
    
    ax.set_xticks(np.arange(0, 10))
    ax.set_xticklabels(labels, fontsize = 6)#5, rotation = 90)
    labels.reverse()
    ax.set_yticks(np.arange(0, 10))
    ax.set_yticklabels(labels, fontsize = 6)
    
    print(ax.get_xticklabels())
    
    index = 0
    #print(percentagesa)
    
    
    for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            try:
                #print(percentages[i][j])
                ax.text(j, i, notes[j][i], ha="center", color = "black", fontsize = 5)
            except KeyError:
                continue
            index += 1

    
    for t in ax.texts:
        #print(t)
        trans = t.get_transform()
        offs = matplotlib.transforms.ScaledTranslation(-0.1, -0.3, matplotlib.transforms.IdentityTransform())
        t.set_transform( offs + trans )
    
    
    for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            try:
                #print(percentages[i][j])
                if percentagesa[i][j] < 50:
                    ax.text(j, i, str(percentagesa[i][j])[:4], ha="center", va="center", color="black", fontsize = 7)
                else:
                    ax.text(j, i, str(percentagesa[i][j])[:4], ha="center", va="center", color="white", fontsize = 7)
            except KeyError:
                continue
            index += 1
    
    
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)
    
    plt.title("Percentage Overlaps", fontsize = 12)
    
    filename = "..\..\Figures/Unorganised\overlap_cropped.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()
    
    

def days_per_overlap():
    days = []
    done_pairs = []
    windows = []
    text_labels = []
    #overlap = 0
    for storm_list in lists:
        overlaps = []
        start = np.genfromtxt(storm_list_starts[storm_list], delimiter = ",", dtype = "float")
        epoch = np.genfromtxt(storm_list_epochs[storm_list], delimiter = ",", dtype = "float")
        end = np.genfromtxt(storm_list_ends[storm_list], delimiter = ",", dtype = "float")
        list1_timespan = timespans[storm_list]
        #print(len(start))
        for list2 in lists:
            #print(storm_list, list2)
            #print(overlap)
            window = 0
            list2_timespan = timespans[list2]
            if storm_list == list2:
                #percentage_overlaps.append([storm_list, list2, 100])
                
                text_labels.append([storm_list, list2, abs(list1_timespan[1] - list1_timespan[0])/(60*24)])
                window = 0
                print(storm_list, "!!!")
                done_pairs.append([storm_list, list2])
            elif list1_timespan[1] < list2_timespan[0]:
                window = 0
                text_labels.append([storm_list, list2, window])
            elif list2_timespan[1] < list1_timespan[0]:
                window = 0
                text_labels.append([storm_list, list2, window])
            else:
                overlap = 0
                done_pairs.append([storm_list, list2])
                done_pairs.append([list2, storm_list])
                list2_epochs = np.genfromtxt(storm_list_epochs[list2], delimiter = ",", dtype = "float")
                
                if (list1_timespan[0] <= list2_timespan[0]) and (list1_timespan[1] >= list2_timespan[1]):
                    time0 = list2_timespan[0]
                    time1 = list2_timespan[1]
                    window = (time1 - time0)/(60*24)
                    #print(time0, time1)
                elif (list1_timespan[0] <= list2_timespan[0]) and (list1_timespan[1] <= list2_timespan[1]):
                    time0 = list2_timespan[0]
                    time1 = list1_timespan[1]
                    window = (time1 - time0)/(60*24)
                    #print(time0, time1)
                elif (list2_timespan[0] <= list1_timespan[0]) and (list2_timespan[1] >= list1_timespan[1]):
                    time0 = list1_timespan[0]
                    time1 = list1_timespan[1]
                    window = (time1 - time0)/(60*24)
                    #print(time0, time1)
                elif (list2_timespan[0] <= list1_timespan[0]) and (list2_timespan[1] <= list1_timespan[1]):
                    time0 = list1_timespan[0]
                    time1 = list2_timespan[1]
                    window = (time1 - time0)/(60*24)
                    #print(time0, time1)
                elif (list1_timespan[0] == list2_timespan[0]) and (list1_timespan[1] > list2_timespan[1]):
                    time0 = list1_timespan[0]
                    time1 = list2_timespan[1]
                    window = (time1 - time0)/(60*24)
                    #print(time0, time1)
                elif (list1_timespan[0] == list2_timespan[0]) and (list2_timespan[1] > list1_timespan[1]):
                    time0 = list1_timespan[0]
                    time1 = list1_timespan[1]
                    window = (time1 - time0)/(60*24)
                    #print(time0, time1)
                elif (list1_timespan[0] > list2_timespan[0]) and (list1_timespan[1] > list2_timespan[1]):
                    window = 0
                    print("333")
                elif (list2_timespan[0] > list1_timespan[0]) and (list2_timespan[1] > list1_timespan[1]):
                    window = 0
                    print("333")
                else:
                    print("!!!!!")
                text_labels.append([storm_list, list2, abs(window)])
            #print(storm_list, list2, abs(window))    
            days.append([storm_list, list2, abs(window)])
            windows.append(abs(window))
            
    
    print(np.shape(days))
    xmin = 0
    xmax = 9
    ymin = 0
    ymax = 9
    
    # set the size of the step for the numpy arrays
    dx = 1
    dy = 1
    
    # make the x and y numpy arrays
    x_init = np.arange(xmin, xmax + 1, dx)
    y_init = np.arange(ymin, ymax + 1, dy)
    
    # make the meshgrid
    xbox, ybox = np.meshgrid(x_init, y_init)
    
    overlaps = xbox*ybox*0
    #notes = [["","","", "","","","","","",""],["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""], ["","","", "","","","","","",""]]
    #print(np.shape(notes))
    
    print(np.shape(overlaps))
    values = xbox*ybox*0
    
    print(np.shape(text_labels))
    
    done = []
    index = 0
    for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            done.append([i, j])
            done.append([j, i])
            #print(titles[lists[i]], titles[lists[j]])
            #print(i, j, index)
            #print(percentage_overlaps[index][2])
            overlaps[i,j] = float(days[index][2])
            values[i,j] = text_labels[index][2]
            #print(days[index][2])
            #if days[index][2] == 0:
                #print(days[index][2])
                #notes[j][i] = "No overlap"
                #print("$$$$$$$$")
            #percentages[j,i] = float(percentage_overlaps[index][2])
            #print(lists[i], lists[j])
            #print(percentage_overlaps[i][j][2])
            index += 1
    
    """for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            if i == j:
                percentages[i,j] = 100"""
    
    overlaps = np.array(overlaps)
    
    print(overlaps)
    overlapsa = np.rot90(overlaps)
    
    values = list(reversed(list(zip(*values[::]))))
    
    max_window = max(windows)
    print(max_window)
    
    #notes= list(zip(*notes[::-1]))
    
    fig, ax = plt.subplots(figsize=(7.5,5.3))
    #sns.heatmap(percentages, cmap="", ax=ax, annot=True, cbar = True)
    im = plt.pcolormesh(xbox, ybox, overlapsa, cmap = "cividis")
    cbar = fig.colorbar(im, ax = ax)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_ticks(np.arange(0, 16000, 1000))
    cbar.set_label("Days in Overlap", fontsize = 11)
    
    # PERCENTAGE OF THE STORM LIST ON THE Y AXIS THAT OVERLAPS WITH THE LIST ON THE X AXIS
    
    
    #lists = ["Hua", "Walach80_15", "Walach50_15", "Gabrielse", "Murphy_alt", "Thomas", "Turner", "Echer", "Kataoka"]
    labels = []#[""]
    for i in lists:
        labels.append(titles[i])
        
    #labels.append("")
    
    #print(labels)
    
    
    
    for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            try:
                #print(percentages[i][j])
                if overlapsa[i][j] > 5000:
                    ax.text(j, i, str(values[i][j])[:5], ha="center", va="center", color="black", fontsize = 6)
                else:
                    ax.text(j, i, str(values[i][j])[:5], ha="center", va="center", color="white", fontsize = 6)
            except KeyError:
                continue
            index += 1
    
    
    ax.set_xticks(np.arange(0, 10))
    ax.set_xticklabels(labels, fontsize = 7)#5, rotation = 90)
    labels.reverse()
    ax.set_yticks(np.arange(0, 10))
    ax.set_yticklabels(labels, fontsize = 7)
    
    #print(ax.get_xticklabels())

    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)
    
    plt.title("Days in Overlap", fontsize = 12)
    
    filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/overlap_days.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()












    
def plot(percentage_overlaps):
    print(percentage_overlaps)
    xmin = 0
    xmax = len(lists) - 1
    ymin = 0
    ymax = len(lists) - 1
    
    # set the size of the step for the numpy arrays
    dx = 1
    dy = 1
    
    # make the x and y numpy arrays
    x_init = np.arange(xmin, xmax + 1, dx)
    y_init = np.arange(ymin, ymax + 1, dy)
    
    # make the meshgrid
    xbox, ybox = np.meshgrid(x_init, y_init)
    
    percentages = xbox*ybox*0.0
    

    index = 0
    for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            #print(i, j)
            percentages[i,j] = float(percentage_overlaps[index][2])
            #percentages[j,i] = float(percentage_overlaps[index][2])
            #print(lists[i], lists[j])
            #print(percentage_overlaps[i][j][2])
            #print(index)
            index += 1
    
    """for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            if i == j:
                percentages[i,j] = 100"""
    
    percentages = np.array(percentages)
    
    
    percentagesa = np.rot90(percentages)
    
    
    fig, ax = plt.subplots(figsize=(7.5,5.3))
    #sns.heatmap(percentages, cmap="", ax=ax, annot=True, cbar = True)
    im = plt.pcolormesh(xbox, ybox, percentagesa, cmap = "cividis")
    cbar = fig.colorbar(im, ax = ax)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_ticks(np.arange(0, 110, 10))
    cbar.set_label("Percentage Overlap", fontsize = 11)
    
    # PERCENTAGE OF THE STORM LIST ON THE Y AXIS THAT OVERLAPS WITH THE LIST ON THE X AXIS
    
    
    #lists = ["Hua", "Walach80_15", "Walach50_15", "Gabrielse", "Murphy_alt", "Thomas", "Turner", "Echer", "Kataoka"]
    labels = [""]
    for i in lists:
        labels.append(titles[i])
        
    
        
    labels.append("")
    #ax.set_xticks(np.arange(0, 9))
    ax.set_xticklabels(labels, fontsize = 9)#5, rotation = 90)
    labels.reverse()
    #ax.set_yticks(np.arange(0, 9))
    ax.set_yticklabels(labels, fontsize = 9)
    
    index = 0
    #print(percentagesa)
    
    for i in range(0, np.shape(ybox)[0]):
        for j in range(0, np.shape(xbox)[1]):
            try:
                #print(percentages[i][j])
                if percentagesa[i][j] > 25:
                    ax.text(j, i, str(percentagesa[i][j])[:4], ha="center", va="center", color="black", fontsize = 7)
                else:
                    ax.text(j, i, str(percentagesa[i][j])[:4], ha="center", va="center", color="white", fontsize = 7)
            except KeyError:
                continue
            index += 1
    
    
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)
    
    plt.title("Percentage Overlaps", fontsize = 12)
    
    filename = "..\..\Figures/Unorganised\overlap_all_time.pdf"
    fig.tight_layout()
    fig.savefig(filename, bbox_inches = "tight")
    plt.close()
    
    
    

#percentage_overlaps = cropped_to_shortest_list()
#percentage_overlaps = overlap_whole_lists()
#plot(percentage_overlaps)    
    
#percentage_overlaps = cropped_to_shortest_list()
#plot_cropped(percentage_overlaps)
    
days_per_overlap()
    
    
#list_timespans()
    
    
    
    