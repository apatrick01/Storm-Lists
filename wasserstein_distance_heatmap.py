# -*- coding: utf-8 -*-
"""
Created on Mon Aug 18 11:44:54 2025

@author: w23044267
"""
import matplotlib.pyplot as plt 
import numpy as np
from matplotlib import ticker, cm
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
           "Partamies" : "P13"}

#plots a heatmap of the Wasserstein distances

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

distances = xbox*ybox*0.0

#print(distances)

done = []
filename = "../../ecdf_areas_cropped_data.txt"
f = open(filename, "r", encoding="utf-8")
#print(f)
values = []
k = 0
for line in f:
    print(k)
    try:
        values.append(line[:-2])
        k+=1
        #print(line)
    except:
        print("QQQ")
        pass
f.close()

print(len(values))
print(np.shape(distances))

index = 0

for i in range(0, np.shape(ybox)[0]):
    for j in range(0, np.shape(xbox)[1]):
        if i == j:
            pass
        else:
            if [i, j] in done:
                pass
            else:
                #print(index)
                done.append([i, j])
                done.append([j, i])
                print(i, j, values[index])
                distances[i, j] = float(values[index])
                distances[j, i] = float(values[index])
                index += 1

print(distances)

distances = np.array(distances)
distances = np.rot90(distances)





fig, ax = plt.subplots(figsize=(7.5,5.3))
im = plt.pcolormesh(xbox, ybox, distances, cmap = "cividis")
cbar = fig.colorbar(im, ax = ax)
cbar.ax.tick_params(labelsize=10)
cbar.set_ticks(np.arange(0, 22, 2.5))
cbar.set_label("Wasserstein Distance", fontsize = 11)

ax.set_xticks(np.arange(0, 10))
ax.set_yticks(np.arange(0, 10))

lists = ["Hua", "Walach80_15", "Walach80_0", "Walach50_15", "Gabrielse", "Murphy_alt", "Thomas", "Turner", "Echer", "Kataoka"]
labels = []
for i in lists:
    labels.append(titles[i])
    
#labels.append("")

ax.set_xticklabels(labels, fontsize = 6)#), rotation = 90)
labels.reverse()
ax.set_yticklabels(labels, fontsize = 6)


ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)

plt.title("Wasserstein Distances", fontsize = 12)

filename = "../../../../Documents/Admin/My Papers/Paper 1/Paper 1 Figures/Final Plots/wasserstein_heatmap_viridis.pdf"
fig.tight_layout()
fig.savefig(filename, bbox_inches = "tight")
plt.close()
    
