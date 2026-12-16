#
# Author: Ryan Craft
# Last Update: 17/07/2024 @ 2:23 pm
#
# Dependencies: numpy
#
#


# make imports
import numpy as np
import sys
import pandas as pd
import os
import time


# try to open source "psh" file using command line argument
# src_file argument must be like /scratch/rcraft/datafile/archivename.psh
try:
    src_file = sys.argv[1]
    
    # get folder of file which  contains single pulses
    directory = src_file.rsplit("/", 1)[0]
    
    print("directory: ", directory)
    print("psrshell file: ", src_file)

    operations = pd.read_csv(src_file, sep=' ', skiprows=[0,1,2], header=None, names=["zap","operation","location"])

    print(operations)

    files_list = []
    # need to get a list of filenames from the directory of interest

    for i in os.listdir(directory):
        if i.endswith(".ar"):
            files_list.append(i)
    print(files_list)



except FileNotFoundError:
    print("\nFile not found.\n")


# create dataframe holding files as subints and containing all relevent operations to perform on that subint

df = pd.DataFrame(columns=["File","Zap Subint","Zap Chans"])

df.loc[:,"File"] = files_list

df["Zap Chans"] = np.empty((len(df),0)).tolist()


# printing this the file names are all out of order. I dont know exactly why they would be out of order in this way, but they
# are. So we need to use pandas to organise them from smallest to largest pulse_<number>


df = df.sort_values(by=["File"], ignore_index=True)

print("\n Sorted DF:\n",df)

# now that all of the file names have been correctly indexed

chans_2_zap = []

start = time.time()

for row in operations.iterrows():
    #print(row[1])

    if row[1].loc["operation"] == "subint":
        #write "True" into row 7 of df, column zap subint
        location = int(row[1].loc["location"])
        #print(df.iloc[location].loc["Zap Subint"])
        df.at[location, "Zap Subint"] = 1

    elif row[1].loc["operation"] == "such":
        #write to specific row which channel to be zapped
        loc_string = row[1].loc["location"]
        loc_list = loc_string.split(",")
        df.iloc[int(loc_list[0])].loc["Zap Chans"].append(loc_list[1])


    elif row[1].loc["operation"] == "chan":
        
        # add to each field the channels to be zapped
        chans_2_zap.append(row[1].loc["location"])


# use the lists of chans to add to each df row

# every archive should zap these chans
for i in range(0,len(df)):
    df.iloc[i].loc["Zap Chans"].extend(chans_2_zap)    


print("\n Filled:\n",df)

# dataframe csv exports could keep a record of each processing load with unique name string
df.to_csv(directory+"df.csv")


# use the dataframe to perform paz commands
for row in df.iterrows():
    
    filename = row[1].loc["File"]
    chans = " ".join(row[1].loc["Zap Chans"])
    #print(chans)
    zapsubint = row[1].loc["Zap Subint"]

    wd = directory + "/" + filename
    print('paz -e zap -z ' + '"' + chans + '" ' + wd)
    os.system('paz -e zap -z ' + '"' + chans + '" ' + wd)

    if zapsubint == 1:
        print('paz -e zap -w 0 ' + wd)
        os.system('paz -e zap -w 0 ' + wd)
end = time.time()

### Approximate Wall Time
print("\n Elapsed Time ::: ", end - start, " sec.")
































