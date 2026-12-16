#!/bin/bash

# Auth: Ryan Craft
# Updated: 12th March 2025
#
# Description:
# Converts a single pulse archive with large number of phase bins into 128 bins of phase
# this is done so that single archives of thousands of pulses can be formed (psradd step)
# which fit into RAM.


for i in 1
do
	cd "scan${i}/zapped/"
	echo "Entering: " $(pwd)

	# Dedisperse the single pulses which have already been zapped and RM corrected
	pam -e zapD --setnbin=1024 -D pulse_*.zap

	# frequency sub-band before RM correction
	psrsplit -c 512 pulse_*.zapD

	# pull rm value from a file called rm.txt which just contains a float
	RM=$(cat rm.txt)
	echo $RM
	pam -e zapDRM --RM $RM -R $RM --setnbin=1024 pulse_*.*_0000.zapD
	

	#check for RM corrected and subbanded folder
	currentdir=$(pwd)
        if ! test -d $cwd"/"$currentdir"/RM_subband"; then
                echo "DIR: $cwd"/"$currentdir does not exist. Making it."
                mkdir "RM_subband"
        fi

	mv *.zapDRM RM_subband

	cd RM_subband

	#psradd loop
	for j in 0 1 2 3
	do
		psradd -o "subband${i}.ar" "*.000${i}_0000.zapDRM"

	done

	
done
