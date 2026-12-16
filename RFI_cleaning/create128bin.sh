#!/bin/bash

# Auth: Ryan Craft
# Updated: 12th March 2025
#
# Description:
# Converts a single pulse archive with large number of phase bins into 128 bins of phase
# this is done so that single archives of thousands of pulses can be formed (psradd step)
# which fit into RAM.

basedir=$(pwd)

for i in 0
do
    cd "$basedir/scan${i}/ar/" || { echo "Missing scan${i}/ar"; continue; }
    echo "Entering: $(pwd)"

    pam -e 128bin --setnbin=128 pulse_*.ar

    # check to see if a 128bin folder exists one level up (scanX/128bin)
    parentdir=".."
	bindir="$parentdir/128bin"

    echo $bindir

    if [ ! -d $bindir ]; then
        echo "Creating: $bindir"
        mkdir $bindir
    fi

    # move the files up into scanX/128bin/
    mv pulse_*.128bin $bindir

    # combine them inside scanX/128bin
    cd $bindir || continue
    psradd -o "scan${i}_128bin.ar" *.128bin

    # return to base dir
    cd "$basedir"
done
