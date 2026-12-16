#!/bin/bash

# Auth: Ryan Craft
# Updated: 12th March 2025
#
# Description:
# Partly incomplete code which takes single pulses and splits them into sub-bands
# It is important that dedispersion happens before sub-banding otherwise the average profiles
# will be shifted relative to different sub-bands due to the PSRCHIVE dedipsersion algorithm.
#
# Later implementation should also take sub-banded single pulses and collate them into 
# archives for further processing
#

base="J0034-0721_bm1_pa_500_200_32_13sep2023_TI."
echo $base
cwd=$(pwd)

start=$(date +%s)

for i in 3
do
        currentdir=$base$i"_single"
	cd $currentdir
	echo "Entered:: " $currentdir
	
	if ! test -d "sub-bands/"; then
                echo "DIR: sub-bands  does not exist"
                mkdir "sub-bands/"
        fi
	echo "commands..."
	# you need to pre-dedisperse all of the files first
	pam -D -e "zapD" -u "sub-bands" "pulse_*.zap"

	cd "sub-bands"
	psrsplit -n 1 -c 512  "pulse_*.zapD"
	
	mkdir "fscrunch"
	
	pam -e zapF -u fscrunch/ -F "pulse_*.000?_0000.zapD"
	cd ..

	wait
        cd ..

	# later implementation:
	# psradd pulse_*.0000_0000.zapF -o J0034-0721_bm1_pa_500_200_32_13sep2023_TI.0_single.0000.zap
	# psrconv -e fits J0034-0721_bm1_pa_500_200_32_13sep2023_TI.0_single.000*.zap
	# pmod -rot 0.4 -ext rot J0034-0721_bm1_pa_500_200_32_13sep2023_TI.0_single.000*.fits
	# pdv -tK J0034-0721_bm1_pa_500_200_32_13sep2023_TI.0_single.0000.rot > J0034-0721_bm1_pa_500_200_32_13sep2023_TI.0_single.0000.pdv
	#


done
end=$(date +%s)
echo "Elapsed Time for dedisperse and sub-banding::  $(($end - $start)) seconds"

