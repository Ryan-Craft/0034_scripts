## 0034_scripts

#RFI_cleaning

Please note that many of these scripts have hard coded filenames because they are being used on a local machine.

RFIpersistent.psrsh:
a shell script that takes an archive and removes channels which I have identified in the band 3 gmrt data as being
particularly bad using psrchive's zap tools in the psrsh environment.

RFItransient.psrsh:
a shell script which removes transient RFI events using psrchive zapping tools in the psrsh environment

sub-band.sh:
a script which uses psrchive terminal commands to sub-band a folder full of single pulses.

dedisperseandsubband.sh:
a bash script that uses psrchive terminal commands to downscale a single pulse archive to 128 phase bins
and makes sure things are RM corrected etc...

# plots and analysis





