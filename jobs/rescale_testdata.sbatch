#!/bin/bash
#SBATCH --job-name=rescale_testdata
#SBATCH --partition=milan
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --tmp=2G
#SBATCH --time=01:30:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/rescale_testdata_%j.log
# Task 8 base data: 180 s of the 2021-11-07 NGC 1851 UHF observation (1024 ch, 9.41 us, coherently dedispersed at
# DM 52.1) as a 16-bit SIGPROC file, 4x time-scrunched to 37.6 us, total intensity, scales/offsets applied, each channel
# scaled by constants measured over the first 10 s (digifil -I 10 -c; sigma = 5461 levels). See the Task 8 ruling in
# the ledger for why not -I 0 -s. Reads /fred/oz005 only; writes ~10 GB to /fred/oz500/users/vishnu/dev/testdata/rescale.
set -eu
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
PY=/fred/oz418/users/vishnu/singularity_images/presto5_latest.sif
T=$DEV/testdata/rescale
mkdir -p $T
OBS=/fred/oz005/search/J0514-4002A/2021-11-07-01:48:37/1/816
ls $OBS/*.sf | head -24 > $T/base.files
module use /apps/users/pulsar/milan/gcc-11.3.0/modulefiles
module load dspsr/00e17bc4
OUT=$T/base_16bit.fil
if [ ! -s $OUT ]; then
  cd $JOBFS
  rm -f $OUT.part
  digifil -scloffs -d 1 -b 16 -I 10 -c -t 4 -T 180 -o $OUT.part $(cat $T/base.files) > $T/base_16bit.digifil.log 2>&1
  mv $OUT.part $OUT
fi
echo "== $OUT: $(stat -c %s $OUT) bytes"
$APPT exec -B /fred $PY python3 -I $REPO/tests/fil_stats.py check $OUT 2>&1 | grep -v gocryptfs
