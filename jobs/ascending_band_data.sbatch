#!/bin/bash
#SBATCH --job-name=ascband_data
#SBATCH --partition=milan
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/ascending_band_data_%j.log
# Input for jobs/ascending_band_test.sbatch: 10 s of J0437-4715 (one PTUSE file) as a digifil 8-bit filterbank stored
# high to low, and a copy with the channels reversed (stored low to high, foff > 0) made by tests/split_sigproc.py flip.
# Reads /fred/oz005 only; writes only under /fred/oz500/users/vishnu/dev/testdata/j0437.
set -u
ulimit -c 0
DEV=/fred/oz500/users/vishnu/dev
T=$DEV/testdata/j0437
mkdir -p $T
SF=/fred/oz005/search/J0437-4715/2019-03-26-16:30:15/2/1070/2019-03-26-16:30:15.sf
module use /apps/users/pulsar/milan/gcc-11.3.0/modulefiles
module load dspsr/00e17bc4
(cd $T && digifil -scloffs -d 1 -b 8 -o $T/j0437_desc.fil $SF > $T/j0437_desc.fil.log 2>&1); echo "digifil exit $?"
/apps/system/software/apptainer/latest/bin/apptainer exec -B /fred /fred/oz418/users/vishnu/singularity_images/presto5_latest.sif \
  python3 -I $DEV/peasoup/tests/split_sigproc.py flip $T/j0437_desc.fil $T/j0437_asc.fil
ls -la $T
