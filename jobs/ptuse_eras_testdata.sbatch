#!/bin/bash
#SBATCH --job-name=ptuse_eras_digifil
#SBATCH --partition=milan
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/ptuse_eras_testdata_%j.log
# feat/psrfits-input Task 7, step 2 inputs: the first 8 PTUSE files (~64 s) of three NGC 1851 observations, one per
# recording era, turned into SIGPROC by digifil as a reference for peasoup's own PSRFITS reader:
#   uhf4k  2026-11-21 J0514-4002E beam  UHF  4096 ch  AABBCRCI  tbin 15.06 us
#   lband  2021-01-15 J0514-4002A       L    4096 ch  INTEN     tbin  9.57 us
#   uhf1k  2021-11-07 J0514-4002A       UHF  1024 ch  AABBCRCI  tbin  9.41 us
# Each: digifil -scloffs -d 1 -b 8 -t 4 (digifil's default 10 s rescaling); uhf1k also -b -32 -I 0 for the 32-bit check.
# digifil is the milan build (dspsr/00e17bc4), hence a CPU job on milan ahead of the GPU job.
# Reads /fred/oz005 only; writes only under /fred/oz500/users/vishnu/dev/testdata/ptuse_eras.
set -u
ulimit -c 0   # no core files in the submission directory
T=/fred/oz500/users/vishnu/dev/testdata/ptuse_eras
mkdir -p $T
declare -A DIR=(
  [uhf4k]=/fred/oz005/search/J0514-4002E/2026-11-21-03:11:20/1/816
  [lband]=/fred/oz005/search/J0514-4002A/2021-01-15-15:00:59/3/1284
  [uhf1k]=/fred/oz005/search/J0514-4002A/2021-11-07-01:48:37/1/816
)
module use /apps/users/pulsar/milan/gcc-11.3.0/modulefiles
module load dspsr/00e17bc4
echo "node $(hostname), $(date), digifil $(command -v digifil)"
dig() {  # dig ERA OUTNAME digifil-args...
  local era=$1 out=$T/$1_$2.fil; shift 2
  local t0=$(date +%s)
  (cd $T && digifil -scloffs -d 1 "$@" -o $out $(cat $T/$era.files) > $out.log 2>&1); local rc=$?
  echo "$out: exit $rc in $(( $(date +%s) - t0 )) s, $(stat -c %s $out) bytes"
}
for era in uhf4k lband uhf1k; do
  ls ${DIR[$era]}/*.sf | sort | head -8 > $T/$era.files
done
dig uhf4k 8bit_t4 -b 8 -t 4 &
dig lband 8bit_t4 -b 8 -t 4 &
dig uhf1k 8bit_t4 -b 8 -t 4 &
wait
dig uhf1k f32_t4 -b -32 -I 0 -t 4
ls -la $T
echo "done $(date)"
