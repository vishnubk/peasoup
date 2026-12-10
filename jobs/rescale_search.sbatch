#!/bin/bash
#SBATCH --job-name=rescale_search
#SBATCH --partition=skylake-gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --tmp=2G
#SBATCH --time=01:30:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/rescale_search_%j.log
# Task 8: search the 16-bit base file and each injected copy (NAMES, "base" = not injected) through the float ->
# 8-bit path (--requantise) in both rescale modes: constant statistics from the first 10 s (--rescale_interval 0) and
# re-measured every 10 s like digifil (--rescale_interval 10). Isolated pulsars, so acceleration 0; DM 18-202 covers
# the injected 20-200. Also dumps the DM 0 time series of the base file in both modes, for the power at 0.1*k Hz.
set -u
ulimit -c 0
NAMES=${NAMES:-base rs1}
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
IMG=$DEV/images/peasoup_dev_f0588b4.sif
COMMIT=${COMMIT:-$(git -C $REPO rev-parse feat/psrfits-input)}
BIN=$DEV/builds/${COMMIT:0:7}/bin/peasoup
T=$DEV/testdata/rescale
OUT=$DEV/validation/rescale_${COMMIT:0:7}
mkdir -p $OUT
INFO=$OUT/info.txt
echo "build $BIN ($COMMIT), node $(hostname), $(date), names: $NAMES" | tee -a $INFO
for name in $NAMES; do
  if [ $name = base ]; then FB=$T/base_16bit.fil; else FB=$T/$name/base_16bit_$name.fil; fi
  for ri in 0 10; do
    R=$OUT/$name/ri$ri
    [ -s $R/overview.xml ] && { echo "$name ri$ri: done before" | tee -a $INFO; continue; }
    mkdir -p $R
    start=$(date +%s)
    $APPT exec --nv -B /fred $IMG $BIN -i $FB --requantise --rescale_interval $ri --dm_start 18 --dm_end 202 \
      -m 6 -n 4 -t 1 --limit 2000 --ram_limit_gb 40 -o $R > $R/peasoup.log 2>&1
    echo "$name ri$ri: exit $? in $(( $(date +%s) - start )) s, $(grep -c '<candidate ' $R/overview.xml 2>/dev/null) candidates" | tee -a $INFO
  done
done
for ri in 0 10; do
  D=$OUT/base/dump_ri$ri
  [ -d $D ] && ls $D/*.dat > /dev/null 2>&1 && continue
  mkdir -p $D
  $APPT exec --nv -B /fred $IMG $BIN -i $T/base_16bit.fil --requantise --rescale_interval $ri --dm_start 0 --dm_end 0 \
    -d $D --nosearch -o $D > $D/peasoup.log 2>&1
  echo "base dump ri$ri: exit $?, $(ls $D/*.dat 2>/dev/null | wc -l) .dat file(s)" | tee -a $INFO
done
echo "done $(date)" | tee -a $INFO
