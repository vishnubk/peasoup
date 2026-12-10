#!/bin/bash
#SBATCH --job-name=peasoup_ascband
#SBATCH --partition=skylake-gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/ascending_band_test_%j.log
# A SIGPROC file stored low to high (foff > 0): stock peasoup hands it to dedisp, which forces df = -|df| and so
# disperses the wrong way; the new reader reverses the channels first. Same 10 s of J0437-4715 (PTUSE, 512 ch,
# DM 2.64), made by jobs/ascending_band_data.sbatch as a digifil 8-bit file (high to low) and its flipped copy:
#   stock on desc (reference) | stock on asc (old, wrong) | dev on asc (new) | dev on desc (stock path, identical)
set -u
ulimit -c 0
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
IMG=$DEV/images/peasoup_dev_f0588b4.sif
COMMIT=${COMMIT:-$(git -C $REPO rev-parse feat/psrfits-input)}
TAG=${COMMIT:0:7}
DEVBIN=$DEV/builds/$TAG/bin/peasoup
T=$DEV/testdata/j0437
OUT=$DEV/validation/ascband_$TAG
mkdir -p $OUT
INFO=$OUT/info.txt
echo "dev build $DEVBIN ($COMMIT), node $(hostname), $(date)" | tee -a $INFO
run() {  # run NAME BINARY INPUT
  mkdir -p $OUT/$1
  $APPT exec --nv -B /fred $IMG $2 -i $3 --dm_start 0 --dm_end 10 -m 6 -n 4 -t 1 --limit 500 -o $OUT/$1 \
    > $OUT/$1/peasoup.log 2>&1
  echo "$1: exit $?" | tee -a $INFO
}
run stock_desc peasoup_stock $T/j0437_desc.fil
run stock_asc peasoup_stock $T/j0437_asc.fil
run dev_asc $DEVBIN $T/j0437_asc.fil
run dev_desc $DEVBIN $T/j0437_desc.fil
for r in stock_desc stock_asc dev_asc dev_desc; do   # J0437-4715: P = 5.757 ms, DM 2.64
  echo "  $r J0437: $(python3 -I $REPO/tests/find_candidate.py $OUT/$r/overview.xml --period 0.0057575 --tol 1e-3 --harmonics 1)" | tee -a $INFO
done
echo "  stock_desc vs dev_desc (candidates): $(python3 -I $REPO/tests/compare_overview.py --candidates $OUT/stock_desc/overview.xml $OUT/dev_desc/overview.xml | head -1)" | tee -a $INFO
echo "  stock_desc vs dev_asc (same pulsar): $(python3 -I $REPO/tests/pulsar_snr_compare.py $OUT/dev_asc/overview.xml $OUT/stock_desc/overview.xml --pmin 0.005 --pmax 0.0065 | tr '\n' ' ')" | tee -a $INFO
grep -m2 -E '^Input:' $OUT/dev_asc/peasoup.log | tee -a $INFO
echo "done $(date)" | tee -a $INFO
