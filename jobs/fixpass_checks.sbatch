#!/bin/bash
#SBATCH --job-name=peasoup_fixpass
#SBATCH --partition=skylake-gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --tmp=5G
#SBATCH --time=00:40:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/fixpass_checks_%j.log
# Checks for the fixes after fable_peasoup's review of 4e513a0, on real files, OLD build vs NEW build:
#   error during the run (--ram_limit_gb tiny): OLD aborts (134), NEW exits 1 with "Error: ..."
#   --downsamp -1, a stray word after -i, a header-only file in a join, a truncated PTUSE file: NEW exits 1, says why
#   --downsamp 7 on 1044480 samples: NEW says it leaves out 3 samples and still finds J0437
#   stock path unchanged: OLD and NEW candidates identical on the J0437 high-to-low file
# Reads /fred/oz005 (one PTUSE file, first 1 GB copied to $JOBFS); writes under /fred/oz500/users/vishnu/dev only.
set -u
ulimit -c 0
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
IMG=$DEV/images/peasoup_dev_f0588b4.sif
COMMIT=${COMMIT:-$(git -C $REPO rev-parse feat/psrfits-input)}
TAG=${COMMIT:0:7}
NEW=$DEV/builds/$TAG/bin/peasoup
OLD=$DEV/builds/${OLD_TAG:-e522353}/bin/peasoup
J=$DEV/testdata/j0437/j0437_desc.fil
PTUSE=$(head -1 $DEV/testdata/ptuse_eras/uhf1k.files)
OUT=$DEV/validation/fixpass_$TAG
mkdir -p $OUT
INFO=$OUT/info.txt
SCR=${JOBFS:-/tmp}
echo "NEW $NEW ($COMMIT), OLD $OLD, node $(hostname), $(date)" | tee -a $INFO
SEARCH="--dm_start 0 --dm_end 10 -m 6 -n 4 -t 1 --limit 500"

check() {  # check NAME BINARY ARGS... : record exit status and the first "Error" line
  local name=$1 bin=$2; shift 2
  mkdir -p $OUT/$name
  $APPT exec --nv -B /fred $IMG $bin "$@" -o $OUT/$name > $OUT/$name/peasoup.log 2>&1
  local rc=$?
  echo "$name: exit $rc | $(grep -m1 -iE 'error|abort|terminate' $OUT/$name/peasoup.log | cut -c1-230)" | tee -a $INFO
}

check old_ramlimit  $OLD -i $J $SEARCH --ram_limit_gb 1e-9
check new_ramlimit  $NEW -i $J $SEARCH --ram_limit_gb 1e-9
check new_downsamp_neg $NEW -i $J $SEARCH --downsamp -1
check new_stray_word   $NEW -i $J 8 $SEARCH

HDRLEN=$(grep -abo HEADER_END $J | head -1 | cut -d: -f1)
head -c $((HDRLEN + 10)) $J > $SCR/header_only.fil
check new_header_only $NEW -i $J $SCR/header_only.fil --cont $SEARCH

head -c 1000000000 $PTUSE > $SCR/cut.sf
check new_truncated $NEW -i $SCR/cut.sf --dm_start 50 --dm_end 54 -m 6 -n 4 -t 1 --limit 100 --downsamp 4
check old_truncated $OLD -i $SCR/cut.sf --dm_start 50 --dm_end 54 -m 6 -n 4 -t 1 --limit 100 --downsamp 4

check new_downsamp7 $NEW -i $J $SEARCH --downsamp 7
echo "  new_downsamp7: $(grep -m1 'leaves out' $OUT/new_downsamp7/peasoup.log)" | tee -a $INFO
echo "  new_downsamp7 J0437: $(python3 -I $REPO/tests/find_candidate.py $OUT/new_downsamp7/overview.xml --period 0.0057575 --tol 1e-3 --harmonics 1)" | tee -a $INFO

check old_stock $OLD -i $J $SEARCH
check new_stock $NEW -i $J $SEARCH
echo "  old_stock vs new_stock (candidates): $(python3 -I $REPO/tests/compare_overview.py --candidates $OUT/old_stock/overview.xml $OUT/new_stock/overview.xml | head -1)" | tee -a $INFO
echo "done $(date)" | tee -a $INFO
