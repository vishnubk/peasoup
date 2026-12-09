#!/bin/bash
#SBATCH --job-name=peasoup_splitjoin
#SBATCH --partition=skylake-gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --tmp=50G
#SBATCH --time=01:30:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/validate_split_join_%j.log
# feat/psrfits-input Task 7, step 1 and the SIGPROC half of spec test 6 (killfile). Real SIGPROC beams cut into 3
# time-contiguous files with tests/split_sigproc.py; every comparison uses the same --nsamples on both sides, because the
# stock reader (one file) rounds a sub-byte file's sample count down to a multiple of 8/nbits/(nchans*nbits/8) while
# the multi-file reader counts exactly (see the ledger FINDING), so without it the two would see different lengths.
#   LowLat 2-bit (masked once), -k alwayskillfile:  -i whole  vs  -i p1 p2 p3            -> identical candidates
#   PMPS 1-bit, -k kill2:                           -i whole  vs  -i p1 p2 p3            -> identical candidates
#                                                   -i p1 p3 (gap)                        -> exit 1, "not contiguous"
#                                                   -i p1 p3 --cont                       -> runs
#                                                   -i whole --downsamp 2  vs  -i ds2.fil -> identical candidates
#     (ds2.fil = split_sigproc.py downsample --factor 2, read by the stock reader, so the killfile is applied to the
#      same channels of an independently downsampled copy)
set -u
ulimit -c 0   # no core files in the submission directory
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
IMG=$DEV/images/peasoup_dev_f0588b4.sif
PRESTO_IMG=/fred/oz418/users/vishnu/singularity_images/presto5_latest.sif   # python3 + numpy for the splitter
COMMIT=${COMMIT:-$(git -C $REPO rev-parse feat/psrfits-input)}
TAG=${COMMIT:0:7}
DEVBIN=$DEV/builds/$TAG/bin/peasoup
OUT=$DEV/validation/splitjoin_$TAG
TMP=${JOBFS:-/tmp}/splitjoin
mkdir -p $OUT $TMP
PARTS=${PARTS:-lowlat pmps}   # e.g. PARTS=lowlat to rerun one dataset
INFO=$OUT/info.txt
SPLIT="$APPT exec -B /fred -B $TMP $PRESTO_IMG python3 -I $REPO/tests/split_sigproc.py"
echo "dev build $DEVBIN ($COMMIT), node $(hostname), $(date)" | tee -a $INFO   # append: reruns of one part keep earlier results

run() {  # run DATASET TAG args...   (dev binary)
  local ds=$1 tag=$2; shift 2
  mkdir -p $OUT/$ds/$tag
  local t0=$(date +%s)
  $APPT exec --nv -B /fred -B $TMP $IMG $DEVBIN "$@" -o $OUT/$ds/$tag > $OUT/$ds/$tag/peasoup.log 2>&1
  local rc=$?
  echo "$ds $tag: exit $rc in $(( $(date +%s) - t0 )) s" | tee -a $INFO
  return $rc
}
same() {  # same DATASET TAG_A TAG_B
  echo "$1 $2 vs $3 (candidates): $(python3 -I $REPO/tests/compare_overview.py --candidates $OUT/$1/$2/overview.xml $OUT/$1/$3/overview.xml | head -3)" | tee -a $INFO
}

# ---- 2-bit LowLat beam, masked once with filedit (as in the identity job)
if [[ " $PARTS " == *" lowlat "* ]]; then
UTC=2013-04-01-15:35:14; BEAM=03; DATA=/fred/oz002/surveys/HTRU/lowlat
SIGPROC_IMG=/fred/oz002/vishnu/LOWLAT/template_bank_cpu_pipeline_new.simg
cp $DATA/$UTC/$BEAM/$UTC.fil.gz $TMP/ && gunzip -f $TMP/$UTC.fil.gz && chmod u+w $TMP/$UTC.fil
gunzip -c $DATA/$UTC/$BEAM/rfi.mask.gz > $TMP/m.mask
$APPT exec -B $TMP $SIGPROC_IMG sh -c "cd $TMP && \$SIGPROC/filedit -k m.mask $UTC.fil" > $OUT/lowlat_filedit.log 2>&1
$SPLIT split $TMP/$UTC.fil $TMP/ll --parts 3 | tee -a $INFO
BIRD=/fred/oz002/rsengar/LOWLAT/lowlat_birdies/full_birdies_list/$UTC.birdies
LL="--nsamples 67108864 --dm_start 208.3 --dm_end 241.1 --dm_tol 1.1 --dm_pulse_width 64 -m 6.0 -n 5 --acc_start -50 --acc_end 50 --limit 200000 -t 1 -k /fred/oz002/vishnu/LOWLAT/alwayskillfile.txt -z $BIRD --ram_limit_gb 40"
run lowlat_2bit whole -i $TMP/$UTC.fil $LL
run lowlat_2bit split3 -i $TMP/ll/p1.fil $TMP/ll/p2.fil $TMP/ll/p3.fil $LL
grep -E '^Input:|killfile' $OUT/lowlat_2bit/split3/peasoup.log | head -6 | tee -a $INFO
same lowlat_2bit whole split3
rm -rf $TMP/$UTC.fil $TMP/ll
fi

# ---- 1-bit PMPS beam (J1236-6537 discovery beam)
if [[ " $PARTS " == *" pmps "* ]]; then
PUTC=1999-07-17-02:29:00; PB=10
cp /fred/oz002/surveys/PMPS/$PUTC/$PB/$PUTC.fil $TMP/
$SPLIT split $TMP/$PUTC.fil $TMP/pm --parts 3 | tee -a $INFO
$SPLIT downsample $TMP/$PUTC.fil $TMP/pm_ds2.fil --factor 2 | tee -a $INFO
KILL=/fred/oz002/rsengar/PMPS/pmps_pipeline/channel_masks/$PUTC/$PB/$PUTC.kill2
PM="--dm_start 170 --dm_end 180 --dm_tol 1.05 --dm_pulse_width 256 -t 1 -n 5 -m 6 --limit 20000 -z /fred/oz002/rsengar/PMPS/pmps_birdies/pmps_birdie_list/$PUTC.birdies -k $KILL"
run pmps_1bit whole -i $TMP/$PUTC.fil --nsamples 8388608 $PM
run pmps_1bit split3 -i $TMP/pm/p1.fil $TMP/pm/p2.fil $TMP/pm/p3.fil --nsamples 8388608 $PM
same pmps_1bit whole split3
run pmps_1bit gap -i $TMP/pm/p1.fil $TMP/pm/p3.fil --nsamples 8388608 $PM
echo "pmps_1bit gap message: $(grep -m1 -E 'not contiguous' $OUT/pmps_1bit/gap/peasoup.log)" | tee -a $INFO
run pmps_1bit gap_cont -i $TMP/pm/p1.fil $TMP/pm/p3.fil --cont $PM
echo "pmps_1bit gap_cont: $(grep -c '<candidate ' $OUT/pmps_1bit/gap_cont/overview.xml 2>/dev/null) candidates" | tee -a $INFO
run pmps_1bit ds2_dev -i $TMP/$PUTC.fil --downsamp 2 --nsamples 4194304 $PM
run pmps_1bit ds2_ref -i $TMP/pm_ds2.fil --nsamples 4194304 $PM
grep -E 'killfile' $OUT/pmps_1bit/ds2_dev/peasoup.log $OUT/pmps_1bit/ds2_ref/peasoup.log | tee -a $INFO
same pmps_1bit ds2_ref ds2_dev
# brightest candidate of each run, for the record (the beam holds a known pulsar near DM 175)
for t in whole split3 ds2_dev ds2_ref gap_cont; do
  echo "pmps_1bit $t top: $(python3 -I - $OUT/pmps_1bit/$t/overview.xml <<'EOF'
import sys, xml.etree.ElementTree as ET
try:
    c = max(ET.parse(sys.argv[1]).getroot().iter('candidate'), key=lambda c: float(c.findtext('snr')))
    print('P=%s DM=%s snr=%s' % (c.findtext('period'), c.findtext('dm'), c.findtext('snr')))
except Exception as e:
    print('none (%s)' % e)
EOF
)" | tee -a $INFO
done
fi
echo "done $(date)" | tee -a $INFO
