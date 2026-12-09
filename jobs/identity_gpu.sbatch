#!/bin/bash
#SBATCH --job-name=peasoup_identity
#SBATCH --partition=skylake-gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --tmp=60G
#SBATCH --time=01:30:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/identity_gpu_%j.log
# feat/psrfits-input Task 6: on the stock-reader path (one SIGPROC file, no new options) the new build must give
# exactly what the base build gives. Per dataset, on the SAME input file:
#   base  = image's peasoup (sigma_ranking_v3, the branch's base)  -> full XML must be identical (run-specific parts aside)
#   stock = image's peasoup_stock (vishnubk/peasoup 461ea8e)        -> candidate lists must be identical
#   dev   = builds/<commit>/bin/peasoup
# Datasets: 1-bit PMPS beam, 2-bit LowLat beam (masked once with filedit), 8- and 4-bit digifil output of PTUSE.
# Plus review focus 5 (LowLat, dev only): --downsamp 2 --nsamples 1000000 -> segment_nsamples 1000000 in the XML.
set -u
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
IMG=$DEV/images/peasoup_dev_f0588b4.sif
COMMIT=${COMMIT:-$(git -C $REPO rev-parse feat/psrfits-input)}
TAG=${COMMIT:0:7}
DEVBIN=$DEV/builds/$TAG/bin/peasoup
OUT=$DEV/validation/identity_$TAG
TMP=${JOBFS:-/tmp}/identity
mkdir -p $OUT $TMP
INFO=$OUT/info.txt
echo "dev build $DEVBIN ($COMMIT), image $IMG, node $(hostname), $(date)" | tee $INFO

run() {  # run DATASET TAG BINARY args...
  local ds=$1 tag=$2 bin=$3; shift 3
  mkdir -p $OUT/$ds/$tag
  local t0=$(date +%s)
  $APPT exec --nv -B /fred -B $TMP $IMG $bin "$@" -o $OUT/$ds/$tag > $OUT/$ds/$tag/peasoup.log 2>&1
  echo "$ds $tag: exit $? in $(( $(date +%s) - t0 )) s" | tee -a $INFO
}
compare() {  # compare DATASET
  local ds=$1
  echo "$ds base vs dev (full XML): $(python3 -I $REPO/tests/compare_overview.py $OUT/$ds/base/overview.xml $OUT/$ds/dev/overview.xml | head -3)" | tee -a $INFO
  echo "$ds stock vs dev (candidates): $(python3 -I $REPO/tests/compare_overview.py --candidates $OUT/$ds/stock/overview.xml $OUT/$ds/dev/overview.xml | head -3)" | tee -a $INFO
}
three() {  # three DATASET args...  (same input, same arguments, three binaries)
  local ds=$1; shift
  run $ds base peasoup "$@"
  run $ds stock peasoup_stock "$@"
  run $ds dev $DEVBIN "$@"
  compare $ds
}

# ---- 2-bit LowLat (as stock_vs_patched_sameinput.sbatch): mask once so every binary sees the same bytes
UTC=2013-04-01-15:35:14; BEAM=03; DATA=/fred/oz002/surveys/HTRU/lowlat
SIGPROC_IMG=/fred/oz002/vishnu/LOWLAT/template_bank_cpu_pipeline_new.simg
cp $DATA/$UTC/$BEAM/$UTC.fil.gz $TMP/ && gunzip -f $TMP/$UTC.fil.gz && chmod u+w $TMP/$UTC.fil
gunzip -c $DATA/$UTC/$BEAM/rfi.mask.gz > $TMP/m.mask
$APPT exec -B $TMP $SIGPROC_IMG sh -c "cd $TMP && \$SIGPROC/filedit -k m.mask $UTC.fil" > $OUT/lowlat_filedit.log 2>&1
BIRD=/fred/oz002/rsengar/LOWLAT/lowlat_birdies/full_birdies_list/$UTC.birdies
LL="-i $TMP/$UTC.fil --dm_start 208.3 --dm_end 241.1 --dm_tol 1.1 --dm_pulse_width 64 -m 6.0 -n 5 --acc_start -50 --acc_end 50 --limit 200000 -t 1 -k /fred/oz002/vishnu/LOWLAT/alwayskillfile.txt -z $BIRD --ram_limit_gb 40"
three lowlat_2bit $LL
run lowlat_2bit dev_downsamp2_n1e6 $DEVBIN $LL --downsamp 2 --nsamples 1000000
X=$OUT/lowlat_2bit/dev_downsamp2_n1e6/overview.xml
echo "focus5: $(grep -oE '<segment_nsamples>[0-9]+</segment_nsamples>' $X) $(grep -oE '<tsamp>[^<]+</tsamp>' $X | head -1) $(grep -oE '<downsamp>[0-9]+</downsamp>' $X)" | tee -a $INFO
rm -f $TMP/$UTC.fil

# ---- 1-bit PMPS beam (J1236-6537 discovery beam), narrow DM range around the pulsar
PUTC=1999-07-17-02:29:00; PB=10
cp /fred/oz002/surveys/PMPS/$PUTC/$PB/$PUTC.fil $TMP/
three pmps_1bit -i $TMP/$PUTC.fil --dm_start 170 --dm_end 180 --dm_tol 1.05 --dm_pulse_width 256 --fft_size 8388608 -t 1 -n 5 -m 6 --limit 20000 \
  -z /fred/oz002/rsengar/PMPS/pmps_birdies/pmps_birdie_list/$PUTC.birdies -k /fred/oz002/rsengar/PMPS/pmps_pipeline/channel_masks/$PUTC/$PB/$PUTC.kill2
rm -f $TMP/$PUTC.fil

# ---- 8- and 4-bit SIGPROC made by digifil from PTUSE (NGC 1851A, DM 52.1)
for b in 8 4; do
  three ptuse_${b}bit -i $DEV/testdata/ptuse/J0514-4002A_2files_${b}bit.fil --dm_start 50 --dm_end 54 -m 6 -n 4 -t 1 --limit 2000
done
echo "done $(date)" | tee -a $INFO
