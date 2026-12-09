#!/bin/bash
#SBATCH --job-name=peasoup_dev_build
#SBATCH --partition=milan
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --tmp=10G
#SBATCH --time=00:30:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/build_and_testdata_%j.log
# CPU job: (1) build peasoup from a clean clone of COMMIT (default: feat/psrfits-input HEAD) inside the dev image,
# into /fred/oz500/users/vishnu/dev/builds/<commit>/bin/peasoup, and check the new options; (2) once, make 8-bit and
# 4-bit SIGPROC test files from two PTUSE PSRFITS files with digifil (-scloffs, PP+QQ), for the identity runs and for
# the reader-vs-digifil comparison. Reads /fred/oz005 only; writes only under /fred/oz500/users/vishnu/dev.
set -eu
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
IMG=$DEV/images/peasoup_dev_f0588b4.sif
COMMIT=${COMMIT:-$(git -C $REPO rev-parse feat/psrfits-input)}
TAG=${COMMIT:0:7}
B=$DEV/builds/$TAG

# ---- (1) build
if [ ! -x $B/bin/peasoup ]; then
  mkdir -p $DEV/builds
  [ -d $B ] || git clone -q --no-hardlinks $REPO $B
  git -C $B checkout -q $COMMIT
  test -z "$(git -C $B status --short)" && echo "clean checkout of $(git -C $B rev-parse HEAD)"
  $APPT exec -B /fred $IMG make -C $B -j 8 2>&1 | grep -v gocryptfs | tail -3
fi
echo "== binary: $B/bin/peasoup  md5 $(md5sum < $B/bin/peasoup | cut -c1-32)"
echo "== new options in --help:"
$APPT exec -B /fred $IMG $B/bin/peasoup -h 2>&1 | grep -oE -- '--(downsamp|cont|noscales|nooffsets|noweights|rescale_interval|requantise)\b' | sort -u | tr '\n' ' '; echo
echo "== -scloffs must be rejected:"
set +e; ulimit -c 0   # the rejection currently aborts (core dump) until option errors exit cleanly
$APPT exec -B /fred $IMG $B/bin/peasoup -i $REPO/tests/fixtures/out/sig_8bit.fil -scloffs 2>&1 | grep -v gocryptfs | head -3
echo "exit status ${PIPESTATUS[0]}"
set -e

# ---- (2) PTUSE -> SIGPROC test data with digifil (once)
T=$DEV/testdata/ptuse
mkdir -p $T
OBS=/fred/oz005/search/J0514-4002A/2022-02-06-13:03:36/3/816
FILES="$OBS/2022-02-06-13:03:36.sf $OBS/2022-02-06-13:03:44.sf"
module use /apps/users/pulsar/milan/gcc-11.3.0/modulefiles
module load dspsr/00e17bc4
for b in 8 4; do
  out=$T/J0514-4002A_2files_${b}bit.fil
  if [ ! -s $out ]; then
    (cd $T && digifil -scloffs -d 1 -b $b -o $out $FILES > $out.log 2>&1)
  fi
  echo "== $out: $(stat -c %s $out) bytes"
done
ls $FILES > $T/sources.txt
