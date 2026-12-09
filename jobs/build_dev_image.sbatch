#!/bin/bash
#SBATCH --job-name=peasoup_dev_img
#SBATCH --partition=milan
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --tmp=40G
#SBATCH --time=01:00:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/build_dev_image_%j.log
# Build /fred/oz500/users/vishnu/dev/images/peasoup_dev_<commit>.sif:
#   frozen copy of peasoup_coherent_d5c7e55.sif + cfitsio (HEASARC tarball) + peasoup_dev built from a clean
#   clone of COMMIT (default: HEAD of feat/psrfits-input in /fred/oz500/users/vishnu/dev/peasoup).
# CPU only. Submit from anywhere: sbatch /fred/oz500/users/vishnu/dev/peasoup/jobs/build_dev_image.sbatch
set -eu
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
ORIG_BASE=/fred/oz002/vishnu/LOWLAT/xml_candidate_study/images/peasoup_coherent/peasoup_coherent_d5c7e55.sif
BASE=$DEV/images/base/peasoup_coherent_d5c7e55.sif
CFITSIO_VER=4.7.0
CFITSIO_TGZ=$DEV/src/cfitsio-$CFITSIO_VER.tar.gz
COMMIT=${COMMIT:-$(git -C $REPO rev-parse feat/psrfits-input)}
TAG=${COMMIT:0:7}
OUT=$DEV/images/peasoup_dev_$TAG.sif

mkdir -p $DEV/images/base $DEV/logs
# One-time frozen copy of the base image, so later changes to the production image never alter the dev base.
if [ ! -f $BASE ]; then
  cp $ORIG_BASE $BASE.part && mv $BASE.part $BASE
fi
echo "$(awk '{print $1}' ${ORIG_BASE}.sha256)  $BASE" | sha256sum -c -
(cd $DEV/src && sha256sum -c cfitsio-$CFITSIO_VER.tar.gz.sha256)
CFITSIO_SHA=$(awk '{print $1}' $DEV/src/cfitsio-$CFITSIO_VER.tar.gz.sha256)

export APPTAINER_TMPDIR=$JOBFS/appt APPTAINER_CACHEDIR=$JOBFS/cache
mkdir -p $APPTAINER_TMPDIR $APPTAINER_CACHEDIR
SRC=$JOBFS/peasoup_dev_src
git clone -q --no-hardlinks $REPO $SRC
git -C $SRC checkout -q $COMMIT
git -C $SRC remote remove origin
test -z "$(git -C $SRC status --short)" && echo "clean checkout of $(git -C $SRC rev-parse HEAD)"

sed -e "s|@BASE@|$BASE|g" -e "s|@SRC@|$SRC|g" -e "s|@COMMIT@|$COMMIT|g" -e "s|@CFITSIO_VER@|$CFITSIO_VER|g" \
    -e "s|@CFITSIO_SHA@|$CFITSIO_SHA|g" -e "s|@CFITSIO_TGZ@|$CFITSIO_TGZ|g" \
    $SRC/containers/peasoup_dev.def > $JOBFS/peasoup_dev.def
$APPT build --fakeroot $JOBFS/peasoup_dev.sif $JOBFS/peasoup_dev.def
cp $JOBFS/peasoup_dev.def $DEV/images/peasoup_dev_$TAG.def
cp $JOBFS/peasoup_dev.sif $OUT.part && mv $OUT.part $OUT
(cd $DEV/images && sha256sum peasoup_dev_$TAG.sif | tee peasoup_dev_$TAG.sif.sha256)

# Checks: cfitsio present; binaries and their GPU archs; unit tests from the clean clone.
$APPT exec $OUT sh -c 'ls -la /usr/local/lib/libcfitsio*; cd /tmp; for b in peasoup_dev peasoup peasoup_stock; do
  f=$(readlink -f $(which $b)); echo "$b md5 $(md5sum < $f | cut -c1-32) archs: $(/usr/local/cuda/bin/cuobjdump --list-elf $f | grep -oE "sm_[0-9]+" | sort -u | tr "\n" " ")"; done
  ldd /usr/local/bin/peasoup_dev | grep -E "not found|cfitsio|dedisp|cufft"' 2>&1 | grep -v gocryptfs | tee $DEV/images/build_check_$TAG.txt
$APPT exec -B $JOBFS $OUT make -C $SRC tests run-tests 2>&1 | grep -v gocryptfs | tail -5 | tee -a $DEV/images/build_check_$TAG.txt
