#!/bin/bash
#SBATCH --job-name=rescale_inject
#SBATCH --partition=milan
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --tmp=2G
#SBATCH --time=01:00:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/rescale_inject_%j.log
# Task 8: inject 10 isolated pulsars (jobs/rescale_inject_plan.json; INJ names the injection, SEED fixes the draws)
# into the 16-bit base file with INCEPTION, then fold every pulsar at its injected ephemeris with PulsarX (--nosearch)
# to check the injection. Writes ~10 GB to /fred/oz500/users/vishnu/dev/testdata/rescale/$INJ.
set -eu
INJ=${INJ:-rs1}
SEED=${SEED:-101}
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
PY=/fred/oz418/users/vishnu/singularity_images/presto5_latest.sif
PX=/fred/oz418/users/vishnu/singularity_images/pulsarx_latest.sif
T=$DEV/testdata/rescale
O=$T/$INJ
mkdir -p $O
sed -e "s/@ID@/$INJ/" -e "s/@SEED@/$SEED/" $REPO/jobs/rescale_inject_plan.json > $O/plan.json
FB=$O/base_16bit_$INJ.fil
if [ ! -s $FB ]; then
  cd $DEV/inception
  $APPT exec -B /fred --env PYTHONPATH=$DEV/envs/inception_py $PY python3 injector/SCRIPT_inject_pulsars.py \
    --signal=$O/plan.json --fb=$T/base_16bit.fil --output=$O/ --ephem=builtin --offline --ncpu=24 > $O/inject.log 2>&1
fi
echo "== $FB: $(stat -c %s $FB) bytes (base $(stat -c %s $T/base_16bit.fil))"
ls $O

# one candfile with every pulsar, in the order of the ids file
mkdir -p $O/fold
cd $O/fold
echo "#id DM accel F0 F1 F2 S/N" > all.candfile
: > all.ids
i=0
for c in $O/*.candfile; do
  tail -n +2 $c | awk -v i=$i '{$1=i; print}' >> all.candfile
  echo "$i $(basename $c .candfile)" >> all.ids
  i=$((i+1))
done
cat all.candfile
$APPT exec -B /fred $PX psrfold_fil -t 24 --template /home/pulsarx/software/PulsarX/include/template/meerkat_fold_UHF.template \
  --candfile all.candfile --nosearch -o $INJ -f $FB > fold.log 2>&1 || echo "psrfold_fil exit $?"
ls $O/fold | head -40
