#!/bin/bash
#SBATCH --job-name=peasoup_ptuse
#SBATCH --partition=skylake-gpu
#SBATCH --gres=gpu:p100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=/fred/oz500/users/vishnu/dev/logs/validate_ptuse_%j.log
# feat/psrfits-input Task 7, steps 2-3 (PSRFITS half). Run after jobs/ptuse_eras_testdata.sbatch (digifil references).
#  Step 2, per era (uhf4k, lband, uhf1k; first 8 files, ~64 s):
#    peasoup -i <8 .sf> --downsamp 4    vs    peasoup -i <digifil -scloffs -b 8 -t 4 output>
#    -> NGC 1851A found in both with S/N within 10%; cdm taken from CHAN_DM on the PSRFITS run.
#  Step 3a, 32-bit: peasoup -i <digifil -b -32 -I 0 -t 4 output of uhf1k> -> A found with S/N within 10% of the 8-bit run.
#  Step 3b, killfile on PSRFITS (the 2-file 2022-02-06 UHF 1024-ch set, whose digifil 8-bit file the identity job used):
#    the same killfile zapping the top (index 0-511) or the bottom (512-1023) half of the band, applied to the .sf files
#    and to the digifil file -> the A S/N with each mask matches between the two (within 10%), and differs between masks;
#    a channel-order mistake would show as psrfits-top matching digifil-bottom instead.
set -u
ulimit -c 0   # no core files in the submission directory
DEV=/fred/oz500/users/vishnu/dev
REPO=$DEV/peasoup
APPT=/apps/system/software/apptainer/latest/bin/apptainer
IMG=$DEV/images/peasoup_dev_f0588b4.sif
COMMIT=${COMMIT:-$(git -C $REPO rev-parse feat/psrfits-input)}
TAG=${COMMIT:0:7}
DEVBIN=$DEV/builds/$TAG/bin/peasoup
OUT=$DEV/validation/ptuse_$TAG
T=$DEV/testdata/ptuse_eras
mkdir -p $OUT
INFO=$OUT/info.txt
A_P0=0.004990575   # NGC 1851A (J0514-4002A), DM 52.14; seen at 4.98993-4.98999 ms in 2021-2026: fundamental within 0.1%
# (a looser window catches the strong RFI lines at 2.5, 4.6154 and 20 ms)
echo "dev build $DEVBIN ($COMMIT), node $(hostname), $(date)" | tee $INFO

run() {  # run NAME args...
  local name=$1; shift
  mkdir -p $OUT/$name
  local t0=$(date +%s)
  $APPT exec --nv -B /fred $IMG $DEVBIN "$@" -o $OUT/$name > $OUT/$name/peasoup.log 2>&1
  echo "$name: exit $? in $(( $(date +%s) - t0 )) s" | tee -a $INFO
}
snrA() {  # snrA NAME -> prints the A match line
  python3 -I $REPO/tests/find_candidate.py $OUT/$1/overview.xml --period $A_P0 --tol 1e-3 --dm 52.14 --dm_tol 0.6 --harmonics 1
}
ratio() {  # ratio NAME_A NAME_B -> S/N ratio and verdict (within 10%)
  python3 -I - "$(snrA $1)" "$(snrA $2)" <<'EOF'
import re, sys
a, b = (re.search(r'snr=([0-9.]+)', s) for s in sys.argv[1:3])
if not (a and b): print('MISSING (A not found in both)'); sys.exit()
r = float(a.group(1)) / float(b.group(1))
print('ratio %.3f %s' % (r, 'WITHIN 10%' if abs(r - 1) <= 0.10 else 'OUTSIDE 10%'))
EOF
}
top() {  # top NAME -> the 3 brightest candidates, for the record
  python3 -I - $OUT/$1/overview.xml <<'EOF'
import sys, xml.etree.ElementTree as ET
cs = sorted(ET.parse(sys.argv[1]).getroot().iter('candidate'), key=lambda c: -float(c.findtext('snr')))[:3]
print('; '.join('P=%s DM=%s snr=%s' % (c.findtext('period'), c.findtext('dm'), c.findtext('snr')) for c in cs))
EOF
}
COMMON="--dm_start 50 --dm_end 54 -m 6 -n 4 -t 1 --limit 2000"

# ---- Step 2: three eras
for era in uhf4k lband uhf1k; do
  run ${era}_psrfits -i $(cat $T/$era.files) --downsamp 4 $COMMON
  run ${era}_digifil -i $T/${era}_8bit_t4.fil $COMMON
  for n in ${era}_psrfits ${era}_digifil; do
    echo "  $n A: $(snrA $n)" | tee -a $INFO
    echo "  $n top: $(top $n)" | tee -a $INFO
  done
  echo "  $era psrfits/digifil: $(ratio ${era}_psrfits ${era}_digifil)" | tee -a $INFO
  echo "  $era cdm: $(grep -m1 'cdm set from CHAN_DM' $OUT/${era}_psrfits/peasoup.log) | XML: $(grep -m1 -oE '<cdm>[^<]*</cdm>' $OUT/${era}_psrfits/overview.xml)" | tee -a $INFO
  echo "  $era joined: $(grep -m1 'Input: tsamp' $OUT/${era}_psrfits/peasoup.log)" | tee -a $INFO
done

# ---- Step 3a: 32-bit float SIGPROC (float path, rescaled to 8 bits by peasoup)
run uhf1k_f32 -i $T/uhf1k_f32_t4.fil $COMMON
echo "  uhf1k_f32 A: $(snrA uhf1k_f32)" | tee -a $INFO
echo "  uhf1k f32/digifil8: $(ratio uhf1k_f32 uhf1k_digifil)" | tee -a $INFO

# ---- Step 3b: killfile on PSRFITS vs the digifil filterbank of the same two files
OBS=/fred/oz005/search/J0514-4002A/2022-02-06-13:03:36/3/816
SF="$OBS/2022-02-06-13:03:36.sf $OBS/2022-02-06-13:03:44.sf"
FIL=$DEV/testdata/ptuse/J0514-4002A_2files_8bit.fil
K=$OUT/killfiles; mkdir -p $K
python3 -I -c "
open('$K/top.txt','w').write('0\n'*512 + '1\n'*512)
open('$K/bottom.txt','w').write('1\n'*512 + '0\n'*512)"
for m in none top bottom; do
  kf=""; [ $m != none ] && kf="-k $K/$m.txt"
  run k_${m}_psrfits -i $SF $kf $COMMON
  run k_${m}_digifil -i $FIL $kf $COMMON
  echo "  k_$m psrfits A: $(snrA k_${m}_psrfits) | digifil A: $(snrA k_${m}_digifil)" | tee -a $INFO
  echo "  k_$m psrfits/digifil: $(ratio k_${m}_psrfits k_${m}_digifil)" | tee -a $INFO
  grep -m1 'killfile:' $OUT/k_${m}_psrfits/peasoup.log $OUT/k_${m}_digifil/peasoup.log 2>/dev/null | tee -a $INFO
done
echo "  crossed (orientation check) psrfits-top/digifil-bottom: $(ratio k_top_psrfits k_bottom_digifil)" | tee -a $INFO
echo "done $(date)" | tee -a $INFO
