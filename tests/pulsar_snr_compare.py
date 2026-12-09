#!/usr/bin/env python3
"""Compare the S/N of the same pulsar in two peasoup runs on the same data (e.g. PSRFITS input vs digifil filterbank).

    pulsar_snr_compare.py TEST.xml REFERENCE.xml [--pmin 0.001 --pmax 0.1] [--dm 52.1 --dm_tol 2.5] [--tol 5e-4]

The reference pulsar is the brightest candidate in REFERENCE.xml with pmin <= period <= pmax (and within dm_tol of dm,
if given), so low-frequency red noise and slow RFI are skipped without needing an ephemeris. The brightest candidate in
TEST.xml within a relative --tol of that period (and the DM window) is its match. Prints both and the S/N ratio
TEST/REFERENCE with WITHIN or OUTSIDE --max_diff (default 10%). Exit 0 if within, 1 otherwise.
"""
import argparse
import sys
import xml.etree.ElementTree as ET


def candidates(path, dm, dm_tol):
    for c in ET.parse(path).getroot().iter('candidate'):
        d = float(c.findtext('dm'))
        if dm is None or abs(d - dm) <= dm_tol:
            yield float(c.findtext('period')), d, float(c.findtext('snr')), c.findtext('acc'), c.findtext('nh')


def show(c):
    return 'P=%.9f s DM=%.3f snr=%.2f acc=%s nh=%s' % c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('test')
    ap.add_argument('reference')
    ap.add_argument('--pmin', type=float, default=0.001)
    ap.add_argument('--pmax', type=float, default=0.1)
    ap.add_argument('--dm', type=float)
    ap.add_argument('--dm_tol', type=float, default=2.5)
    ap.add_argument('--tol', type=float, default=5e-4, help='relative period tolerance for the match')
    ap.add_argument('--max_diff', type=float, default=0.10)
    a = ap.parse_args()
    ref = [c for c in candidates(a.reference, a.dm, a.dm_tol) if a.pmin <= c[0] <= a.pmax]
    if not ref:
        print('NO REFERENCE candidate in %s' % a.reference)
        sys.exit(1)
    r = max(ref, key=lambda c: c[2])
    match = [c for c in candidates(a.test, a.dm, a.dm_tol) if abs(c[0] / r[0] - 1) < a.tol]
    print('reference: ' + show(r))
    if not match:
        print('test:      NONE within %.1e of the reference period' % a.tol)
        sys.exit(1)
    t = max(match, key=lambda c: c[2])
    ratio = t[2] / r[2]
    ok = abs(ratio - 1) <= a.max_diff
    print('test:      ' + show(t))
    print('ratio %.3f %s %d%%' % (ratio, 'WITHIN' if ok else 'OUTSIDE', round(100 * a.max_diff)))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
