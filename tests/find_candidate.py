#!/usr/bin/env python3
"""Print the brightest candidate in a peasoup overview.xml that matches a known pulsar.

    find_candidate.py overview.xml --period 0.0049906 [--dm 52.14] [--tol 0.002] [--harmonics 1,2,0.5]

A candidate matches if its period is within a relative --tol of period*h for one of the --harmonics h (default the
fundamental only), and, if --dm is given, within --dm_tol of that DM. Prints one line:
    MATCH snr=<snr> folded_snr=<f> period=<p> dm=<dm> acc=<a> nh=<nh> harmonic=<h>
or NONE. Exit status 0 on a match, 1 otherwise.
"""
import argparse
import sys
import xml.etree.ElementTree as ET


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('xml')
    ap.add_argument('--period', type=float, required=True, help='seconds')
    ap.add_argument('--tol', type=float, default=0.002, help='relative period tolerance (default 0.002)')
    ap.add_argument('--dm', type=float)
    ap.add_argument('--dm_tol', type=float, default=1.0)
    ap.add_argument('--harmonics', default='1')
    a = ap.parse_args()
    hs = [float(h) for h in a.harmonics.split(',')]
    best = None
    for c in ET.parse(a.xml).getroot().iter('candidate'):
        p, dm = float(c.findtext('period')), float(c.findtext('dm'))
        if a.dm is not None and abs(dm - a.dm) > a.dm_tol:
            continue
        for h in hs:
            if abs(p / (a.period * h) - 1) < a.tol:
                snr = float(c.findtext('snr'))
                if best is None or snr > best[0]:
                    best = (snr, c.findtext('folded_snr'), p, dm, c.findtext('acc'), c.findtext('nh'), h)
    if best is None:
        print('NONE')
        sys.exit(1)
    print('MATCH snr=%.2f folded_snr=%s period=%.9f dm=%.3f acc=%s nh=%s harmonic=%g' % best)


if __name__ == '__main__':
    main()
