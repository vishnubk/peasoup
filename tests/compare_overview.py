#!/usr/bin/env python3
"""Compare two peasoup overview.xml files.

    compare_overview.py A.xml B.xml            full comparison, ignoring run-specific parts: misc_info,
                                               execution_times, cuda_device_parameters and search_parameters/outdir
    compare_overview.py --candidates A.xml B.xml
                                               candidate lists only (period, opt_period, dm, acc, nh, snr,
                                               folded_snr), for builds whose XML carries different extra fields
Exit status 0 when identical, 1 otherwise (the first differences are printed).
"""
import argparse
import sys
import xml.etree.ElementTree as ET

VOLATILE = ('misc_info', 'execution_times', 'cuda_device_parameters')
CAND_FIELDS = ('period', 'opt_period', 'dm', 'acc', 'nh', 'snr', 'folded_snr')


def canonical(path):
    root = ET.parse(path).getroot()
    for tag in VOLATILE:
        for e in root.findall(tag):
            root.remove(e)
    sp = root.find('search_parameters')
    if sp is not None:
        for e in sp.findall('outdir'):
            sp.remove(e)
    return [line for line in ET.tostring(root, encoding='unicode').splitlines() if line.strip()]


def candidates(path):
    root = ET.parse(path).getroot()
    out = []
    for c in root.iter('candidate'):
        out.append(tuple((c.findtext(f) or '').strip() for f in CAND_FIELDS))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--candidates', action='store_true')
    ap.add_argument('a')
    ap.add_argument('b')
    args = ap.parse_args()
    a, b = (candidates(args.a), candidates(args.b)) if args.candidates else (canonical(args.a), canonical(args.b))
    what = 'candidates' if args.candidates else 'lines'
    if a == b:
        print(f'IDENTICAL ({len(a)} {what})')
        return 0
    print(f'DIFFERENT: {len(a)} vs {len(b)} {what}')
    shown = 0
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            print(f'  [{k}] {x}\n  [{k}] {y}')
            shown += 1
            if shown == 5:
                break
    return 1


if __name__ == '__main__':
    sys.exit(main())
