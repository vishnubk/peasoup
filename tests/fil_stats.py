#!/usr/bin/env python3
"""Statistics of a SIGPROC filterbank, for making the rescale-mode test data (jobs/rescale_testdata.sbatch).

  fil_stats.py pilot FILE.fil --target 30000
      FILE is a 32-bit float filterbank (digifil -b -32 -I 0). Prints the digifil -s factor that puts the 99.9th
      percentile of the data at --target in a 16-bit file (digifil -I 0 writes value / factor), as the last line
      "FAC=<factor>", after a line with the percentiles.
  fil_stats.py check FILE.fil
      FILE is an 8- or 16-bit filterbank. Prints the fraction of samples at the lowest and highest level, the
      number of channels that are constant, and the median channel mean and standard deviation.

Reads at most --nsamp samples spread evenly over the file. Needs numpy.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location(
    'split_sigproc', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'split_sigproc.py'))
split_sigproc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split_sigproc)


def load(path, nsamp):
    """Return (header dict, array [nsamp_read, nchans]) with samples spread over the file in up to 64 blocks."""
    raw, keys = split_sigproc.read_header(path)
    h = {k: v[2] for k, v in keys.items()}
    nbits, nchans = h['nbits'], h['nchans']
    dtype = {8: np.uint8, 16: np.uint16, 32: np.float32}[nbits]
    data = np.memmap(path, dtype=dtype, mode='r', offset=len(raw))
    total = data.size // nchans
    data = data[:total * nchans].reshape(total, nchans)
    nblocks = min(64, max(1, total // 1000))
    per = max(1, min(total // nblocks, nsamp // nblocks))
    starts = np.linspace(0, total - per, nblocks).astype(np.int64)
    return h, np.concatenate([np.asarray(data[s:s + per]) for s in starts]), total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['pilot', 'check'])
    p.add_argument('path')
    p.add_argument('--target', type=float, default=30000.0)
    p.add_argument('--nsamp', type=int, default=200000)
    a = p.parse_args()
    h, x, total = load(a.path, a.nsamp)
    live = x.std(axis=0) > 0
    print(f'{a.path}: {total} samples x {h["nchans"]} channels, {h["nbits"]}-bit; read {x.shape[0]} samples; '
          f'{int((~live).sum())} constant channels')
    if a.mode == 'pilot':
        if h['nbits'] != 32:
            sys.exit('pilot needs a 32-bit float file')
        v = x[:, live].astype(np.float64).ravel()
        lo, med, hi = np.percentile(v, [0.1, 50, 99.9])
        print(f'percentiles 0.1/50/99.9: {lo:.6g} {med:.6g} {hi:.6g}')
        if lo < 0:
            print('WARNING: 0.1th percentile is negative: those samples would clip at 0 in an unsigned 16-bit file')
        fac = hi / a.target
        sd = x[:, live].astype(np.float64).std(axis=0) / fac
        mx = x[:, live].astype(np.float64).max(axis=0) / fac
        print(f'per channel, in 16-bit levels at this factor: std min/median/max {sd.min():.4g} {np.median(sd):.4g} '
              f'{sd.max():.4g}; channels with std < 20 levels: {int((sd < 20).sum())}; '
              f'channels whose max would clip at 65535: {int((mx > 65535).sum())}')
        print(f'FAC={fac:.6g}')
    else:
        top = (1 << h['nbits']) - 1
        print(f'fraction at 0: {np.mean(x == 0):.3g}; at {top}: {np.mean(x == top):.3g}')
        xs = x[:, live].astype(np.float64)
        print(f'median channel mean {np.median(xs.mean(axis=0)):.6g}, median channel std {np.median(xs.std(axis=0)):.6g}')


if __name__ == '__main__':
    main()
