#!/usr/bin/env python3
"""Write the unit-test fixtures for peasoup's input readers.

Usage (inside a container with numpy + astropy, e.g. presto5):
    python3 -I tests/fixtures/make_fixtures.py tests/fixtures/out

For each fixture NAME it writes:
    NAME            the input file (SIGPROC filterbank or PSRFITS search mode)
    NAME.expected   raw little-endian bytes of what the reader must produce (see each fixture's docstring)
    NAME.json       expected header values

The expected arrays are computed here with NumPy from the same integer samples that are written, using the
formulas fixed in docs/superpowers/plans/2026-12-10-psrfits-input.md (Global Constraints), so the C++ readers are
checked against an independent implementation.
"""
import argparse
import json
import os
import struct

import numpy as np

FIXTURES = {}  # name -> function(outdir); filled in by the @fixture decorator


def fixture(func):
    FIXTURES[func.__name__] = func
    return func


# ----------------------------------------------------------------------------------------------- bit packing
def pack_bits(values, nbits, msb_first):
    """Pack unsigned ints (< 2**nbits) into bytes. SIGPROC is LSB-first (first sample in the low bits);
    PSRFITS is MSB-first (first sample in the high bits). nbits >= 8 is written little-endian (SIGPROC)."""
    v = np.asarray(values).ravel()
    if nbits == 8:
        return v.astype(np.uint8).tobytes()
    if nbits == 16:
        return v.astype('<u2').tobytes()
    if nbits == 32:
        return v.astype('<f4').tobytes()
    per = 8 // nbits
    assert v.size % per == 0, "sample count must fill whole bytes"
    v = v.astype(np.uint8).reshape(-1, per)
    out = np.zeros(v.shape[0], dtype=np.uint8)
    for k in range(per):
        shift = (per - 1 - k) * nbits if msb_first else k * nbits
        out |= (v[:, k] & ((1 << nbits) - 1)) << shift
    return out.tobytes()


# ----------------------------------------------------------------------------------------------- SIGPROC
def _sp_str(s):
    b = s.encode()
    return struct.pack('<i', len(b)) + b


def write_sigproc(path, data_bytes, *, nchans, nbits, tsamp, tstart, fch1, foff,
                  source_name='FAKE', telescope_id=64, machine_id=0, src_raj=0.0, src_dej=0.0, nifs=1):
    """Write a SIGPROC filterbank: header (as sigproc's send_* routines do) followed by data_bytes."""
    h = _sp_str('HEADER_START')
    h += _sp_str('source_name') + _sp_str(source_name)
    for key, fmt, val in [('machine_id', '<i', machine_id), ('telescope_id', '<i', telescope_id),
                          ('data_type', '<i', 1), ('fch1', '<d', fch1), ('foff', '<d', foff),
                          ('nchans', '<i', nchans), ('nbits', '<i', nbits), ('tstart', '<d', tstart),
                          ('tsamp', '<d', tsamp), ('nifs', '<i', nifs), ('src_raj', '<d', src_raj),
                          ('src_dej', '<d', src_dej)]:
        h += _sp_str(key) + struct.pack(fmt, val)
    h += _sp_str('HEADER_END')
    with open(path, 'wb') as f:
        f.write(h)
        f.write(data_bytes)
    return len(h)


# ----------------------------------------------------------------------------------------------- PSRFITS
def write_psrfits(path, data_rows, *, nbits, nchan, npol, nsblk, tbin, freqs, wts, scl, offs,
                  pol_type='AABBCRCI', zero_off=None, signint=0, nstot=None, nsuboffs=0, offs_sub=None,
                  stt_imjd=60000, stt_smjd=0, stt_offs=0.0, obsbw=None, chan_dm=0.0, src_name='FAKE',
                  telescope='MeerKAT'):
    """Write a PSRFITS search-mode file with astropy.

    data_rows: list (one per row) of packed DATA bytes, each nsblk*npol*nchan*nbits/8 long, in PSRFITS order
               (sample, pol, chan), MSB-first for sub-byte data.
    freqs/wts: (nrows, nchan); scl/offs: (nrows, npol*nchan).
    offs_sub:  per-row OFFS_SUB; default (NSUBOFFS + row + 0.5) * nsblk * tbin.
    """
    from astropy.io import fits

    nrows = len(data_rows)
    nbytes = nsblk * npol * nchan * nbits // 8
    assert all(len(r) == nbytes for r in data_rows)
    if zero_off is None:
        zero_off = 0.0 if signint else (2 ** nbits - 1) / 2.0
    if offs_sub is None:
        offs_sub = [(nsuboffs + i + 0.5) * nsblk * tbin for i in range(nrows)]
    bw = (freqs[0][-1] - freqs[0][0]) + (freqs[0][1] - freqs[0][0]) if nchan > 1 else 1.0
    prim = fits.PrimaryHDU()
    ph = prim.header
    for k, v in [('HDRVER', '6.2'), ('FITSTYPE', 'PSRFITS'), ('OBS_MODE', 'SEARCH'), ('TELESCOP', telescope),
                 ('BACKEND', 'FAKE'), ('SRC_NAME', src_name), ('RA', '05:14:06.760'), ('DEC', '-40:02:47.600'),
                 ('STT_CRD1', '05:14:06.760'), ('STT_CRD2', '-40:02:47.600'), ('TRK_MODE', 'TRACK'),
                 ('STT_IMJD', stt_imjd), ('STT_SMJD', stt_smjd), ('STT_OFFS', stt_offs),
                 ('OBSFREQ', float(np.mean(freqs[0]))), ('OBSBW', float(obsbw if obsbw is not None else bw)),
                 ('OBSNCHAN', nchan), ('CHAN_DM', chan_dm), ('FD_POLN', 'LIN')]:
        ph[k] = v
    cols = [
        fits.Column(name='TSUBINT', format='1D', unit='s', array=np.full(nrows, nsblk * tbin)),
        fits.Column(name='OFFS_SUB', format='1D', unit='s', array=np.asarray(offs_sub, dtype=float)),
        fits.Column(name='DAT_FREQ', format=f'{nchan}D', unit='MHz', array=np.asarray(freqs, dtype=float)),
        fits.Column(name='DAT_WTS', format=f'{nchan}E', array=np.asarray(wts, dtype=np.float32)),
        fits.Column(name='DAT_OFFS', format=f'{nchan * npol}E', array=np.asarray(offs, dtype=np.float32)),
        fits.Column(name='DAT_SCL', format=f'{nchan * npol}E', array=np.asarray(scl, dtype=np.float32)),
        fits.Column(name='DATA', format=f'{nbytes}B',
                    array=np.frombuffer(b''.join(data_rows), dtype=np.uint8).reshape(nrows, nbytes)),
    ]
    sub = fits.BinTableHDU.from_columns(cols, name='SUBINT')
    sh = sub.header
    for k, v in [('NPOL', npol), ('POL_TYPE', pol_type), ('TBIN', tbin), ('NBIN', 1), ('NBITS', nbits),
                 ('NCHAN', nchan), ('NSBLK', nsblk), ('NSUBOFFS', nsuboffs), ('ZERO_OFF', zero_off),
                 ('SIGNINT', signint), ('NSTOT', nsblk * nrows if nstot is None else nstot),
                 ('CHAN_BW', float(freqs[0][1] - freqs[0][0]) if nchan > 1 else 1.0), ('DM', chan_dm),
                 ('INT_TYPE', 'TIME'), ('INT_UNIT', 'SEC'), ('EPOCHS', 'VALID')]:
        sh[k] = v
    fits.HDUList([prim, sub]).writeto(path, overwrite=True)


# ----------------------------------------------------------------------------------------------- outputs
def write_expected(path, array, dtype):
    np.ascontiguousarray(np.asarray(array, dtype=dtype)).astype(np.dtype(dtype).newbyteorder('<')).tofile(path)


def write_json(path, values):
    with open(path, 'w') as f:
        json.dump(values, f, indent=1, sort_keys=True)


# ----------------------------------------------------------------------------------------------- self-check
def _self_check():
    # LSB-first: samples [1,2,3,0] at 2 bits -> 0b00111001 = 0x39; MSB-first -> 0b01101100 = 0x6c
    assert pack_bits([1, 2, 3, 0], 2, msb_first=False) == bytes([0x39])
    assert pack_bits([1, 2, 3, 0], 2, msb_first=True) == bytes([0x6c])
    assert pack_bits([1, 0, 0, 0, 0, 0, 0, 1], 1, msb_first=True) == bytes([0x81])
    assert pack_bits([0xA, 0x5], 4, msb_first=False) == bytes([0x5A])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('outdir')
    ap.add_argument('--only', nargs='*', help='fixture names to (re)write; default all')
    args = ap.parse_args()
    _self_check()
    os.makedirs(args.outdir, exist_ok=True)
    names = args.only or sorted(FIXTURES)
    for name in names:
        FIXTURES[name](args.outdir)
    print(f'{len(names)} fixtures written to {args.outdir}')


if __name__ == '__main__':
    main()
