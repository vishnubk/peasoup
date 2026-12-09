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


# ----------------------------------------------------------------------------------------------- Task 2: SIGPROC
SIG_NCHANS, SIG_NSAMP, SIG_TSAMP, SIG_TSTART = 16, 12, 64e-6, 60000.5
SIG_READ_START, SIG_READ_N = 3, 5   # the span the test reads with read_float


def _sig_values(rng, nbits):
    if nbits == 32:
        return rng.normal(100.0, 10.0, (SIG_NSAMP, SIG_NCHANS)).astype(np.float32)
    return rng.integers(0, 2 ** nbits, (SIG_NSAMP, SIG_NCHANS))


def _sig_fixture(outdir, name, nbits, seed, ascending=False):
    """SIGPROC file of SIG_NSAMP x SIG_NCHANS samples, stored in file channel order.
    .expected = read_float(SIG_READ_START, SIG_READ_N) as little-endian float32, channels descending in frequency
    (an ascending file, foff > 0, is delivered flipped)."""
    rng = np.random.default_rng(seed)
    values = _sig_values(rng, nbits)
    foff_file = 1.0 if ascending else -1.0
    fch1_file = 1485.0 if ascending else 1500.0
    path = os.path.join(outdir, name)
    data = pack_bits(values, nbits, msb_first=False)
    hsize = write_sigproc(path, data, nchans=SIG_NCHANS, nbits=nbits, tsamp=SIG_TSAMP, tstart=SIG_TSTART,
                          fch1=fch1_file, foff=foff_file, source_name='J0000+0000', telescope_id=64,
                          src_raj=51406.76, src_dej=-400247.6)
    span = np.asarray(values[SIG_READ_START:SIG_READ_START + SIG_READ_N], dtype=np.float32)
    if ascending:
        span = span[:, ::-1]
    write_expected(path + '.expected', span, '<f4')
    write_json(path + '.json', dict(
        nchans=SIG_NCHANS, nbits=nbits, npol=1, tsamp=SIG_TSAMP, tstart_mjd=SIG_TSTART, nsamples=SIG_NSAMP,
        fch1=1500.0, foff=-1.0, source_name='J0000+0000', telescope_id=64, src_raj=51406.76, src_dej=-400247.6,
        header_size=hsize, data_bytes=len(data), supports_raw=int(nbits != 32 and not ascending),
        read_start=SIG_READ_START, read_n=SIG_READ_N))


@fixture
def sig_1bit(outdir): _sig_fixture(outdir, 'sig_1bit.fil', 1, 101)
@fixture
def sig_2bit(outdir): _sig_fixture(outdir, 'sig_2bit.fil', 2, 102)
@fixture
def sig_4bit(outdir): _sig_fixture(outdir, 'sig_4bit.fil', 4, 104)
@fixture
def sig_8bit(outdir): _sig_fixture(outdir, 'sig_8bit.fil', 8, 108)
@fixture
def sig_16bit(outdir): _sig_fixture(outdir, 'sig_16bit.fil', 16, 116)
@fixture
def sig_f32(outdir): _sig_fixture(outdir, 'sig_f32.fil', 32, 132)
@fixture
def sig_8bit_asc(outdir): _sig_fixture(outdir, 'sig_8bit_asc.fil', 8, 208, ascending=True)


@fixture
def sig_badmagic(outdir):
    """Neither SIGPROC (int32 12 + HEADER_START) nor FITS (SIMPLE  =): sniff_format must throw."""
    with open(os.path.join(outdir, 'sig_badmagic.bin'), 'wb') as f:
        f.write(b'NOT_A_HEADER' + bytes(range(64)))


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
