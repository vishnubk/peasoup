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

    data_rows: list (one per row), in PSRFITS order (sample, pol, chan): for nbits <= 8 the packed DATA bytes
               (nsblk*npol*nchan*nbits/8 long, MSB-first for sub-byte data), written as a 'B' column; for nbits 16
               an int16 array ('I' column); for nbits 32 a float32 array ('E' column).
    freqs/wts: (nrows, nchan); scl/offs: (nrows, npol*nchan).
    offs_sub:  per-row OFFS_SUB; default (NSUBOFFS + row + 0.5) * nsblk * tbin.
    """
    from astropy.io import fits

    nrows = len(data_rows)
    nelem = nsblk * npol * nchan
    if nbits <= 8:
        nbytes = nelem * nbits // 8
        assert all(len(r) == nbytes for r in data_rows)
        data_fmt, data_arr = f'{nbytes}B', np.frombuffer(b''.join(data_rows), dtype=np.uint8).reshape(nrows, nbytes)
    else:
        dt, code = (np.int16, 'I') if nbits == 16 else (np.float32, 'E')
        data_arr = np.stack([np.asarray(r, dtype=dt).ravel() for r in data_rows])
        assert data_arr.shape == (nrows, nelem)
        data_fmt = f'{nelem}{code}'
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
        fits.Column(name='DATA', format=data_fmt, array=data_arr),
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


# ----------------------------------------------------------------------------------------------- Task 3: PSRFITS
PF_NCHAN, PF_NSBLK, PF_NROWS, PF_TBIN, PF_DF = 16, 8, 3, 1e-4, 1.0
PF_IMJD, PF_SMJD, PF_OFFS = 60000, 4321, 0.123456789
PF_READ_START, PF_READ_N = 5, 6     # crosses the row-0 / row-1 boundary


def _pf_expected(raw, zero_off, scl, offs, wts, pol_type, ascending, start, n):
    """((raw - |ZERO_OFF|) * DAT_SCL + DAT_OFFS) * DAT_WTS per row, pols combined by POL_TYPE, descending freq."""
    nrows, nsblk, npol, nchan = raw.shape
    v = raw.astype(np.float64) - abs(zero_off)
    v = (v * scl.reshape(nrows, 1, npol, nchan) + offs.reshape(nrows, 1, npol, nchan)) * wts.reshape(nrows, 1, 1, nchan)
    v = v[:, :, 0, :] + v[:, :, 1, :] if pol_type.startswith('AABB') else v[:, :, 0, :]
    v = v.reshape(nrows * nsblk, nchan)
    if ascending:
        v = v[:, ::-1]
    return v[start:start + n]


def _pf_fixture(outdir, name, *, nbits, npol, pol_type, seed, ascending=True, signint=0, zero_off=None, nstot=None,
                nsuboffs=0, offs_sub=None, obsbw_factor=1.0, zero_weight_chans=(), variants=False, chan_dm=0.0):
    """PSRFITS file of PF_NROWS rows x PF_NSBLK samples x npol x PF_NCHAN channels with per-row, per-pol scales and
    offsets. .expected = read_float(PF_READ_START, PF_READ_N) (float32, descending); with variants=True also
    NAME.noscales/.nooffsets/.noweights.expected."""
    rng = np.random.default_rng(seed)
    nrows, nsblk, nchan = PF_NROWS, PF_NSBLK, PF_NCHAN
    shape = (nrows, nsblk, npol, nchan)
    if nbits == 32:
        raw = rng.normal(0.0, 5.0, shape).astype(np.float32)
    elif nbits == 16:
        raw = rng.integers(-3000, 3000, shape).astype(np.int16)
    elif signint:
        raw = rng.integers(-128, 128, shape).astype(np.int8)
    else:
        raw = rng.integers(0, 2 ** nbits, shape)
    if zero_off is None:
        zero_off = 0.0 if (signint or nbits >= 16) else (2 ** nbits - 1) / 2.0
    f = 1000.0 + PF_DF * np.arange(nchan)
    if not ascending:
        f = f[::-1]
    freqs = np.tile(f, (nrows, 1))
    scl = rng.uniform(0.5, 2.0, (nrows, npol * nchan)).astype(np.float32).astype(np.float64)
    offs = rng.uniform(-3.0, 3.0, (nrows, npol * nchan)).astype(np.float32).astype(np.float64)
    wts = np.ones((nrows, nchan))
    for c in zero_weight_chans:
        wts[:, c] = 0.0
    if zero_weight_chans:
        wts[1, 9] = 0.5
    if nbits <= 8:
        rows = [pack_bits(raw[r].ravel().astype(np.int64) & ((1 << nbits) - 1), nbits, msb_first=True)
                for r in range(nrows)]
    else:
        rows = [raw[r].ravel() for r in range(nrows)]
    obsbw = obsbw_factor * nchan * PF_DF * (1 if ascending else -1)
    path = os.path.join(outdir, name)
    write_psrfits(path, rows, nbits=nbits, nchan=nchan, npol=npol, nsblk=nsblk, tbin=PF_TBIN, freqs=freqs, wts=wts,
                  scl=scl, offs=offs, pol_type=pol_type, zero_off=zero_off, signint=signint, nstot=nstot,
                  nsuboffs=nsuboffs, offs_sub=offs_sub, stt_imjd=PF_IMJD, stt_smjd=PF_SMJD, stt_offs=PF_OFFS,
                  obsbw=obsbw, chan_dm=chan_dm, src_name='J0514-4002A')
    args = (pol_type, ascending, PF_READ_START, PF_READ_N)
    write_expected(path + '.expected', _pf_expected(raw, zero_off, scl, offs, wts, *args), '<f4')
    if variants:
        write_expected(path + '.noscales.expected', _pf_expected(raw, zero_off, np.ones_like(scl), offs, wts, *args), '<f4')
        write_expected(path + '.nooffsets.expected', _pf_expected(raw, zero_off, scl, np.zeros_like(offs), wts, *args), '<f4')
        write_expected(path + '.noweights.expected', _pf_expected(raw, zero_off, scl, offs, np.ones_like(wts), *args), '<f4')
    offs_sub0 = offs_sub[0] if offs_sub is not None else (nsuboffs + 0.5) * nsblk * PF_TBIN
    write_json(path + '.json', dict(
        nchans=nchan, nbits=nbits, npol=npol, tsamp=PF_TBIN,
        tstart_mjd=PF_IMJD + (PF_SMJD + PF_OFFS) / 86400.0 + nsuboffs * nsblk * PF_TBIN / 86400.0,
        nsamples=nstot if nstot else nrows * nsblk, fch1=float(f.max()), foff=-PF_DF, source_name='J0514-4002A',
        telescope_id=64, src_raj=51406.76, src_dej=-400247.6, chan_dm=chan_dm, read_start=PF_READ_START,
        read_n=PF_READ_N, obsbw_warning=int(obsbw_factor != 1.0),
        offs_sub_warning=int(abs(offs_sub0 - 0.5 * nsblk * PF_TBIN - nsuboffs * nsblk * PF_TBIN) > 0.5 * PF_TBIN)))


@fixture
def pf_8bit_aabbcrci_asc(outdir):
    """PTUSE-like: 4 pols, ascending DAT_FREQ, OBSBW half the true bandwidth, channel 5 weight 0, CHAN_DM 52.1."""
    _pf_fixture(outdir, 'pf_8bit_aabbcrci_asc.sf', nbits=8, npol=4, pol_type='AABBCRCI', seed=301,
                zero_weight_chans=(5,), variants=True, obsbw_factor=0.5, chan_dm=52.1)
@fixture
def pf_8bit_inten(outdir): _pf_fixture(outdir, 'pf_8bit_inten.sf', nbits=8, npol=1, pol_type='INTEN', seed=302)
@fixture
def pf_4bit_msb(outdir): _pf_fixture(outdir, 'pf_4bit_msb.sf', nbits=4, npol=2, pol_type='AABB', seed=304)
@fixture
def pf_2bit_msb(outdir): _pf_fixture(outdir, 'pf_2bit_msb.sf', nbits=2, npol=1, pol_type='INTEN', seed=303)
@fixture
def pf_1bit_msb(outdir): _pf_fixture(outdir, 'pf_1bit_msb.sf', nbits=1, npol=1, pol_type='AA+BB', seed=305)
@fixture
def pf_16bit_signed(outdir): _pf_fixture(outdir, 'pf_16bit_signed.sf', nbits=16, npol=2, pol_type='AABB', seed=316)
@fixture
def pf_32bit_float(outdir): _pf_fixture(outdir, 'pf_32bit_float.sf', nbits=32, npol=1, pol_type='INTEN', seed=332)
@fixture
def pf_8bit_signint(outdir):
    _pf_fixture(outdir, 'pf_8bit_signint.sf', nbits=8, npol=1, pol_type='INTEN', seed=318, signint=1, zero_off=0.0)
@fixture
def pf_iquv(outdir): _pf_fixture(outdir, 'pf_iquv.sf', nbits=8, npol=4, pol_type='IQUV', seed=320)
@fixture
def pf_desc_freq(outdir):
    _pf_fixture(outdir, 'pf_desc_freq.sf', nbits=8, npol=2, pol_type='AABB', seed=321, ascending=False)
@fixture
def pf_nstot_partial(outdir):
    _pf_fixture(outdir, 'pf_nstot_partial.sf', nbits=8, npol=1, pol_type='INTEN', seed=322, nstot=2 * PF_NSBLK + 3)
@fixture
def pf_nsuboffs(outdir):
    _pf_fixture(outdir, 'pf_nsuboffs.sf', nbits=8, npol=1, pol_type='INTEN', seed=323, nsuboffs=3)
@fixture
def pf_offs_sub_mismatch(outdir):
    _pf_fixture(outdir, 'pf_offs_sub_mismatch.sf', nbits=8, npol=1, pol_type='INTEN', seed=324,
                offs_sub=[(r + 0.5) * PF_NSBLK * PF_TBIN + 5 * PF_TBIN for r in range(PF_NROWS)])
@fixture
def pf_bad_poltype(outdir): _pf_fixture(outdir, 'pf_bad_poltype.sf', nbits=8, npol=2, pol_type='XXYY', seed=325)


# ----------------------------------------------------------------------------------------------- Task 5: joining
SPLIT_NSAMP, SPLIT_CUTS = 30, (10, 21)   # whole.fil = p1 [0,10) + p2 [10,21) + p3 [21,30)


def _split_sigproc(outdir, sub, nbits, seed, *, drop=None, nchans_p2=None):
    """sub/whole.fil and sub/p1..p3.fil (each with its own correct tstart). drop='p2' leaves p2 out;
    nchans_p2 writes p2 with a different channel count (layout mismatch)."""
    d = os.path.join(outdir, sub)
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(seed)
    if nbits == 32:
        values = rng.normal(100.0, 10.0, (SPLIT_NSAMP, SIG_NCHANS)).astype(np.float32)
    else:
        values = rng.integers(0, 2 ** nbits, (SPLIT_NSAMP, SIG_NCHANS))
    common = dict(nbits=nbits, tsamp=SIG_TSAMP, fch1=1500.0, foff=-1.0, source_name='J0000+0000', telescope_id=64)
    write_sigproc(os.path.join(d, 'whole.fil'), pack_bits(values, nbits, msb_first=False), nchans=SIG_NCHANS,
                  tstart=SIG_TSTART, **common)
    edges = (0,) + SPLIT_CUTS + (SPLIT_NSAMP,)
    for k in range(3):
        name = f'p{k + 1}'
        if name == drop:
            continue
        a, b = edges[k], edges[k + 1]
        part = values[a:b]
        nch = SIG_NCHANS
        if name == 'p2' and nchans_p2:
            nch = nchans_p2
            part = part[:, :nch]
        write_sigproc(os.path.join(d, name + '.fil'), pack_bits(part, nbits, msb_first=False), nchans=nch,
                      tstart=SIG_TSTART + a * SIG_TSAMP / 86400.0, **common)


@fixture
def split_1bit(outdir): _split_sigproc(outdir, 'split_1bit', 1, 501)
@fixture
def split_2bit(outdir): _split_sigproc(outdir, 'split_2bit', 2, 502)
@fixture
def split_8bit(outdir): _split_sigproc(outdir, 'split_8bit', 8, 508)
@fixture
def split_gap(outdir): _split_sigproc(outdir, 'split_gap', 8, 508, drop='p2')
@fixture
def split_layout(outdir): _split_sigproc(outdir, 'split_layout', 8, 508, nchans_p2=8)
@fixture
def split_f32(outdir): _split_sigproc(outdir, 'split_f32', 32, 532)


@fixture
def pf_split(outdir):
    """pf_split/p1.sf (rows 0-1) and p2.sf (rows 2-3) of one 4-row, 2-pol AABB 8-bit observation; p2's STT_OFFS
    is later by 2*NSBLK*TBIN (per-file start times, as PTUSE writes). all.expected = every sample of p1+p2
    joined (float32, descending, scales/offsets/weights applied)."""
    d = os.path.join(outdir, 'pf_split')
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(601)
    nrows, nsblk, npol, nchan = 4, PF_NSBLK, 2, PF_NCHAN
    raw = rng.integers(0, 256, (nrows, nsblk, npol, nchan))
    f = 1000.0 + PF_DF * np.arange(nchan)
    freqs = np.tile(f, (nrows, 1))
    scl = rng.uniform(0.5, 2.0, (nrows, npol * nchan)).astype(np.float32).astype(np.float64)
    offs = rng.uniform(-3.0, 3.0, (nrows, npol * nchan)).astype(np.float32).astype(np.float64)
    wts = np.ones((nrows, nchan))
    for k, (r0, r1) in enumerate([(0, 2), (2, 4)]):
        rows = [pack_bits(raw[r].ravel(), 8, msb_first=True) for r in range(r0, r1)]
        write_psrfits(os.path.join(d, f'p{k + 1}.sf'), rows, nbits=8, nchan=nchan, npol=npol, nsblk=nsblk,
                      tbin=PF_TBIN, freqs=freqs[r0:r1], wts=wts[r0:r1], scl=scl[r0:r1], offs=offs[r0:r1],
                      pol_type='AABB', zero_off=127.5, stt_imjd=PF_IMJD, stt_smjd=PF_SMJD,
                      stt_offs=PF_OFFS + r0 * nsblk * PF_TBIN, obsbw=nchan * PF_DF, chan_dm=52.0,
                      src_name='J0514-4002A')
    write_expected(os.path.join(d, 'all.expected'),
                   _pf_expected(raw, 127.5, scl, offs, wts, 'AABB', True, 0, nrows * nsblk), '<f4')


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
