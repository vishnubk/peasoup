#!/usr/bin/env python3
"""Split a SIGPROC filterbank in time, or make a reference downsampled copy, for testing peasoup's multi-file input.

    split_sigproc.py split IN.fil OUTDIR --parts 3 [--drop 2]
        Writes OUTDIR/p1.fil ... pK.fil: equal-length parts (the last takes the remainder), each with the original
        header and its own tstart (tstart + first_sample*tsamp/86400). --drop K leaves part K out (a gap).
        `peasoup -i OUTDIR/p*.fil` must then give the same candidates as `peasoup -i IN.fil`.

    split_sigproc.py downsample IN.fil OUT.fil --factor N
        Sums N consecutive samples per channel (trailing samples dropped), as `peasoup --downsamp N` does on the
        integer path, and writes them in the smallest of 8/16/32 bits that holds N*(2^nbits - 1). Input 1, 2, 4, 8
        or 16 bits (sub-byte samples unpacked LSB-first, as SIGPROC writes them). Needs numpy.

    split_sigproc.py flip IN.fil OUT.fil
        Reverses the channel order (8- or 16-bit) and rewrites fch1/foff to match, so a file stored high to low becomes
        one stored low to high (foff > 0) with the same data. Needs numpy.

Only the standard library is needed for `split` (data are copied in 64 MB chunks, never loaded whole).
"""
import argparse
import os
import struct
import sys

CHUNK = 64 << 20


def read_header(path):
    """Return (header_bytes, dict of keyword -> (offset_of_value, format, value))."""
    with open(path, 'rb') as f:
        def read_str(allow_empty=False):  # keywords are never empty; values may be (HTRU's rawdatafile is)
            n = struct.unpack('<i', f.read(4))[0]
            if not (0 if allow_empty else 1) <= n < 80:
                raise ValueError(f'{path}: not a SIGPROC header (string length {n})')
            return f.read(n).decode()
        if read_str() != 'HEADER_START':
            raise ValueError(f'{path}: no HEADER_START')
        keys = {}
        ints = {'telescope_id', 'machine_id', 'data_type', 'nchans', 'nbits', 'nifs', 'nbeams', 'ibeam', 'barycentric',
                'pulsarcentric', 'nbins', 'nsamples', 'npuls'}
        doubles = {'fch1', 'foff', 'tstart', 'tsamp', 'src_raj', 'src_dej', 'az_start', 'za_start', 'refdm', 'period'}
        while True:
            key = read_str()
            if key == 'HEADER_END':
                break
            if key in ('source_name', 'rawdatafile'):
                keys[key] = (None, 's', read_str(allow_empty=True))
            elif key in ints:
                keys[key] = (f.tell(), '<i', struct.unpack('<i', f.read(4))[0])
            elif key in doubles:
                keys[key] = (f.tell(), '<d', struct.unpack('<d', f.read(8))[0])
            elif key == 'signed':
                keys[key] = (f.tell(), '<B', struct.unpack('<B', f.read(1))[0])
            else:
                raise ValueError(f'{path}: unknown header keyword {key}')
        size = f.tell()
        f.seek(0)
        return f.read(size), keys


def patched(header, keys, **values):
    h = bytearray(header)
    for k, v in values.items():
        if k in keys and keys[k][0] is not None:
            off, fmt, _ = keys[k]
            h[off:off + struct.calcsize(fmt)] = struct.pack(fmt, v)
    return bytes(h)


def copy_bytes(src, dst, offset, nbytes):
    src.seek(offset)
    while nbytes > 0:
        b = src.read(min(CHUNK, nbytes))
        if not b:
            raise IOError('unexpected end of file')
        dst.write(b)
        nbytes -= len(b)


def cmd_split(args):
    header, keys = read_header(args.infile)
    nchans, nbits = keys['nchans'][2], keys['nbits'][2]
    tsamp, tstart = keys['tsamp'][2], keys['tstart'][2]
    if nchans * nbits % 8:
        sys.exit('nchans*nbits must be a multiple of 8')
    bps = nchans * nbits // 8
    nsamp = (os.path.getsize(args.infile) - len(header)) // bps
    per = nsamp // args.parts
    os.makedirs(args.outdir, exist_ok=True)
    with open(args.infile, 'rb') as src:
        for k in range(args.parts):
            a = k * per
            b = nsamp if k == args.parts - 1 else a + per
            if k + 1 == args.drop:
                print(f'p{k + 1}: samples [{a}, {b}) dropped')
                continue
            h = patched(header, keys, tstart=tstart + a * tsamp / 86400.0, nsamples=b - a)
            out = os.path.join(args.outdir, f'p{k + 1}.fil')
            with open(out, 'wb') as dst:
                dst.write(h)
                copy_bytes(src, dst, len(header) + a * bps, (b - a) * bps)
            print(f'{out}: samples [{a}, {b})')


def cmd_downsample(args):
    import numpy as np
    header, keys = read_header(args.infile)
    nchans, nbits, N = keys['nchans'][2], keys['nbits'][2], args.factor
    if nbits not in (1, 2, 4, 8, 16):
        sys.exit('downsample supports 1-, 2-, 4-, 8- and 16-bit input')
    dt = np.dtype('<u2') if nbits == 16 else np.uint8
    max_sum = N * (2 ** nbits - 1)
    out_nbits, odt = (8, np.uint8) if max_sum <= 255 else (16, np.dtype('<u2')) if max_sum <= 65535 else (32, np.dtype('<u4'))
    bps = nchans * nbits // 8
    nsamp = (os.path.getsize(args.infile) - len(header)) // bps
    nout = nsamp // N
    h = patched(header, keys, nbits=out_nbits, tsamp=keys['tsamp'][2] * N, nsamples=nout)
    block = max(1, (CHUNK // bps) // N)  # output samples per chunk
    with open(args.infile, 'rb') as src, open(args.outfile, 'wb') as dst:
        dst.write(h)
        src.seek(len(header))
        for s in range(0, nout, block):
            k = min(block, nout - s)
            x = np.frombuffer(src.read(k * N * bps), dtype=dt)
            if nbits < 8:  # byte j holds channels j*(8/nbits)... with the first channel in the lowest bits
                per, mask = 8 // nbits, (1 << nbits) - 1
                x = np.stack([(x >> (i * nbits)) & mask for i in range(per)], axis=-1)
            x = x.reshape(k, N, nchans)
            dst.write(x.astype(np.uint64).sum(axis=1).astype(odt).tobytes())
    print(f'{args.outfile}: {nout} samples, {out_nbits}-bit, tsamp {keys["tsamp"][2] * N}')


def cmd_flip(args):
    import numpy as np
    header, keys = read_header(args.infile)
    nchans, nbits = keys['nchans'][2], keys['nbits'][2]
    if nbits not in (8, 16):
        sys.exit('flip supports 8- and 16-bit input')
    fch1, foff = keys['fch1'][2], keys['foff'][2]
    dt = np.uint8 if nbits == 8 else np.dtype('<u2')
    bps = nchans * nbits // 8
    nsamp = (os.path.getsize(args.infile) - len(header)) // bps
    h = patched(header, keys, fch1=fch1 + (nchans - 1) * foff, foff=-foff)
    block = max(1, CHUNK // bps)
    with open(args.infile, 'rb') as src, open(args.outfile, 'wb') as dst:
        dst.write(h)
        src.seek(len(header))
        for s in range(0, nsamp, block):
            k = min(block, nsamp - s)
            x = np.frombuffer(src.read(k * bps), dtype=dt).reshape(k, nchans)
            dst.write(np.ascontiguousarray(x[:, ::-1]).tobytes())
    print(f'{args.outfile}: {nsamp} samples, fch1 {fch1 + (nchans - 1) * foff}, foff {-foff}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('split')
    s.add_argument('infile')
    s.add_argument('outdir')
    s.add_argument('--parts', type=int, default=3)
    s.add_argument('--drop', type=int, default=0, help='leave part K (1-based) out')
    d = sub.add_parser('downsample')
    d.add_argument('infile')
    d.add_argument('outfile')
    d.add_argument('--factor', type=int, required=True)
    f = sub.add_parser('flip')
    f.add_argument('infile')
    f.add_argument('outfile')
    args = ap.parse_args()
    {'split': cmd_split, 'downsample': cmd_downsample, 'flip': cmd_flip}[args.cmd](args)


if __name__ == '__main__':
    main()
