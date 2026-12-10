# PSRFITS input, multi-file `-i`, and `--downsamp` for peasoup: design

Status: approved by the user 2026-12-10 ("okay ... lets continue"), with the changes below. The user decided on 2026-12-10:
- scales, offsets and weights follow **PRESTO's convention**: on by default; turn off with `-noscales`, `-nooffsets`,
  `-noweights`. There is **no `-scloffs` flag**;
- `--cdm` comes from CHAN_DM by default;
- **both** rescaling modes are built: constant, and re-measured every 10 s like digifil. An injection test (§7, test 9)
  decides the default;
- Parkes UWL is **parked**: MeerKAT first (§8). Branch: `feat/psrfits-input`, off `sigma_ranking_v3` (1746ced).

## 1. Intent

- peasoup should search MeerKAT PTUSE PSRFITS search-mode files (`.sf`) directly, with no filtool or digifil step
  before it, and with each subint's scales and offsets applied (dspsr's `-scloffs`).
- Recordings split in time (`file1.sf file2.sf ...`, about 8 s each for PTUSE) are given together as
  `peasoup -i file1 file2 ...` and joined into one observation. The same applies to SIGPROC filterbanks.
- `--downsamp N` adds N time samples together, as PRESTO's `-downsamp` does, for every input format.
- It must become one product with `fable_peasoup`'s `feat/coherent-search` and be tested by both sessions.
- The user's instruction: follow the conventions of the existing tools (dspsr, PRESTO, PulsarX), "years of experience
  has gone into those".

**Goals**
- PSRFITS search mode with 1, 2, 4, 8, 16 or 32 bits and 1 or 4 polarisations: PTUSE `INTEN` and `AABBCRCI`, plus
  other backends' `AABB` and `IQUV`.
- Multi-file joining for PSRFITS and SIGPROC, with dspsr's contiguity rule.
- `--downsamp` for every format.
- SIGPROC 32-bit (floating point) input, which today is silently misread (see §5.6).
- **The existing channel zapping (`-k/--killfile`) works for every input** (the user, 2026-12-10).
  - SIGPROC and PSRFITS, single or joined, with or without `--downsamp`.
  - Index 0 is always the highest-frequency channel, as in filtool/digifil filterbanks, so existing PTUSE killfiles
    stay valid.

**Non-goals (later or never)**
- Barycentring during dedispersion. The user wants it "eventually"; it gets its own design. This design only makes sure
  the header carries what it will need: RA/Dec, telescope and start MJD.
- Frequency averaging, RFI zapping, zero-DM filtering. filtool and digifil do these; peasoup keeps its killfile.
- Caching converted data on disk (Approach 2 below). It can be added later behind a flag.

**Anti-goals: this work fails, even if it runs, if**
- 1-, 2-, 4- or 8-bit SIGPROC input behaves differently in any way. One file with no new flags must give
  byte-identical output to the stock binary;
- files that are not contiguous are joined silently;
- scales or offsets are silently ignored on PTUSE data;
- or it breaks `feat/coherent-search` or makes the merge hard.

## 2. Approaches considered

1. **Convert while reading (chosen; the user answered "yeah" to the recommendation).**
   - The reader turns each chunk into what dedisp takes and hands it over. Nothing is written to disk.
   - Cost: peasoup re-reads the input once per block of DM trials (`--ram_limit_gb`, default 20 GB). For PTUSE that
     means re-reading the raw `.sf` files each time.
   - That is fine for a cluster search at one or a few DMs. A wide DM search needs `--downsamp` and/or a larger
     `--ram_limit_gb`.
2. **Convert once to a temporary filterbank on local disk.**
   - Cheap re-reads, but about 100–400 GB of node-local disk per PTUSE observation, and an extra full write.
   - Deferred; it can be added behind a flag if wide-DM PTUSE searches prove too slow.
3. **Floating-point input to dedisp.**
   - No 8-bit rounding, but it changes dedisp itself (a separate repo) and moves 4× more data to the GPU.
   - Rejected for now.

## 3. What the existing tools do (studied 2026-12-10)

| Topic | dspsr / digifil (2019 source + 2025 help) | PRESTO 5 | PulsarX filtool | Chosen here |
|---|---|---|---|---|
| File order | sorted by start time while checking contiguity; command-line order with `-cont` | command-line order; the first file must be earliest | sorted by start time | sorted by start time; command-line order with `--cont` (dspsr) |
| Contiguity test | `abs(gap) < 0.9·tsamp`, otherwise a **fatal** error (gap or overlap); `-cont` disables the check | gaps padded with channel means; overlap fatal | `abs(gap) > 0.5·tsamp` fatal; `--cont` joins end to end | **dspsr**: `abs(gap) < 0.9·tsamp`, else fatal, with the gap in s and samples (2025 message); `--cont` joins end to end in the given order |
| Header match | nchan, npol, nbit, rate (exact), centre freq, bandwidth, source, telescope | mostly warnings; SIGPROC fatal | none | fatal: nchan, nbits, npol, tsamp (exact), channel frequencies, telescope, source name (dspsr). The layout checks also stay on with `--cont`, since mismatched layouts cannot be joined (my call) |
| Joined start | earliest file | file 0 | earliest file | earliest file (the first given, with `--cont`) |
| PSRFITS start MJD | `STT_IMJD + (STT_SMJD+STT_OFFS)/86400 + NSUBOFFS·NSBLK·TBIN` | the same, but `OFFS_SUB` overrides NSUBOFFS | `STT + OFFS_SUB[0] − ½·NSBLK·TBIN` | the dspsr formula, with a warning if `OFFS_SUB[0] − ½·TSUBINT` disagrees by more than ½ sample (PTUSE: both give 0) |
| Scales/offsets | `(raw − |ZERO_OFF|)·DAT_SCL + DAT_OFFS`, per row; opt-in `-scloffs` | the same, times DAT_WTS; on when the file has non-trivial values | the same; opt-in `--scloffs`/`--wts` | the same formula, times DAT_WTS, re-read **every row**. **On by default, PRESTO convention** (the user's choice): `-noscales`, `-nooffsets` and `-noweights` turn them off; there is no `-scloffs` |
| DAT_WTS | never read | applied | opt-in | applied (PRESTO) |
| Sub-byte order (1/2/4-bit PSRFITS) | first channel in the most significant bits | MSB first | LSB first | **MSB first** (dspsr and PRESTO agree). SIGPROC stays LSB first, as dedisp expects |
| 2-bit levels | fixed table {−2, −0.5, 0.5, 2} | raw − ZERO_OFF | raw − ZERO_OFF | raw − ZERO_OFF (linear, matching how dedisp treats 2-bit SIGPROC; my call) |
| 16-bit | native int16 (byte-order risk) | signed | unsupported | signed big-endian through cfitsio |
| SIGNINT | ignored | ignored | ignored | honoured: SIGNINT=1 means signed 8-bit (warn if ZERO_OFF ≠ 0) |
| Polarisations | AA and BB rescaled separately, then (p0+p1)/√2; IQUV becomes (I+Q)/√2 (a bug) | AABB… gives AA+BB after scales; IQUV gives I | p0+p1, ignoring POL_TYPE | by POL_TYPE: `AABB*` → AA+BB after scales/offsets/weights; `IQUV`/`STOKE` → I; `INTEN`/`AA+BB`/npol=1 → as is; anything else → error |
| Frequencies | OBSFREQ + CHAN_BW·NCHAN | DAT_FREQ row 1; flips the band | DAT_FREQ; `--flip` | DAT_FREQ (first row); warn if not uniform, or if it disagrees with OBSFREQ/CHAN_BW (PTUSE's OBSBW is half the true bandwidth) |
| Channel order out | digifil output always descending | ascending internally | native | **always descending** (fch1 = highest, foff < 0), as digifil writes, so existing killfiles for filtool/digifil filterbanks stay valid |
| Downsampling | TScrunch **sums**, before Rescale | averages after subband dedispersion | sums, then normalises | **sums**, after pol/scale handling and before rescaling |
| Rescale to 8-bit | per channel mean and population σ; 10 s interval re-measured with a lag (default), or `-c` constant from the first block | float, no requantising | per 2 s segment (steps) | per channel mean/σ measured over the **first 10 s, then held constant**. PRESTO warns that per-block re-normalising "will put a nice periodicity in the data", and per-subint scales already follow gain changes. `--rescale_interval S` re-measures every S seconds, aligned to the start (optional, see §6) |
| 8-bit mapping | `round(x·127.5/6 + 127.5)`, clipped to 0–255 (σ = 21.25 counts) | – | mean 128, std 6 | **digifil's mapping** |
| Partial last subint | ignored (padding read as data) | whole subints only | honours NSTOT | honour NSTOT when > 0 (PulsarX), else NAXIS2·NSBLK |

## 4. Design

### 4.1 Command line

The existing options are unchanged. One new labelled block holds:
- `-i FILE [FILE ...]`: the first file as now. Further files are taken as extra unlabelled arguments, so
  `-i *.sf` works. All inputs must be the same format; the type is found from the file contents, not the extension
  (FITS starts with `SIMPLE  =`; SIGPROC starts with `HEADER_START`).
- `--cont`: join the files end to end, in the order given, ignoring their start times (dspsr `-cont`, PulsarX
  `--cont`).
- `--downsamp N` (default 1).
- PRESTO's `-noscales`, `-nooffsets`, `-noweights` (also with a double dash), each turning off one correction, as in
  `prepsubband`. There is no `-scloffs`.
- `--rescale_interval S`:
  - 0 = constant, measured over the first 10 s;
  - S > 0 = each channel re-measured every S s, intervals aligned to the start, each interval scaled by its own
    statistics.
  - Statistics are cached per interval, so re-reads give identical bytes.
  - The default is constant until test 9 decides.
- `--requantise` (developer): sends integer SIGPROC input through the float → rescale → 8-bit path. It exists so test 9
  can inject with inception, which writes only 1–16-bit SIGPROC, and still exercise the rescaling.
- `--cdm`: unchanged for SIGPROC. For PSRFITS input, if `--cdm` is not given it is taken from the file's `CHAN_DM`
  (the user's choice), printed, and recorded in the XML `cdm`. An explicit `--cdm` overrides it.
- The PRESTO/dspsr single-dash spellings `-downsamp`, `-cont`, `-noscales`, `-nooffsets` and `-noweights` are rewritten to the double-dash form
  before parsing. TCLAP would otherwise read `-downsamp` as `-d ownsamp`, since `-d` is `--timeseries_dump_dir`.

### 4.2 Reader layer (new files; `SigprocFilterbank` untouched)

- **`include/data_types/psrfits.hpp`: `PsrfitsFile`**, one file, using cfitsio.
  - Reads the header keys above, and the rows on demand, as `(scale/offset/weight-corrected, pol-summed float, nchan)`
    per sample, in descending frequency order.
- **`SigprocSource`**: a thin wrapper that reads raw packed bytes from one SIGPROC file at its native bit depth.
- **`include/data_types/multifile.hpp`: `MultiFileFilterbank : public Filterbank`**.
  - Holds the list of sources: sorted, checked for contiguity and header match, and mapped onto one sample axis.
  - Its `load_gulp(start, n)` fills the buffer dedisp reads, crossing file boundaries as needed.
  - `get_tsamp()`, `get_effective_nsamps()` and the header refer to the joined and downsampled data.
  - What it hands dedisp:

    | Input | Bits to dedisp | How |
    |---|---|---|
    | SIGPROC 1/2/4/8/16-bit, no downsampling | native | raw bytes passed through. Bytes per sample are whole because nchan·nbits is a multiple of 8; otherwise it is an error |
    | SIGPROC 1/2/4/8/16-bit, `--downsamp N` | 8 if N·max fits in 255, else 16 | unpack, add whole numbers, repack. Exact, no rescaling |
    | SIGPROC 32-bit float | 8 | add (if downsampling), rescale per channel, digifil 8-bit mapping |
    | PSRFITS (any) | 8 | scales/offsets/weights, pol sum, add (if downsampling), rescale, 8-bit mapping |

  - Rescale statistics:
    - measured from the first 10 s (after downsampling), over the joined stream;
    - stored for the run, so every DM block and every gulp overlap uses exactly the same numbers;
    - the result is deterministic.
  - A zero-variance channel (e.g. weight 0) maps to a constant 127.5→128, as digifil does.
- **Choice of reader in `main()`:**
  - Exactly one SIGPROC file, `--downsamp 1`, and nbits ≠ 32: the existing `SigprocFilterbank`, so stock behaviour is
    byte-identical.
  - Anything else: `MultiFileFilterbank`.
  - `Dedisperser` already takes a `Filterbank&` and uses only `load_gulp`, `get_data` and `get_nbits`, so it needs no
    change.
- **Channel zapping:** `set_killmask` sizes the mask from `get_nchans()`, which the new reader reports after any
  band flip, so `-k` works unchanged.
  - A killfile whose length differs from nchan gives the existing warning.
  - The rescale statistics are per channel, so zapped channels don't affect the others.
- **Writer and pepoch accessors:** the `get_segment_pepoch_*` accessors become virtual on `Filterbank`, and the
  `MultiFileFilterbank` implements them.
  - `OutputFileWriter::add_segment_parameters` and `add_candidates` change their parameter from `SigprocFilterbank&`
    to `Filterbank&`.
  - Their bodies are unchanged; `add_candidates` is shared with `feat/coherent-search` (§4.4).

### 4.3 Header and XML

- `add_header` gets an overload that takes the header object instead of re-reading the file. The existing
  `add_header(filename)` stays for the stock path.
- PSRFITS → SIGPROC header fields:
  - source_name ← SRC_NAME;
  - src_raj/src_dej ← RA/DEC, converted to sigproc `hhmmss.s` form;
  - tstart ← the joined start MJD;
  - tsamp ← TBIN·N;
  - fch1/foff ← descending DAT_FREQ;
  - nbits ← the bits handed to dedisp;
  - telescope_id: MeerKAT 64, as filtool writes (else 0, with a warning);
  - nsamples ← the joined, downsampled count;
  - rawdatafile ← the first file.
- New elements are written **only on the new path**, appended under `search_parameters`:
  - `input_format`, `input_files` (one entry per file, in joined order), `downsamp`, `cont`, `requantise`;
  - `scales`, `offsets`, `weights` only for PSRFITS input (the columns exist only there);
  - `rescale_interval` only when the data are rescaled to 8 bits (PSRFITS, 32-bit, reversed SIGPROC, `--requantise`).

### 4.4 Coexisting with `feat/coherent-search` (`fable_peasoup`, Hercules)

The user's naming: this is the **coherent harmonic sum** (`--harmonic_sum incoherent|coherent`); never call it
"coherent search". Updates from `fable_peasoup` on 2026-12-10:
- There is no `both` mode and no second XML writer.
- With no backward-compatible aliases, the re-scorer options are renamed:
  - `--coherent` → `--rescore_coherent`;
  - `--coh_nharms` → `--rescore_nharms`;
  - `--min_coh_snr` → `--rescore_min_snr`;
  - `--rank_by_coherent` → `--rank_by_rescore`.
- `--help` will be grouped (`--help_advanced`) once, on `integration/next`.
- Every injected-pulsar test uses the inception injector.

The rest of this section is as `fable_peasoup` first reported it; the paragraphs above take precedence.

What it touches, as `fable_peasoup` reported:
- new `src/coherent_search.cu` and `include/transforms/coherent_search.hpp`;
- declarations appended to `kernels.h`;
- one object added to the Makefile;
- its own `cmdline.hpp` block;
- in `pipeline_multi.cu`, the Worker and the code after the join only;
- in `output_stats.hpp`, `add_search_parameters` and two elements appended in `add_candidates`;
- two fields in `candidates.hpp`.

It reads the per-trial complex spectrum inside the Worker, not the `-d` dump, and needs only tsamp, nsamples and the
FFT size. It gets those from `filobj`/`trials` as today, so they are automatically the joined and downsampled values.

Where the branches overlap:
- the `OBJECTS`/`LIBS` lines in the Makefile;
- `cmdline.hpp` (separate blocks);
- the `add_candidates` parameter type;
- its second writer in `both` mode, which calls `add_header`/`add_segment_parameters` "the same way main() does".

Rules:
- Whichever branch lands second rebases onto the first.
- `integration/next` is that rebased branch.
- Each session tells the other before changing a shared signature.

### 4.5 Size and memory

- PTUSE UHF is 4096 channels × 15.06 µs.
- One 1 M-sample dedisp gulp is 4 GB of 8-bit data, so the default `--dedisp_gulp` is fine.
- The raw rows (64 MB each) are converted with OpenMP.
- Sample counts are 64-bit inside the new code. peasoup's `unsigned int total_nsamps` allows up to 4.29 × 10⁹, which
  is enough: a 1.7 h PTUSE observation is 4.1 × 10⁸ samples.

## 5. Constraints and facts this rests on

1. PTUSE 2022+ UHF: 4096 ch, 4 pol `AABBCRCI`, 8-bit, ZERO_OFF 127.5, NSBLK 4096, 129 rows ≈ 7.96 s, 8.7 GB per
   file. DAT_SCL/DAT_OFFS are per pol × chan and change every row. DAT_WTS are all 1. DAT_FREQ ascends 544→1087.9 MHz.
   OBSBW says 272 (wrong). STT_* is per file and NSUBOFFS is always 0.
2. PTUSE 2021-01–05: 4096 ch, 1 pol `INTEN`, 8-bit, 9.57 µs. 2021-11: 1024 ch, 4 pol `AABBCRCI`, 9.41 µs.
3. Consecutive PTUSE files line up within 1 µs (7.956841 s steps). One known gap is 446 s
   (`_NGC1851_C01` 2025-08-29).
4. dedisp takes unsigned 1/2/4/8/16/32-bit samples. It needs channels in descending frequency (its delay table uses
   `f0 + c·df`).
5. **Bug today:** SIGPROC 32-bit (floating point) files are passed to dedisp as unsigned 32-bit integers, so they are
   searched as garbage without an error.
6. cfitsio is not in the current image (Ubuntu 22.04). It is added to the image build (`libcfitsio-dev`, or the source
   tarball when the build node has no internet), and to `Dockerfile`/`Makefile` (`-lcfitsio`).

## 6. Left to the builder (decided as stated unless the user objects)

- Exact names of the new XML elements; wording of error messages (dspsr-like, including the gap in seconds and
  samples).
- Thread counts for the conversion; cfitsio buffering.

## 7. Testing (both sessions; nothing is merged without these)

1. **Identity (anti-goal 1).** One SIGPROC file, no new flags, the new binary against `peasoup_stock`, on one masked
   file in one job: byte-identical XML candidates. Run for:
   - 1-bit (PMPS beam);
   - 2-bit (LowLat beam);
   - 4-bit and 8-bit (made from a PTUSE file with `digifil -b 4` / `-b 8`).
2. **Split and join.**
   - Each file above, split into 3 SIGPROC parts with correct `tstart`: `-i p1 p2 p3` gives the same candidates as the
     unsplit file.
   - Shuffled order gives the same result.
   - Dropping the middle part gives the contiguity error.
   - The same with `--cont` runs and records `cont`.
3. **Downsampling** (any injected-pulsar variant of these tests uses the inception injector, per the user).
   On Hercules, `fable_peasoup` will also run `-i chunk1 … chunk29 --downsamp 16` on a raw MeerKAT M70 product
   (29 SIGPROC chunks at 7.53 µs), as a realistic multi-file case.
   - The reader's output equals an exact NumPy sum (a small standalone test program).
   - A known pulsar's S/N with `--downsamp 1/2/4` behaves as expected.
4. **PSRFITS.**
   - NGC 1851A (4.99 ms) from the PTUSE `.sf` files, `peasoup -i *.sf` against peasoup on `digifil -scloffs -b 8`
     output: the same candidate, S/N within a few percent (not byte-identical: different rescale statistics and
     polarisation summing, see §3).
   - Repeat for the `INTEN` and 1024-channel eras.
   - A synthetic PSRFITS file (written with astropy) checks:
     - MSB-first unpacking at 1/2/4 bits;
     - the scale/offset/weight formula;
     - band flipping;
     - start MJD;
     - NSTOT;
     - the IQUV and AABB polarisation paths.
5. **32-bit:** `digifil -b -32 -I 0` output gives the same detection as the 8-bit file.
6. **Channel zapping:**
   - The same killfile on a SIGPROC file, on its split-and-joined copy, and on a downsampled copy gives identical
     dedisp masks and candidates.
   - On PSRFITS, zapping a band of channels known to hold RFI removes it, and indexing matches the digifil
     filterbank.
7. **Cross-review:** `fable_peasoup` reviews the diff, builds it on Hercules and runs tests 1–2 on LowLat. I review
   `feat/coherent-search` the same way.
8. **Integration:** on `integration/next`, rerun 1 with both features' flags off, and the coherent-search validation
   with PSRFITS input.

9. **Rescale mode comparison (decides the default).**
   - Make a 3–5 min PTUSE subset into a 16-bit SIGPROC file with `digifil -scloffs -b 16 -I 0 -s <factor>`. This
     applies the per-subint scales but does no normalising, so the raw gain and bandpass variation survive.
   - Inject a grid of fake pulsars (period, DM, S/N) with inception.
   - Search with `--requantise --rescale_interval 0` and with `--rescale_interval 10`.
   - Compare recovered S/N and sigma, candidate counts, and the power near 0.1 Hz and its harmonics.
   - The real NGC 1851 pulsars in the same data give a free extra check.

**Test data (NT):**
- PTUSE:
  - 2022+ UHF `AABBCRCI`: `/fred/oz005/search/J0514-4002E/2026-11-21-03:11:20/1/816/`;
  - `INTEN` era: `/fred/oz005/search/J0514-4002A/2021-01-15-15:00:59/3/1284/`;
  - 1024-channel era: `/fred/oz005/search/J0514-4002A/2021-11-07-01:48:37/1/816/`.
- PMPS 1-bit and LowLat 2-bit beams, with the masks from the existing validation jobs in
  `xml_candidate_study/jobs/`.
- digifil: `module use /apps/users/pulsar/{common,milan/gcc-11.3.0}/modulefiles; module load psrhome/latest dspsr`.
- PSRFITS tests use a **subset** of each observation: about 20–40 files, 3–5 min. A whole PTUSE observation is about
  6.7 TB, and its 8-bit digifil reference would be about 1.7 TB.

GPU jobs run on NT (P100) and Hercules, at most 20 at a time, and only with the user's OK for each `sbatch` batch.

## 8. Parkes UWL (requested 2026-12-10; parked by the user: "ignore parkes UWL for now")

The user wants Parkes UWL (Medusa) search-mode data supported too. The data's location and format are not yet known:
- the old UWL scripts in `/fred/oz002/vishnu/LOWLAT` read converted `*_Lband.fil` filterbanks;
- `LOWLAT/uwl_data` no longer exists.

Once a sample file is available, check:
- nbits;
- npol and POL_TYPE;
- the channel count;
- the sign of the scales and offsets;
- whether one observation is split into frequency **sub-band** files rather than (or as well as) time chunks. Joining
  in frequency would be a separate addition to the reader layer.
