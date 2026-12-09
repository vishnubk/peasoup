# PSRFITS input, multi-file `-i`, `--downsamp` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** peasoup reads PSRFITS search-mode data and several time-split SIGPROC or PSRFITS files as one observation,
with optional time downsampling. Today's single-file SIGPROC behaviour stays byte-identical.

**Architecture:**
- A new reader layer has three parts:
  - per-file sources (`SigprocSource`, `PsrfitsFile`) behind one `InputSource` interface;
  - a `ChannelRescaler`;
  - a `MultiFileFilterbank : Filterbank`. It joins the sources on one sample axis, downsamples, and delivers what
    dedisp takes through the existing `load_gulp` path.
- `main()` keeps the existing `SigprocFilterbank` for exactly one SIGPROC file at 1–16 bits with no new flags. It uses
  `MultiFileFilterbank` for everything else.

**Tech Stack:** C++17 host code, CUDA 12.6 (unchanged), dedisp, cfitsio (new), TCLAP. Tests are standalone C++
programs; fixtures are written by Python/astropy (presto5 container).

**Spec:** `docs/superpowers/specs/2026-12-10-psrfits-input-design.md` (approved 2026-12-10).

## Global Constraints

**Behaviour**
- One SIGPROC file, 1/2/4/8/16-bit, no new flags → the existing `SigprocFilterbank` path. Output (XML and candidates)
  must be byte-identical to `peasoup_stock`.
- Contiguity: files are sorted by start MJD.
  - Test: `fabs(start[k] − (start[k−1] + nsamp[k−1]·tsamp)) < 0.9·tsamp`, otherwise fatal.
  - Error text: `file K (PATH) is not contiguous with file J (PATH): time gap = G s or S samples (use --cont to join
    regardless)`.
  - `--cont`: no sort, no time check, joined in the order given.
  - The layout checks still apply: nchans, nbits, npol, exact tsamp, fch1/foff to within 1e-6 MHz, format.
- PSRFITS:
  - value = `((raw − |ZERO_OFF|)·DAT_SCL[p·nchan+c] + DAT_OFFS[p·nchan+c])·DAT_WTS[c]`, re-read every row.
  - Defaults on; `-noscales`/`-nooffsets`/`-noweights` turn each off. **No `-scloffs` flag.**
  - Sub-byte samples are MSB-first. 16-bit is signed. SIGNINT=1 means signed 8-bit.
  - Polarisations by POL_TYPE: `AABB*` → p0+p1; `IQUV`/`STOKE` → p0; `INTEN`/`AA+BB`/npol=1 → as is; else a fatal
    error.
  - Frequencies come from DAT_FREQ of row 1, always delivered **descending** (fch1 = highest, foff < 0).
  - Start MJD = `STT_IMJD + (STT_SMJD + STT_OFFS)/86400 + NSUBOFFS·NSBLK·TBIN/86400`. Warn if
    `OFFS_SUB[0] − ½·NSBLK·TBIN` differs from `NSUBOFFS·NSBLK·TBIN` by more than ½·TBIN.
  - Sample count = NSTOT if NSTOT > 0, else NAXIS2·NSBLK.
  - `--cdm`: if not given on the command line, use CHAN_DM of the first PSRFITS file.
- Downsampling (`--downsamp N`, default 1):
  - Sums N consecutive samples of the joined stream; trailing samples (< N) are dropped.
  - The integer path outputs the smallest of 8/16/32 bits holding N·(2^nbits−1), exact.
  - The float path sums before rescaling.
- Rescaling (float path: PSRFITS, SIGPROC 32-bit, `--requantise`):
  - per channel, mean and population σ over the first 10 s (after downsampling) when `--rescale_interval 0`
    (the default);
  - each S-second interval aligned to the start uses its own statistics when `--rescale_interval S` > 0;
  - σ = 0 → σ := 1;
  - output = `clamp((int)(((x−mean)/σ)·127.5/6 + 127.5 + 0.5), 0, 255)`.
- Single-dash spellings `-downsamp`, `-cont`, `-noscales`, `-nooffsets`, `-noweights` are rewritten to `--` before
  TCLAP parses (`-d` is `--timeseries_dump_dir`).
- `-k/--killfile` works on every input. Index 0 is the highest-frequency channel.
- New XML elements are written only when `MultiFileFilterbank` is used. They are appended at the end of
  `search_parameters`.
- Units after downsampling: `--start_sample`/`--nsamples` count output (downsampled) samples.

**Process**
- cfitsio must be inside the Apptainer image; the Dockerfile is updated at integration, not on this branch.
- Git: author `vishnubk` (`git -c user.name=vishnubk commit`), **no AI trailers**.
  - Commit only on `feat/psrfits-input`.
  - Never push to master, dev or sigma_ranking_v3; never force-push.
- Overlap with `fable_peasoup`'s `feat/coherent-search`:
  - Don't touch the Worker, `kernels.cu`/`kernels.h`, `candidates.hpp`, or the bodies of `add_candidates`.
  - Keep cmdline additions in one labelled block.
- HPC:
  - every `sbatch` needs the user's OK; at most 20 jobs at a time;
  - no heavy compute or multi-core builds on the login node. Unit tests built single-threaded and run on tiny fixtures
    are OK there;
  - nvcc builds go in a CPU job.
- Paths:
  - write only under `/fred/oz500/users/vishnu/dev`;
  - `/fred/oz005/search/**` and `/fred/oz002/rsengar/**` are read-only.

## Review Focus

1. **A killfile made for PSRFITS's native ascending order** would zap the wrong channels. With `-k`, print
   `killfile: channel 0 = <fch1> MHz, channel N-1 = <flast> MHz` (Task 6 test).
2. **The same file listed twice** (or two beams of one session) must give the overlap error, not doubled data
   (Task 5 test).
3. **Mixed formats in one `-i` list** must give `all inputs must be the same format` (Task 5 test).
4. **A joined count above `INT_MAX`** (`SigprocHeader::nsamples` is `int`; UHF 7.53 µs × 4.5 h): fatal error
   suggesting `--downsamp` (Task 5 test).
5. **`--nsamples`/`--start_sample` with `--downsamp`** are in output samples, and the XML `segment_parameters` show
   them consistently (Task 6 test).

---

### Task 0: Dev image with cfitsio, test harness, Makefile

**Files:**
- Create: `containers/peasoup_dev.def`, `tests/Makefile.tests`, `tests/test_util.hpp`, `tests/fixtures/make_fixtures.py`,
  `jobs/build_dev_image.sbatch`
- Modify: `Makefile` (LIBS `+= -lcfitsio`; target `tests: ` → `$(MAKE) -f tests/Makefile.tests`), `.gitignore`
  (`tests/fixtures/out/`, `bin/tests/`)

**Interfaces:**
- Produces:
  - `tests/test_util.hpp`: `CHECK(cond)`, `CHECK_EQ(a,b)`, `CHECK_NEAR(a,b,tol)`, `CHECK_THROWS(expr, substring)`,
    `int test_main_result()`. Failures print file:line, and `main` returns non-zero.
  - Each test file is one `int main()`.
  - `make tests` builds `bin/tests/test_*` with g++ `-std=c++17 -O1 -I./include -I/usr/local/cuda/include
    -I/usr/local/include`, linking `-lcfitsio -L/usr/local/cuda/lib64 -lcudart -L/usr/local/lib -ldedisp`.
  - `make run-tests` runs every one of them.
  - `tests/fixtures/make_fixtures.py OUTDIR` writes every fixture named in Tasks 2–5. For each it also writes
    `NAME.expected` (raw little-endian bytes of what the reader must produce) plus `NAME.json` (expected header
    values).
- Dev image:
  - `/fred/oz500/users/vishnu/dev/images/peasoup_dev_<commit>.sif`, built `Bootstrap: localimage` from a **copy** of
    `peasoup_coherent_d5c7e55.sif`.
  - `%files` brings in the cfitsio source tarball (downloaded once on the login node into
    `/fred/oz500/users/vishnu/dev/src/`) and the branch checkout.
  - `%post` builds cfitsio into `/usr/local` (`./configure --prefix=/usr/local && make -j4 && make install`), then
    `make -j8` for peasoup. The existing `peasoup_stock` and `peasoup` are kept, and the new binary goes in as
    `peasoup_dev`.

- [ ] **Step 1:** Write `tests/test_util.hpp` and `tests/test_smoke.cpp` (`CHECK_EQ(1,1)`) plus `tests/Makefile.tests`.
- [ ] **Step 2:** Write `containers/peasoup_dev.def` and `jobs/build_dev_image.sbatch` (CPU, 8 cores, 1 h,
  `--tmp=40G`, build in `$JOBFS`, fakeroot). Ask the user for OK, then submit.
  Expected: the image exists, and `apptainer exec IMG sh -c 'ls /usr/local/lib/libcfitsio*'` lists the library.
- [ ] **Step 3:** Run `apptainer exec IMG make -C <repo> tests run-tests` on the login node (single-threaded, seconds).
  Expected: `test_smoke: PASS`.
- [ ] **Step 4:** Write a skeleton `tests/fixtures/make_fixtures.py` (argument parsing, plus SIGPROC and PSRFITS writer
  helpers) and run it in the presto5 container. Expected: OUTDIR is created.
- [ ] **Step 5:** Commit: `Dev image def with cfitsio, unit-test harness, fixture generator`.

### Task 1: Command line

**Files:**
- Modify: `include/utils/cmdline.hpp`. Add new fields to `CmdLineOptions` and **one** labelled block
  `// ---- input reader (feat/psrfits-input) ----`.
- Test: `tests/test_cmdline.cpp`

**Interfaces:**
- Produces, as `CmdLineOptions` fields:
  - `std::vector<std::string> infilenames` (`infilename` stays the first);
  - `bool cont`, `unsigned downsamp`, `bool noscales`, `bool nooffsets`, `bool noweights`;
  - `double rescale_interval`, `bool requantise`;
  - `bool cdm_given` (true when `--cdm` was on the command line).
- Produces the free function `std::vector<std::string> normalise_presto_style_args(int argc, char** argv)`, used
  inside `read_cmdline_options` before TCLAP parses.
- TCLAP: `--downsamp` (`ValueArg<unsigned>`, default 1), `--cont`, `--noscales`, `--nooffsets`, `--noweights`,
  `--rescale_interval` (`ValueArg<double>`, 0), `--requantise`.
  - Extra input files: `UnlabeledMultiArg<std::string> arg_more_inputs("more_inputs", "further input files after -i",
    false, "file")`.
  - `cdm_given = arg_cdm.isSet()`.

- [ ] **Step 1: Write the failing tests** in `tests/test_cmdline.cpp`:
  - `-i a.fil` → `infilenames=={"a.fil"}`, `downsamp==1`, every new bool false, `rescale_interval==0`.
  - `-i a.sf b.sf c.sf -downsamp 4 -cont -noweights` → 3 files in the given order, `downsamp==4`, `cont`, `noweights`,
    and `!noscales`.
  - `-i a.fil -d /tmp/x` → `timeseries_dump_dir=="/tmp/x"`, `downsamp==1` (no clash).
  - `--cdm 52` → `cdm_given && cdm==52`; no `--cdm` → `!cdm_given`.
  - `-scloffs` → `read_cmdline_options` returns false (unknown flag).
- [ ] **Step 2:** `make tests run-tests` → test_cmdline FAILS (fields missing).
- [ ] **Step 3:** Implement the fields, the block and `normalise_presto_style_args`. It maps exactly `-downsamp`,
  `-cont`, `-noscales`, `-nooffsets`, `-noweights` to `--…`; every other argument is unchanged.
- [ ] **Step 4:** `make tests run-tests` → PASS.
- [ ] **Step 5:** Commit: `cmdline: multi-file -i, --downsamp, --cont, -noscales/-nooffsets/-noweights, rescale options`.

### Task 2: `InputSource` interface, format sniffing, `SigprocSource`

**Files:**
- Create: `include/data_types/input_source.hpp`, `include/data_types/sigproc_source.hpp`
- Test: `tests/test_sigproc_source.cpp`. Fixtures: `sig_{1,2,4,8,16}bit.fil`, `sig_f32.fil`, `sig_badmagic.bin`.

**Interfaces:**
- Produces (`input_source.hpp`):

```cpp
enum class InputFormat { Sigproc, Psrfits };
struct SourceInfo {
  std::string path; InputFormat format;
  unsigned nchans; int nbits; unsigned npol;      // as stored
  double tsamp, tstart_mjd; uint64_t nsamples;    // s, MJD of first sample
  double fch1, foff;                              // MHz, as DELIVERED (foff < 0)
  std::string source_name; int telescope_id; double src_raj, src_dej; // sigproc encodings
  double chan_dm;                                 // PSRFITS CHAN_DM, else 0
  SigprocHeader sigproc;                          // SIGPROC sources: header as read
};
struct PsrfitsOptions { bool scales = true, offsets = true, weights = true; };
class InputSource {
 public:
  virtual ~InputSource() = default;
  virtual const SourceInfo& info() const = 0;
  virtual bool supports_raw() const = 0;   // packed bytes usable by dedisp as-is
  virtual void read_raw(uint64_t start, uint64_t n, uint8_t* out) = 0;   // n*nchans*nbits/8 bytes
  virtual void read_float(uint64_t start, uint64_t n, float* out) = 0;   // n*nchans, descending freq
};
InputFormat sniff_format(const std::string& path);   // throws "unrecognised input format: PATH"
std::unique_ptr<InputSource> open_source(const std::string& path, const PsrfitsOptions&);
```

- `SigprocSource`:
  - `supports_raw()` is true for nbits 1/2/4/8/16 and false for 32.
  - `read_float` unpacks sigproc LSB-first sub-byte samples, uint16 and float32.
  - It throws if `nchans·nbits % 8 != 0`.

- [ ] **Step 1: Failing tests:**
  - for each `sig_*` fixture, `read_raw(0,N)` equals the fixture's data bytes;
  - `read_float(3, 5)` equals `NAME.expected` (floats);
  - info fields equal `NAME.json`;
  - `sniff_format` gives Sigproc for `.fil` and throws on `sig_badmagic.bin`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement, using `read_header` from `header.hpp` for the SIGPROC header.
  **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit: `InputSource interface and SigprocSource (1-32 bit)`.

### Task 3: `PsrfitsFile`

**Files:**
- Create: `include/data_types/psrfits.hpp`
- Test: `tests/test_psrfits.cpp`. Fixtures (the generator computes each `.expected` with NumPy, using exactly the
  Global Constraints formulas):
  - `pf_8bit_aabbcrci_asc.sf`: 16 ch, 4 pol, ascending; DAT_SCL/OFFS differ per row and per pol; one channel weight 0.
  - `pf_8bit_inten.sf`
  - `pf_4bit_msb.sf`, `pf_2bit_msb.sf`, `pf_1bit_msb.sf`
  - `pf_16bit_signed.sf`
  - `pf_8bit_signint.sf` (SIGNINT=1, ZERO_OFF=0)
  - `pf_iquv.sf`
  - `pf_desc_freq.sf`
  - `pf_nstot_partial.sf` (NSTOT < NAXIS2·NSBLK)
  - `pf_nsuboffs.sf` (NSUBOFFS=3, OFFS_SUB consistent)
  - `pf_offs_sub_mismatch.sf`
  - `pf_bad_poltype.sf` (`XXYY`)

**Interfaces:**
- Consumes: `InputSource`, `SourceInfo`, `PsrfitsOptions` (Task 2).
- Produces: `class PsrfitsFile : public InputSource`.
  - `supports_raw()` is false.
  - `read_float` returns corrected, pol-combined, descending-frequency floats across row boundaries.
  - `info().nbits` is the stored nbits.
  - A row's scales, offsets and weights are read when that row is first touched (one-row cache).

- [ ] **Step 1: Failing tests:**
  - each fixture's `read_float` over a span crossing a row boundary equals `.expected`;
  - the `-noscales`, `-nooffsets` and `-noweights` variants on `pf_8bit_aabbcrci_asc` equal their own `.expected`;
  - `info().tstart_mjd` equals the json value within 1e-12 days (the `pf_nsuboffs` case);
  - `pf_offs_sub_mismatch` prints a warning containing `OFFS_SUB` (capture stderr);
  - `pf_nstot_partial` → `nsamples == NSTOT`;
  - `pf_bad_poltype` throws `unsupported POL_TYPE XXYY`;
  - `pf_8bit_aabbcrci_asc` has OBSBW set to half the true bandwidth (the PTUSE quirk): the reader uses DAT_FREQ, and
    stderr gets one warning containing `OBSBW`;
  - `fch1 > fch1 + (nchans−1)·foff` for every fixture.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement with cfitsio (`fits_read_key`, `fits_get_colnum`, `fits_read_col`
  for DAT_*, `fits_read_col_byt` for DATA). **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit: `PsrfitsFile: PSRFITS search-mode reader (1-32 bit, scales/offsets/weights, POL_TYPE, flip)`.

### Task 4: `ChannelRescaler`

**Files:**
- Create: `include/data_types/rescaler.hpp`
- Test: `tests/test_rescaler.cpp` (synthetic arrays, no fixtures).

**Interfaces:**
- Produces:

```cpp
class ChannelRescaler {
 public:
  using Fetch = std::function<void(uint64_t start, uint64_t n, float* out)>; // out: n*nchans
  ChannelRescaler(unsigned nchans, uint64_t total_nsamps, uint64_t stats_nsamps, uint64_t interval_nsamps, Fetch fetch);
  void quantise(uint64_t start, uint64_t n, const float* in, uint8_t* out); // in/out: n*nchans
  static uint8_t digitise(float z);    // clamp((int)(z*127.5f/6 + 127.5f + 0.5f), 0, 255)
};
```

- `interval_nsamps == 0` means constant mode, with statistics from `[0, min(stats_nsamps, total))`.
- Otherwise interval k = `[k·I, min((k+1)·I, total))`, with statistics from that interval itself, cached in a
  `std::map<uint64_t, Stats>`.
- Statistics are computed in double.

- [ ] **Step 1: Failing tests:**
  - `digitise(0)==128`, `digitise(6)==255`, `digitise(-7)==0`, `digitise(1)==149`;
  - constant mode: channel c = `c + (c+1)·pattern` gives `out == digitise((x−mean)/σ)` against a double-precision
    reference;
  - a channel with σ=0 gives all 128;
  - interval mode: data whose mean steps every interval gives every interval centred on 128 (its mean maps to 127/128);
  - **determinism:** quantising `[0,T)` in one call equals chunks `[0,a)+[a,b)+[b,T)` for 3 random splits, in both
    modes.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit: `ChannelRescaler: digifil 8-bit mapping, constant and per-interval statistics`.

### Task 5: `MultiFileFilterbank`

**Files:**
- Create: `include/data_types/multifile.hpp`
- Modify: `include/data_types/filterbank.hpp`
  - move `unsigned int size` from `SigprocFilterbank` to `Filterbank` (initialised to 0);
  - add `virtual double get_segment_pepoch_accel_search() { return -1; }` and
    `virtual double get_segment_pepoch_template_bank() { return -1; }` to `Filterbank`, which `SigprocFilterbank`
    overrides with its existing bodies, unchanged.
- Test: `tests/test_multifile.cpp`. Fixtures:
  - `split_{1,2,8}bit/{whole.fil,p1.fil,p2.fil,p3.fil}`, the parts with correct `tstart`;
  - `split_gap/` (p2 removed);
  - `split_layout/` (p2 has a different nchans);
  - `pf_split/{p1,p2}.sf` (contiguous PSRFITS);
  - `split_f32/`.

**Interfaces:**
- Consumes: Tasks 2–4.
- Produces:

```cpp
struct MultiFileOptions { bool cont=false; unsigned downsamp=1; PsrfitsOptions psrfits; double rescale_interval_s=0; bool requantise=false; };
class MultiFileFilterbank : public Filterbank {
 public:
  MultiFileFilterbank(const std::vector<std::string>& paths, const MultiFileOptions&, std::size_t start_sample, std::size_t nsamples);
  std::size_t load_gulp(std::size_t start, std::size_t n) override;  // output samples; sets data/nbits
  SigprocHeader get_header() const;              // joined + downsampled; rawdatafile = first ordered path
  const std::vector<std::string>& ordered_paths() const;
  InputFormat input_format() const; double chan_dm() const; unsigned out_nbits() const;
  double get_segment_pepoch_accel_search() override;   // same formulas as SigprocFilterbank, joined tstart/tsamp
  double get_segment_pepoch_template_bank() override;
};
```

- Paths are:
  - **integer** (all SIGPROC ≤16-bit and not `requantise`): `downsamp==1` reads raw bytes; otherwise sums whole
    numbers into `out_nbits`;
  - **float** (otherwise): `read_float`, sum, then `ChannelRescaler::quantise` with `stats_nsamps =
    llround(10/tsamp_out)` and `interval = llround(rescale_interval_s/tsamp_out)`.

- [ ] **Step 1: Failing tests:**
  - For 1/2/8-bit: `load_gulp` over `{p3,p1,p2}` (shuffled) equals `whole.fil`'s bytes through `SigprocFilterbank`,
    reading in gulps of 7 samples that cross file boundaries. `ordered_paths()=={p1,p2,p3}`.
  - `split_gap` throws containing `is not contiguous` and `samples (use --cont`; with `cont=true` it loads p1+p3 end to
    end.
  - `split_layout` throws containing `nchans` even with `cont=true`.
  - The same file twice → throws `is not contiguous`. A `.fil` and a `.sf` together → `all inputs must be the same
    format`.
  - `downsamp=4` on 8-bit: `out_nbits()==16`, and the values equal the 4-sample sums; total = floor(N/4).
    `downsamp=4` on 2-bit: `out_nbits()==8`.
  - `pf_split` joined equals `ChannelRescaler` applied to the concatenated expected floats. `get_header().fch1 >
    0 > get_header().foff`, and `tsamp == TBIN·downsamp`.
  - `split_f32` goes through the float path, and `out_nbits()==8`.
  - Review-focus 4: fake source counts summing above `INT_MAX` → throws containing `--downsamp`. Use a test-only
    `InputSource` stub.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS, and `test_sigproc_source` still passes.
- [ ] **Step 5:** Commit: `MultiFileFilterbank: join, contiguity, downsampling, integer and float paths`.

### Task 6: Wire into `main()` and the XML

**Files:**
- Modify: `src/pipeline_multi.cu`, only `main()`'s input set-up (about lines 636–668) and the writer calls (about lines
  866–883).
- Modify: `include/utils/output_stats.hpp`:
  - `add_header(const SigprocHeader&)` overload, with `add_header(std::string)` now calling it (same output);
  - `add_segment_parameters(Filterbank&, …)` and `add_candidates(…, Filterbank&)`: parameter type only;
  - `add_input_parameters(const MultiFileFilterbank&, const CmdLineOptions&)` fills
    `std::vector<XML::Element> extra_search_params`, which `add_search_parameters` appends last.
- Test: `tests/test_output_stats.cpp`, plus the GPU jobs in Step 6.

**Interfaces:**
- Consumes: Tasks 1 and 5.
- Selection rule in `main()`:

```cpp
bool stock = args.infilenames.size()==1 && sniff_format(args.infilenames[0])==InputFormat::Sigproc
             && args.downsamp==1 && !args.requantise && stock_nbits_ok(args.infilenames[0]); // nbits != 32
std::unique_ptr<Filterbank> filobj = stock ? std::make_unique<SigprocFilterbank>(...) : std::make_unique<MultiFileFilterbank>(...);
```

  `main` then uses `*filobj` where it used `filobj`.
- For PSRFITS with `!args.cdm_given`: `args.cdm = mf.chan_dm()`, and print `cdm set from CHAN_DM = X`.
- With `-k`, print the Review-focus 1 line.

- [ ] **Step 1: Failing test** (`test_output_stats.cpp`):
  - `add_header(SigprocHeader h)` produces the same XML string as `add_header(file)` for `sig_8bit.fil`;
  - after `add_input_parameters` on a `pf_split` `MultiFileFilterbank`, `search_parameters` ends with `input_format`,
    `input_files` (2 children), `downsamp`, `cont`, `scales`, `offsets`, `weights`, `rescale_interval`;
  - with the stock reader no such element appears.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Build peasoup in the dev image (CPU job, with OK). Expected: `peasoup_dev -h` lists the new options;
  `peasoup_dev -i x.fil -scloffs` exits with TCLAP's unknown-argument error.
- [ ] **Step 6: GPU identity jobs** (P100, with OK). Same masked input, one job each:
  - `peasoup_stock` vs `peasoup_dev` on a 1-bit PMPS beam, a 2-bit LowLat beam, and 4-/8-bit files made with
    `digifil -b 4|8` from a PTUSE subset;
  - expected: `cmp` of the candidate files is identical, and the XML differs only in timing/misc info.
  - Review-focus 5: the same run with `--downsamp 2 --nsamples 1000000` shows `nsamples 1000000` in the XML segment
    parameters.
- [ ] **Step 7:** Commit: `main: choose reader, CHAN_DM default for --cdm, header/XML from reader`.

### Task 7: Real-data validation, push, cross-review

**Files:**
- Create: `jobs/validate_psrfits_input.sbatch` and `tests/split_sigproc.py` (the splitter/reference downsampler, for
  `fable_peasoup` too)
- Create: `docs/superpowers/specs/2026-12-10-psrfits-input-validation.md` (results)

- [ ] **Step 1:** Split and join a real 2-bit LowLat beam and a 1-bit PMPS beam into 3 parts. `-i p1 p2 p3` gives
  byte-identical candidates to the whole file; a missing middle gives the error; `--cont` runs.
- [ ] **Step 2:** PTUSE, NGC 1851, 3–5 min subsets for each era (2026-11-21 UHF AABBCRCI, 2021-01-15 INTEN, 2021-11-07
  1024 ch):
  - `peasoup -i *.sf --downsamp 4` against peasoup on `digifil -scloffs -b 8 -t 4` output of the same files;
  - NGC 1851A detected in both, with S/N within 10%;
  - `cdm` recorded as CHAN_DM.
- [ ] **Step 3:** The killfile check from spec test 6. The 32-bit check: `digifil -scloffs -b -32 -I 0` output →
  detection matches the 8-bit run.
- [ ] **Step 4:** Write the results doc. Push `feat/psrfits-input` to GitHub (it is a feature branch). Message
  `fable_peasoup` the branch head, the test commands and `tests/split_sigproc.py` usage for its LowLat and M70 runs.
- [ ] **Step 5:** Review `feat/coherent-search` when it is pushed: read its diff against its plan, build it on NT, and
  run the identity test.

### Task 8: Rescale-mode comparison (decides the `--rescale_interval` default)

**Files:**
- Create: `jobs/rescale_mode_compare.sbatch`; results go in the validation doc.

- [ ] **Step 1:** Make a 16-bit SIGPROC file from a 3–5 min PTUSE subset: `digifil -scloffs -b 16 -I 0 -s <factor>`.
  Choose the factor so the 99.9th percentile is about 30000.
- [ ] **Step 2:** Inject a grid with inception task A: periods 2 ms–2 s, DMs 20–200, S/N 8–30, about 40 pulsars. Read
  `INCEPTION_agent_guide.md` first, and check one injection's recovered S/N first.
- [ ] **Step 3:** Search with `--requantise --rescale_interval 0` and with `--rescale_interval 10`. Compare:
  - the recovered fraction;
  - median S/N and sigma ratio per injection;
  - candidate counts;
  - spectral power at 0.1·k Hz.
- [ ] **Step 4:** Report to the user with a recommendation. The user sets the default; commit the default change if
  any.
