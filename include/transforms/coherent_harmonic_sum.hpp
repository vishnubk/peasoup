#pragma once
// Coherent harmonic sum: a C++/CUDA port of the fully coherent harmonic-summing search of
// CoherentSearch.jl (Ransom 2026, arXiv:2610.11749).  For every trial fundamental on a grid
// of 1/(2*nharms) Fourier bins, the complex amplitudes of harmonics 1..nharms are
// Fourier-interpolated (Eqn. 30 of Ransom, Eikenberry & Middleditch 2002, 16 bins), every
// k-th of them is inverse-transformed to a 2*floor(nharms/k)-bin pulse profile for each rung
// k of a decimation ladder, and the profile is scored by a boxcar matched filter whose noise
// normalisation is computed exactly for a band-limited profile.
//
// The search runs on the complex spectrum peasoup forms for every DM / acceleration /
// Keplerian trial.  It is independent of the incoherent harmonic sum and of the coherent
// re-scorer (CoherentRescorer), neither of which it touches.

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include "cufft.h"

// Trials per chunk when device memory allows.  The environment variable
// PEASOUP_COHSUM_BLOCKSIZE overrides it, for tests and benchmarks; results do not depend on it.
#define COHSUM_DEFAULT_BLOCKSIZE 262144L
// Most detections kept from one spectrum (about 48 MiB of host memory).  A clean spectrum
// at the default threshold gives a few thousand; more than this means RFI or a threshold far
// below the noise, and only the strongest are kept.
#define COHSUM_DEFAULT_MAX_RAW_HITS (1L << 20)

// Settings of one coherent harmonic sum.  The searched band is [min_freq, max_freq]; the
// highest trial fundamental is derived, so the deepest-decimated rung ends at max_freq.
struct CoherentSumConfig {
  int nharms = 60;          // harmonics in the base fold (<= COHSUM_MAX_HARMS)
  int maxdecim = 6;         // deepest decimation rung requested
  double min_freq = 0.1;    // Hz
  double max_freq = 1100.0; // Hz; clipped to the Nyquist frequency
  float min_snr = 8.0f;     // threshold on the coherent statistic
  long blocksize = COHSUM_DEFAULT_BLOCKSIZE;  // trials per chunk, upper limit
  long max_raw_hits = COHSUM_DEFAULT_MAX_RAW_HITS;  // detections kept per spectrum, at most
  // Test hook: when > 0 the spectrum is multiplied by this instead of the measured
  // median-based scale.  Used for spectra that are already normalised (PRESTO .fft dumps).
  double fixed_scale = 0.0;
  bool keep_stats = false;  // keep every trial's statistic on the device (diagnostics)
};

// What the normalisation and the search found out about the last spectrum.
struct CoherentSumSpectrumStatus {
  bool searched = false;        // false: the spectrum could not be normalised and was skipped
  std::string skip_reason;      // why, when it was skipped
  double mean_power = 0;        // the estimate the spectrum was normalised by
  int nsamples = 0;             // bins in the normalisation sample
  int nempty = 0;               // of which empty (power far below the noise level): the excess
                                // over what noise puts below the cut, when there is one
  bool empty_excess = false;    // more low bins than noise produces: the estimate excludes them
  double tail_ratio = 0;        // the upper tail of the sample against what noise of the measured
                                // mean puts there (about 1 for a clean spectrum)
  bool not_noise_like = false;  // tail_ratio too large: the normalisation is not trustworthy
  bool truncated = false;       // more than max_raw_hits detections: only the strongest kept
  float truncation_snr = 0;     // weakest statistic kept when truncated
};

#define COHSUM_MAX_HARMS 64
#define COHSUM_MAX_RUNGS 64
#define COHSUM_MAX_WIDTHS 16
#define COHSUM_TAPS 16

// A trial/rung whose statistic exceeded the threshold.  t is the global trial index: the
// trial fundamental is t/q Fourier bins (q = 2*nharms) and rung k reports k*t/q bins.
struct CoherentSumHit {
  int64_t t;
  int k;          // decimation factor of the rung
  int nharm;      // harmonics folded on that rung, floor(nharms/k)
  int nbins;      // profile bins, 2*nharm
  int width;      // winning boxcar width (profile bins)
  float snr;      // coherent statistic
  double r;       // k*t/q, Fourier bins
  double freq;    // k*t/(q*T), Hz, double precision
};

// One rung of the decimation ladder and what the kernels need to score it.
struct CoherentSumRung {
  int k;
  int nharm;                  // H_k = floor(nharms/k)
  int nbins;                  // 2*H_k
  std::vector<int> widths;    // ladder-pruned boxcar bank
  // Scored global trials: [a0, a1] (fundamental from min_freq up) union [b0, b1]
  // (fundamental below min_freq, k times it in the band); empty intervals have a0 > a1.
  // Together they cover every trial whose report k*t/q lies in the band (see setup_band).
  int64_t a0, a1, b0, b1;
};

// What a run of the coherent harmonic sum reports in overview.xml.
struct CoherentSumRunInfo {
  double min_freq = 0, band_max = 0, fund_max = 0;   // Hz
  std::vector<int> decimations;
  long blocksize = 0;
  int64_t trials_per_spectrum = 0;
  size_t workspace_bytes = 0;
  long spectra_skipped = 0;          // could not be normalised (mostly empty, or not finite)
  long spectra_with_empty_bins = 0;  // normalised without their empty bins
  long spectra_truncated = 0;        // detections limited to the strongest max_raw_hits
  long spectra_not_noise_like = 0;   // searched, but the power distribution did not fit noise
  // The mean power each searched spectrum was normalised by, summarised as it is measured:
  // a run can search 1e8 spectra.
  long nspectra = 0;
  double mean_power_min = 0, mean_power_max = 0, mean_power_sum = 0;

  void add_mean_power(double p) {
    mean_power_min = nspectra ? std::min(mean_power_min, p) : p;
    mean_power_max = nspectra ? std::max(mean_power_max, p) : p;
    mean_power_sum += p;
    nspectra++;
  }
  // Add another worker's counts and summary.  The settings are the same for every worker.
  void merge(const CoherentSumRunInfo& o) {
    if (!o.decimations.empty()) {
      min_freq = o.min_freq; band_max = o.band_max; fund_max = o.fund_max;
      decimations = o.decimations; blocksize = o.blocksize;
      trials_per_spectrum = o.trials_per_spectrum; workspace_bytes = o.workspace_bytes;
    }
    spectra_skipped += o.spectra_skipped;
    spectra_with_empty_bins += o.spectra_with_empty_bins;
    spectra_truncated += o.spectra_truncated;
    spectra_not_noise_like += o.spectra_not_noise_like;
    if (o.nspectra) {
      mean_power_min = nspectra ? std::min(mean_power_min, o.mean_power_min) : o.mean_power_min;
      mean_power_max = nspectra ? std::max(mean_power_max, o.mean_power_max) : o.mean_power_max;
      mean_power_sum += o.mean_power_sum;
      nspectra += o.nspectra;
    }
  }
};

class CoherentHarmonicSum;

// Diagnostic hooks for the test program.  Device buffers are valid only inside the call.
class CoherentSumObserver {
public:
  virtual ~CoherentSumObserver() {}
  // After the harmonic stacks are written and before the profile transforms (which may
  // overwrite their input) run.
  virtual void on_stacks(const CoherentHarmonicSum&, int64_t t0, int n, uint64_t active) {}
  // After every rung's profiles and statistics for the chunk exist.
  virtual void on_stats(const CoherentHarmonicSum&, int64_t t0, int n, uint64_t active) {}
};

class CoherentHarmonicSum {
public:
  // fft_size is the real transform length N; the spectrum holds N/2+1 bins.  The workspace
  // is allocated here, once, and reused for every spectrum.  If free_bytes_budget > 0 the
  // chunk size is halved until the workspace fits inside it (with a margin); if it never
  // fits an exception is thrown.
  CoherentHarmonicSum(const CoherentSumConfig& cfg, size_t fft_size, double tsamp,
                      size_t free_bytes_budget = 0);
  ~CoherentHarmonicSum();
  CoherentHarmonicSum(const CoherentHarmonicSum&) = delete;
  CoherentHarmonicSum& operator=(const CoherentHarmonicSum&) = delete;

  // Search one spectrum (device pointer to N/2+1 complex bins, as cuFFT R2C writes it).
  // Every trial/rung above the threshold is appended to raw, sorted by (t, k); if there are
  // more than max_raw_hits, only the strongest are.  A spectrum that cannot be normalised is
  // not searched.  last_status() says which of these happened.
  void search_raw(const cufftComplex* d_spectrum, std::vector<CoherentSumHit>& raw,
                  CoherentSumObserver* obs = nullptr);
  // Collapse runs of adjacent hits, then harmonically related hits (remove_duplicates with a
  // 1-bin tolerance and remove_harmonics with numharm 16 and a 0.25-bin tolerance, as in
  // CoherentSearch.jl).  The result is sorted by frequency.
  std::vector<CoherentSumHit> sift(const std::vector<CoherentSumHit>& raw) const;
  // remove_periodic of CoherentSearch.jl: drop detections whose refolded profile is a comb of
  // identical peaks.  Reads, from the spectrum last searched, the 64 bins around each
  // harmonic of the detections it has to inspect.  Keeps the input order.
  std::vector<CoherentSumHit> remove_periodic(const cufftComplex* d_spectrum,
                                              const std::vector<CoherentSumHit>& cands);

  // Median-based normalisation of a spectrum: returns the mean power implied by the median
  // power of a fixed stride sample of bins above 1 Hz (median / ln 2).  Empty bins (zapped or
  // zero-filled, power below a tenth of the noise level), when there are more of them than
  // noise produces, are left out and the mean taken from the bins above the cut.  Returns 0
  // when the sample is not finite or too few of its bins carry power; the status says why,
  // and also flags a sample whose upper tail does not fit noise of the returned mean.
  double measure_mean_power(const cufftComplex* d_spectrum);
  // Write the normalised spectrum as a PRESTO .fft/.inf pair (stem.fft, stem.inf).
  void dump_presto(const cufftComplex* d_spectrum, double scale, const std::string& stem,
                   double dm, const std::string& note) const;

  // Read-only view for logging, the XML and the tests.
  int q() const { return q_; }
  int nharms() const { return cfg_.nharms; }
  double tobs() const { return T_; }
  size_t fft_size() const { return N_; }
  long blocksize() const { return nprof_; }
  double fund_max() const { return fund_max_; }
  double band_max() const { return band_max_; }
  int64_t first_trial() const { return t_first_; }
  int64_t last_trial() const { return t_last_; }
  int64_t trials_per_spectrum() const { return t_last_ - t_first_ + 1; }
  const std::vector<CoherentSumRung>& rungs() const { return rungs_; }
  size_t workspace_bytes() const { return ws_bytes_; }
  double last_mean_power() const { return last_mean_power_; }
  float last_scale() const { return last_scale_; }
  const CoherentSumSpectrumStatus& last_status() const { return status_; }
  const CoherentSumConfig& config() const { return cfg_; }
  // The normalisation sample: bins sample_lo() + j * sample_stride(), j < sample_size().
  int64_t sample_lo() const { return samp_lo_; }
  int64_t sample_stride() const { return samp_stride_; }
  int sample_size() const { return nsamp_; }
  // Whether harmonic h has its whole interpolation window inside the spectrum at trial t.
  bool harmonic_fits(int h, int64_t t) const;
  // Per-width 1/sd(S_w) of rung i for a set of available base harmonics (bit h-1 = h).
  std::vector<double> boxcar_norm(int i, uint64_t active) const;
  // Device buffers of the current chunk (for observers).
  const float2* d_stack(int i) const { return d_stack_[i]; }
  const float* d_profiles(int i) const { return d_prof_[i]; }
  const float* d_stats(int i) const { return d_stat_[i]; }
  const int* d_best_width(int i) const { return d_bestw_[i]; }

  // COHSUM_DEFAULT_BLOCKSIZE, or PEASOUP_COHSUM_BLOCKSIZE if set.  The environment is read
  // once per process.
  static long blocksize_from_environment();
  // Write hits as text, one per line, with every field at full precision.
  static void write_hits(const std::string& path, const std::vector<CoherentSumHit>& hits);

  // Host helpers shared with the tests, ports of CoherentSearch.jl src/search.jl.
  static std::vector<int> decimation_set(int nharms, int maxdecim);
  static std::vector<int> boxcar_widths(int nbins, double fsp = 1.5, double maxfrac = 0.3);
  static std::vector<int> ladder_boxcar_widths(int nbins, int k, const std::vector<int>& ks);
  // var(S_w) of a boxcar sum over a band-limited profile; filled[j-1] says whether profile
  // harmonic j (1..H) carries unit-power noise.  Mirrors _boxcar_shape!.
  static double boxcar_variance(int nbins, int w, const std::vector<bool>& filled);
  // remove_harmonics of CoherentSearch.jl on hits already sorted by frequency: in decreasing
  // statistic, keep a hit unless it is harmonically related to one kept before it.  The kept
  // hits are indexed by frequency so that the cost grows as n log n rather than n^2.
  static std::vector<CoherentSumHit> remove_harmonics(const std::vector<CoherentSumHit>& sorted,
                                                      int numharm = 16, double tol = 0.25);
  // The same rule by direct comparison with every kept hit, for the tests.
  static std::vector<CoherentSumHit> remove_harmonics_direct(const std::vector<CoherentSumHit>& sorted,
                                                             int numharm = 16, double tol = 0.25);
  // Ports of candidate.jl: the 64-bin interpolated amplitude at Fourier frequency r from the
  // window of bins starting at floor(r + 1e-15) - 31, and comb_snr (best boxcar statistic of
  // the 2H-bin fold of amps with every multiple of d left out; d = 0 leaves none out).
  static void periodic_interp(double r, const float2* window, double* re, double* im);
  static double comb_snr(const std::vector<double>& re, const std::vector<double>& im, int d);

private:
  CoherentSumConfig cfg_;
  size_t N_;        // FFT length
  int64_t namps_;   // usable spectrum bins, N/2 (the Nyquist bin is excluded, as in a PRESTO .fft)
  double tsamp_;
  double T_;        // N * tsamp
  int q_;           // 2 * nharms: trial grid denominator
  int m2_;          // half the interpolation kernel length
  double fund_max_; // highest trial fundamental, Hz
  double band_max_; // max_freq clipped to Nyquist, Hz
  int64_t t_first_, t_last_;
  std::vector<CoherentSumRung> rungs_;
  std::vector<int64_t> boundaries_;   // forced chunk starts where harmonic availability changes
  long nprof_;
  size_t ws_bytes_;

  // per-rung device buffers and transform plans (one plan per batch size, largest first)
  std::vector<float2*> d_stack_;
  std::vector<float*> d_prof_;
  std::vector<float*> d_stat_;
  std::vector<int*> d_bestw_;
  std::vector<std::vector<cufftHandle>> plans_;
  std::vector<long> plan_batch_;
  void* d_fftwork_;
  // interpolation tables: q rows of COHSUM_TAPS+1 real weights, and q complex prefactors
  float* d_wtab_;
  float2* d_atab_;
  // hits
  void* d_hits_;
  unsigned int* d_nhits_;
  size_t hit_capacity_;
  std::vector<unsigned char> h_hits_;
  // normalisation sample
  int64_t samp_lo_, samp_stride_;
  int nsamp_;
  float* d_samp_;
  float* d_samp_sorted_;
  void* d_sort_tmp_;
  size_t sort_tmp_bytes_;
  std::vector<float> h_samp_;
  double last_mean_power_;
  float last_scale_;
  CoherentSumSpectrumStatus status_;
  // periodic-comb filter: spectrum windows gathered for the detections it inspects
  int* d_win_start_;
  float2* d_win_;
  std::vector<int> h_win_start_;
  std::vector<float2> h_win_;
  // cache of each rung's normaliser, keyed on the available-harmonic mask
  std::vector<uint64_t> norm_key_;
  std::vector<std::vector<float>> norm_val_;

  void setup_band();
  void setup_tables();
  size_t allocate(long nprof, bool dry_run, size_t* fft_work_bytes);
  void release();
  void search_chunk(const cufftComplex* d_spectrum, float scale, int64_t t0, int n, float thresh,
                    std::vector<CoherentSumHit>& raw, CoherentSumObserver* obs);
};
