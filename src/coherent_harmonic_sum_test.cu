// Validation program for the coherent harmonic sum (src/coherent_harmonic_sum.cu).  It is not
// part of the pipeline build; `make coherent_harmonic_sum_test` builds it.
//
//   interp  Interpolated harmonic amplitudes, read from the device stacks, against a direct
//           double-precision evaluation of Eqn. 30 of Ransom, Eikenberry & Middleditch (2002)
//           on the same spectrum, for random trials and for the trials where each harmonic's
//           window enters and leaves the spectrum.
//   noise   On a white complex Gaussian spectrum of unit mean power: mean and sd of the
//           per-(phase, width) statistic for every rung, width and set of available harmonics,
//           and quantiles of the per-trial statistic (including the 1e-5 false-alarm level).
//   chunk   The same spectrum searched with two chunk sizes: every trial's statistic, winning
//           width and the hit list must agree bit for bit.
//   fft     Search a PRESTO .fft/.inf pair (as --coherent_sum_dump_fft writes them), write the
//           raw and sifted hits, and report statistic quantiles in frequency bands.
//   flood   A threshold far below the noise, so that every trial on every rung is a hit: the
//           detection list must stop at max_raw_hits, hold the strongest statistics, and
//           sift and filter in bounded time.
//   empty   Normalisation of a noise spectrum with a growing fraction of empty bins (top of
//           the band, or scattered blocks; exactly zero or near zero): the estimate, the
//           detections it gives, and where the spectrum is declared unusable.
//   harm    remove_harmonics, frequency-indexed, against the direct comparison with every
//           kept hit, on random detection lists that contain harmonic families.
//   band    For a grid of bands and decimation ladders: every reported frequency in the band is
//           scored, by the deepest-folded rung that reaches it, and every trial the reference
//           scores is scored; then a search at a threshold below the noise must detect exactly
//           the scored trials.
//   accplan Acceleration trials per DM, from the pipeline's AccelerationPlan.
//
// Arguments are key=value pairs; see usage().

#include "transforms/coherent_harmonic_sum.hpp"
#include "utils/utils.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <algorithm>
#include <climits>
#include <cmath>
#include <complex>
#include <functional>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

typedef std::map<std::string, std::string> Args;

void usage()
{
  std::fprintf(stderr,
    "usage: coherent_harmonic_sum_test MODE key=value ...\n"
    "  common: nfft=N tsamp=s min_freq=Hz max_freq=Hz nharms=60 maxdecim=6 min_snr=8 seed=1\n"
    "          blocksize=262144\n"
    "  interp: samples=64 (random trials per chunk)\n"
    "  noise:  stride=128 (profile sampling) write_fft=STEM (also write the spectrum as .fft/.inf)\n"
    "  chunk:  block_a=262144 block_b=4096 min_snr=5\n"
    "  fft:    fft=PATH.fft out=STEM fixed_scale=1 bands=0.1,1,10,100,1000 stats=1\n"
    "  flood:  min_snr=-1e30 max_raw_hits=N\n"
    "  empty:  fractions=0,0.01,... pattern=top|blocks fill=0 (power of an empty bin) phase=random|zero\n"
    "          search=1\n"
    "  harm:   n=10000 families=200 seed=1\n"
    "  band:   nfft=4194304 tsamp=6.4e-5 search_nfft=65536 search_min_freq=150 search_max_freq=1100\n"
    "  accplan: nsamps=N tsamp=s cfreq=MHz foff=MHz acc_start acc_end acc_tol=1.1\n"
    "           acc_pulse_width=64 (us) cdm dm_start dm_end dm_step\n");
}

std::string get(const Args& a, const std::string& k, const std::string& def)
{
  Args::const_iterator it = a.find(k);
  return it == a.end() ? def : it->second;
}
double getd(const Args& a, const std::string& k, double def)
{
  Args::const_iterator it = a.find(k);
  return it == a.end() ? def : std::atof(it->second.c_str());
}
long getl(const Args& a, const std::string& k, long def)
{
  Args::const_iterator it = a.find(k);
  return it == a.end() ? def : std::atol(it->second.c_str());
}

void cuda_ok(cudaError_t e, const char* what)
{
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

CoherentSumConfig config_from(const Args& a)
{
  CoherentSumConfig c;
  c.nharms = (int) getl(a, "nharms", 60);
  c.maxdecim = (int) getl(a, "maxdecim", 6);
  c.min_freq = getd(a, "min_freq", 0.1);
  c.max_freq = getd(a, "max_freq", 1100.0);
  c.min_snr = (float) getd(a, "min_snr", 8.0);
  c.blocksize = getl(a, "blocksize", COHSUM_DEFAULT_BLOCKSIZE);
  c.max_raw_hits = getl(a, "max_raw_hits", COHSUM_DEFAULT_MAX_RAW_HITS);
  c.fixed_scale = getd(a, "fixed_scale", 0.0);
  return c;
}

double seconds_since(const std::chrono::steady_clock::time_point& t0)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// N/2 + 1 bins of white complex Gaussian noise, E|F|^2 = 1.  As in a PRESTO .fft, bin 0 carries
// the (real) Nyquist term in its imaginary part, so the device and a .fft written from this
// array hold identical values in every bin a search can touch.
std::vector<float2> white_spectrum(size_t nfft, unsigned long long seed)
{
  std::vector<float2> s(nfft / 2 + 1);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> g(0.0, std::sqrt(0.5));
  for (auto& v : s) { v.x = (float) g(rng); v.y = (float) g(rng); }
  s[nfft / 2].y = 0.0f;
  s[0].y = s[nfft / 2].x;
  return s;
}

void write_presto(const std::string& stem, const std::vector<float2>& s, size_t nfft, double tsamp)
{
  std::ofstream f((stem + ".fft").c_str(), std::ios::binary);
  f.write(reinterpret_cast<const char*>(s.data()), sizeof(float2) * (nfft / 2));
  if (!f) throw std::runtime_error("cannot write " + stem + ".fft");
  std::ofstream inf((stem + ".inf").c_str());
  char buf[64];
  inf << " Data file name without suffix          =  " << stem.substr(stem.find_last_of('/') + 1) << "\n";
  inf << " Telescope used                         =  Unknown\n";
  inf << " Object being observed                  =  Synthetic\n";
  inf << " Epoch of observation (MJD)             =  0.0\n";
  std::snprintf(buf, sizeof(buf), "%zu", nfft);
  inf << " Number of bins in the time series      =  " << buf << "\n";
  std::snprintf(buf, sizeof(buf), "%.17g", tsamp);
  inf << " Width of each time series bin (sec)    =  " << buf << "\n";
  inf << " Dispersion measure (cm-3 pc)           =  0.0\n";
  if (!inf) throw std::runtime_error("cannot write " + stem + ".inf");
}

// Reads N and dt from a PRESTO .inf and the amplitudes from the .fft; returns N/2 + 1 bins
// (the last, never searched, set to zero).
std::vector<float2> read_presto(const std::string& fftpath, size_t& nfft, double& tsamp)
{
  const std::string stem = fftpath.substr(0, fftpath.size() - 4);
  std::ifstream inf((stem + ".inf").c_str());
  if (!inf) throw std::runtime_error("cannot read " + stem + ".inf");
  std::string line;
  nfft = 0; tsamp = 0;
  while (std::getline(inf, line)) {
    const size_t eq = line.find_last_of('=');
    if (eq == std::string::npos) continue;
    const std::string v = line.substr(eq + 1);
    if (line.find(" Number of bins") == 0) nfft = std::strtoull(v.c_str(), 0, 10);
    if (line.find(" Width of each time series bin") == 0) tsamp = std::strtod(v.c_str(), 0);
  }
  if (nfft == 0 || tsamp == 0) throw std::runtime_error("incomplete " + stem + ".inf");
  std::vector<float2> s(nfft / 2 + 1);
  std::ifstream f(fftpath.c_str(), std::ios::binary);
  f.read(reinterpret_cast<char*>(s.data()), sizeof(float2) * (nfft / 2));
  if (!f) throw std::runtime_error("cannot read " + fftpath);
  s[nfft / 2] = make_float2(0.0f, 0.0f);
  return s;
}

cufftComplex* upload(const std::vector<float2>& s)
{
  cufftComplex* d = 0;
  cuda_ok(cudaMalloc((void**) &d, sizeof(float2) * s.size()), "spectrum alloc");
  cuda_ok(cudaMemcpy(d, s.data(), sizeof(float2) * s.size(), cudaMemcpyHostToDevice), "spectrum upload");
  return d;
}

bool scored(const CoherentSumRung& r, int64_t t)
{
  return (t >= r.a0 && t <= r.a1) || (t >= r.b0 && t <= r.b1);
}

int popcount64(uint64_t v) { int c = 0; while (v) { v &= v - 1; c++; } return c; }

// Rung i's harmonic mask (bit j-1 set when profile harmonic j is available).
uint64_t rung_key(const CoherentSumRung& r, uint64_t active)
{
  uint64_t key = 0;
  for (int j = 1; j <= r.nharm; j++)
    if ((active >> (j * r.k - 1)) & 1ULL) key |= 1ULL << (j - 1);
  return key;
}

// Histogram of a statistic on a fixed grid, for exact-enough quantiles of hundreds of
// millions of values.
struct Hist {
  static constexpr double lo = -10.0, hi = 60.0, step = 1e-3;
  std::vector<uint64_t> c;
  uint64_t n = 0, under = 0, over = 0;
  double vmax = -1e300;
  Hist() : c((size_t) ((hi - lo) / step) + 1, 0) {}
  void add(double v) {
    n++;
    vmax = std::max(vmax, v);
    if (v < lo) { under++; return; }
    if (v >= hi) { over++; return; }
    c[(size_t) ((v - lo) / step)]++;
  }
  // Smallest x with P(V > x) <= p, to the bin width.
  double upper_quantile(double p) const {
    const double target = p * (double) n;
    double above = (double) over;
    if (above > target) return hi;
    for (size_t i = c.size(); i-- > 0;) {
      if (above + (double) c[i] > target) return lo + (i + 1) * step;
      above += (double) c[i];
    }
    return lo;
  }
};

// Eqn. 30 evaluated directly: A(r) = sum over the 16 bins k nearest r of
// F_k exp(-i pi (r - k)) sinc(pi (r - k)), with r = h t / q handled in integers.
std::complex<double> eqn30(const std::vector<float2>& s, int h, int64_t t, int q)
{
  const int64_t x = (int64_t) h * t;
  const int64_t ri = x / q;
  std::complex<double> acc(0.0, 0.0);
  for (int64_t k = ri - 7; k <= ri + 8; k++) {
    const std::complex<double> F(s[k].x, s[k].y);
    const int64_t num = x - (int64_t) q * k;
    if (num == 0) { acc += F; continue; }
    const double d = (double) num / q;
    acc += F * std::polar(std::sin(M_PI * d) / (M_PI * d), -M_PI * d);
  }
  return acc;
}

// ---------------------------------------------------------------------------------------
// interp
// ---------------------------------------------------------------------------------------

struct InterpCheck : public CoherentSumObserver {
  const std::vector<float2>& spec;
  std::vector<int64_t> edges;
  std::mt19937_64 rng;
  int samples;
  double scale = 1.0;
  uint64_t ncmp = 0, nzero_ok = 0, nzero_bad = 0, nres0 = 0, nreshalf = 0, nedge = 0;
  uint64_t ntrials = 0, nnyq_imag_bad = 0, ndc_bad = 0;
  double max_abs = 0, sum_sq = 0, max_rel = 0;
  double worst_t = 0; int worst_h = 0;
  InterpCheck(const std::vector<float2>& s, int samples, unsigned long long seed)
    : spec(s), rng(seed), samples(samples) {}

  void check_trial(const CoherentHarmonicSum& cs, int64_t t0, int j, uint64_t active, bool is_edge) {
    const int64_t t = t0 + j;
    ntrials++;
    if (is_edge) nedge++;
    const int q = cs.q();
    for (size_t r = 0; r < cs.rungs().size(); r++) {
      const CoherentSumRung& rg = cs.rungs()[r];
      std::vector<float2> st(rg.nharm + 1);
      cuda_ok(cudaMemcpy(st.data(), cs.d_stack((int) r) + (size_t) j * (rg.nharm + 1),
                         sizeof(float2) * st.size(), cudaMemcpyDeviceToHost), "stack row");
      if (st[0].x != 0.0f || st[0].y != 0.0f) ndc_bad++;
      for (int row = 1; row <= rg.nharm; row++) {
        const int h = row * rg.k;
        const bool on = (active >> (h - 1)) & 1ULL;
        if (on != cs.harmonic_fits(h, t)) throw std::logic_error("active mask disagrees with harmonic_fits");
        if (!on) {
          if (st[row].x == 0.0f && st[row].y == 0.0f) nzero_ok++; else nzero_bad++;
          continue;
        }
        const std::complex<double> ref = eqn30(spec, h, t, q) * scale;
        double err;
        if (row == rg.nharm) {
          // the profile's own Nyquist harmonic: only the real part is kept
          if (st[row].y != 0.0f) nnyq_imag_bad++;
          err = std::fabs((double) st[row].x - ref.real());
        } else {
          err = std::abs(std::complex<double>(st[row].x, st[row].y) - ref);
        }
        ncmp++;
        sum_sq += err * err;
        if (err > max_abs) { max_abs = err; worst_t = (double) t; worst_h = h; }
        if (std::abs(ref) > 0.1) max_rel = std::max(max_rel, err / std::abs(ref));
        const int64_t res = ((int64_t) h * t) % q;
        if (res == 0) nres0++;
        if (2 * res == q) nreshalf++;
      }
    }
  }

  void on_stacks(const CoherentHarmonicSum& cs, int64_t t0, int n, uint64_t active) override {
    std::uniform_int_distribution<int> u(0, n - 1);
    for (int i = 0; i < samples; i++) check_trial(cs, t0, u(rng), active, false);
    for (int64_t e : edges)
      if (e >= t0 && e < t0 + n) check_trial(cs, t0, (int) (e - t0), active, true);
  }
};

int run_interp(const Args& a)
{
  const size_t nfft = (size_t) getl(a, "nfft", 1L << 20);
  const double tsamp = getd(a, "tsamp", 64e-6);
  CoherentSumConfig cfg = config_from(a);
  cfg.fixed_scale = 0.0;   // the production normaliser; the check applies the same scale
  const std::vector<float2> spec = white_spectrum(nfft, (unsigned long long) getl(a, "seed", 1));
  cufftComplex* d = upload(spec);
  CoherentHarmonicSum cs(cfg, nfft, tsamp);
  InterpCheck chk(spec, (int) getl(a, "samples", 64), (unsigned long long) getl(a, "seed", 1) + 7);
  // the trials at which each harmonic's window enters and leaves the spectrum, and neighbours
  const int64_t q = cs.q(), namps = (int64_t) (nfft / 2);
  for (int h = 1; h <= cfg.nharms; h++) {
    const int64_t lo = (7 * q + h - 1) / h, hi = ((namps - 8) * q - 1) / h;
    for (int64_t dlt = -2; dlt <= 2; dlt++) {
      chk.edges.push_back(lo + dlt);
      chk.edges.push_back(hi + dlt);
    }
  }
  // The scale the search applies is measured inside search_raw; measure it here the same way.
  chk.scale = (double) (float) (1.0 / std::sqrt(cs.measure_mean_power(d)));
  std::vector<CoherentSumHit> raw;
  cs.search_raw(d, raw, &chk);
  if ((double) cs.last_scale() != chk.scale) throw std::logic_error("scale mismatch between check and search");
  const double rms = chk.ncmp ? std::sqrt(chk.sum_sq / chk.ncmp) : 0.0;
  std::printf("interp: nfft %zu tsamp %.9g band %.9g..%.9g Hz nharms %d maxdecim %d scale %.9g\n",
              nfft, tsamp, cfg.min_freq, cs.band_max(), cfg.nharms, cfg.maxdecim, chk.scale);
  std::printf("interp: trials grid %lld..%lld (%lld), trials checked %llu (edge %llu)\n",
              (long long) cs.first_trial(), (long long) cs.last_trial(), (long long) cs.trials_per_spectrum(),
              (unsigned long long) chk.ntrials, (unsigned long long) chk.nedge);
  std::printf("interp: amplitudes compared %llu (residue 0: %llu, residue q/2: %llu)\n",
              (unsigned long long) chk.ncmp, (unsigned long long) chk.nres0, (unsigned long long) chk.nreshalf);
  std::printf("interp: max |gpu - eqn30| %.3e (t %.0f h %d), rms %.3e, max relative (|ref|>0.1) %.3e\n",
              chk.max_abs, chk.worst_t, chk.worst_h, rms, chk.max_rel);
  std::printf("interp: unavailable harmonics zero %llu, nonzero %llu; Nyquist-row imag nonzero %llu; DC row nonzero %llu\n",
              (unsigned long long) chk.nzero_ok, (unsigned long long) chk.nzero_bad,
              (unsigned long long) chk.nnyq_imag_bad, (unsigned long long) chk.ndc_bad);
  const double tol = getd(a, "tol", 1e-5);
  const bool pass = chk.ncmp > 0 && chk.max_abs < tol && chk.nzero_bad == 0 && chk.nnyq_imag_bad == 0 &&
                    chk.ndc_bad == 0 && chk.nres0 > 0 && chk.nreshalf > 0;
  std::printf("interp: %s (tolerance %.1e on the absolute error, unit-rms amplitudes)\n", pass ? "PASS" : "FAIL", tol);
  cudaFree(d);
  return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------
// noise
// ---------------------------------------------------------------------------------------

struct Moments { double n = 0, s = 0, ss = 0; };

struct NoiseStats : public CoherentSumObserver {
  int stride;
  // [rung][nfilled][width index]
  std::vector<std::vector<std::vector<Moments>>> mom;
  // per-trial statistic: [rung][0 = every harmonic available, 1 = some missing]
  std::vector<Hist> full, trunc;
  std::vector<std::map<int, Hist>> by_fill;
  NoiseStats(const CoherentHarmonicSum& cs, int stride) : stride(stride) {
    for (const auto& r : cs.rungs())
      mom.push_back(std::vector<std::vector<Moments>>(r.nharm + 1, std::vector<Moments>(r.widths.size())));
    full.resize(cs.rungs().size());
    trunc.resize(cs.rungs().size());
    by_fill.resize(cs.rungs().size());
  }
  void on_stats(const CoherentHarmonicSum& cs, int64_t t0, int n, uint64_t active) override {
    for (size_t r = 0; r < cs.rungs().size(); r++) {
      const CoherentSumRung& rg = cs.rungs()[r];
      const uint64_t key = rung_key(rg, active);
      const int nfill = popcount64(key);
      const bool is_full = nfill == rg.nharm;
      std::vector<float> st(n);
      cuda_ok(cudaMemcpy(st.data(), cs.d_stats((int) r), sizeof(float) * n, cudaMemcpyDeviceToHost), "stats");
      Hist& hf = is_full ? full[r] : trunc[r];
      Hist& hb = by_fill[r][nfill];
      for (int j = 0; j < n; j++)
        if (scored(rg, t0 + j)) { hf.add(st[j]); hb.add(st[j]); }
      // per-(phase, width) statistic on every stride-th trial's profile
      const int nb = rg.nbins;
      const int rows = (n + stride - 1) / stride;
      std::vector<float> prof((size_t) rows * nb);
      cuda_ok(cudaMemcpy2D(prof.data(), sizeof(float) * nb, cs.d_profiles((int) r), sizeof(float) * nb * stride,
                           sizeof(float) * nb, rows, cudaMemcpyDeviceToHost), "profiles");
      const std::vector<double> inv = cs.boxcar_norm((int) r, active);
      for (int i = 0; i < rows; i++) {
        if (!scored(rg, t0 + (int64_t) i * stride)) continue;
        const float* p = &prof[(size_t) i * nb];
        double tot = 0;
        for (int b = 0; b < nb; b++) tot += p[b];
        for (size_t wi = 0; wi < rg.widths.size(); wi++) {
          const int w = rg.widths[wi];
          const double duty = (double) w / nb;
          double sw = 0;
          for (int b = 0; b < w; b++) sw += p[b];
          Moments& m = mom[r][nfill][wi];
          for (int ph = 0; ph < nb; ph++) {
            const double v = (sw - duty * tot) * inv[wi];
            m.n += 1; m.s += v; m.ss += v * v;
            sw += p[(ph + w) % nb] - p[ph];
          }
        }
      }
    }
  }
};

int run_noise(const Args& a)
{
  const size_t nfft = (size_t) getl(a, "nfft", 1L << 24);
  const double tsamp = getd(a, "tsamp", 64e-6);
  CoherentSumConfig cfg = config_from(a);
  cfg.keep_stats = true;
  cfg.fixed_scale = 1.0;   // the spectrum has unit mean power by construction
  const std::vector<float2> spec = white_spectrum(nfft, (unsigned long long) getl(a, "seed", 1));
  const std::string wf = get(a, "write_fft", "");
  if (!wf.empty()) write_presto(wf, spec, nfft, tsamp);
  cufftComplex* d = upload(spec);
  CoherentHarmonicSum cs(cfg, nfft, tsamp);
  const double measured = cs.measure_mean_power(d);
  NoiseStats ns(cs, (int) getl(a, "stride", 128));
  std::vector<CoherentSumHit> raw;
  cs.search_raw(d, raw, &ns);
  std::printf("noise: nfft %zu tsamp %.9g band %.9g..%.9g Hz, fundamentals to %.9g Hz, %lld trials, blocksize %ld\n",
              nfft, tsamp, cfg.min_freq, cs.band_max(), cs.fund_max(), (long long) cs.trials_per_spectrum(), cs.blocksize());
  std::printf("noise: true mean power 1; median-based estimate %.6f (amplitude scale %.6f)\n",
              measured, 1.0 / std::sqrt(measured));
  std::printf("noise: hits above %.2f: %zu\n", cfg.min_snr, raw.size());
  bool pass = true;
  double worst_mean = 0, worst_sd = 0;
  const double min_count = getd(a, "min_count", 1e5);
  std::printf("\nper-(phase,width) statistic: k nfilled/H width count mean sd\n");
  for (size_t r = 0; r < cs.rungs().size(); r++) {
    const CoherentSumRung& rg = cs.rungs()[r];
    for (int nf = 0; nf <= rg.nharm; nf++)
      for (size_t wi = 0; wi < rg.widths.size(); wi++) {
        const Moments& m = ns.mom[r][nf][wi];
        if (m.n == 0) continue;
        const double mean = m.s / m.n, sd = std::sqrt(std::max(0.0, m.ss / m.n - mean * mean));
        const bool counted = m.n >= min_count;
        if (counted) {
          worst_mean = std::max(worst_mean, std::fabs(mean));
          worst_sd = std::max(worst_sd, std::fabs(sd - 1.0));
          if (std::fabs(mean) > 0.01 || std::fabs(sd - 1.0) > 0.01) pass = false;
        }
        std::printf("pw %d %d/%d %d %.0f %+.5f %.5f%s\n", rg.k, nf, rg.nharm, rg.widths[wi], m.n, mean, sd,
                    counted ? "" : " (few samples, not judged)");
      }
  }
  std::printf("\nper-trial statistic (max over phase and width), scored trials:\n");
  std::printf("k class count q0.5 q0.9 q0.99 q0.999 q1e-4 q1e-5 max\n");
  for (size_t r = 0; r < cs.rungs().size(); r++) {
    const Hist* hs[2] = { &ns.full[r], &ns.trunc[r] };
    const char* names[2] = { "full", "truncated" };
    for (int c = 0; c < 2; c++) {
      const Hist& h = *hs[c];
      if (h.n == 0) continue;
      std::printf("pt %d %s %llu %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n", cs.rungs()[r].k, names[c],
                  (unsigned long long) h.n, h.upper_quantile(0.5), h.upper_quantile(0.1), h.upper_quantile(0.01),
                  h.upper_quantile(1e-3), h.upper_quantile(1e-4), h.upper_quantile(1e-5), h.vmax);
    }
  }
  std::printf("\nper-trial statistic by number of available harmonics: k nfilled count q0.5 q0.99 q1e-4\n");
  for (size_t r = 0; r < cs.rungs().size(); r++)
    for (const auto& kv : ns.by_fill[r])
      std::printf("pf %d %d %llu %.3f %.3f %.3f\n", cs.rungs()[r].k, kv.first, (unsigned long long) kv.second.n,
                  kv.second.upper_quantile(0.5), kv.second.upper_quantile(0.01), kv.second.upper_quantile(1e-4));
  // The false-alarm levels are judged against CoherentSearch.jl run on the same spectrum
  // (write_fft), not here.
  for (size_t r = 0; r < cs.rungs().size(); r++)
    std::printf("fap1e-5 k=%d: %.3f over %llu full trials\n", cs.rungs()[r].k, ns.full[r].upper_quantile(1e-5),
                (unsigned long long) ns.full[r].n);
  std::printf("noise: per-(phase,width) worst |mean| %.4f, worst |sd - 1| %.4f: %s (1%% tolerance)\n",
              worst_mean, worst_sd, pass ? "PASS" : "FAIL");
  cudaFree(d);
  return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------
// chunk
// ---------------------------------------------------------------------------------------

struct StatStore : public CoherentSumObserver {
  bool compare;
  int64_t tbase;
  std::vector<std::vector<float>> stat;
  std::vector<std::vector<int>> bw;
  uint64_t ncmp = 0, ndiff = 0, nchunks = 0;
  float max_abs_diff = 0;
  StatStore(const CoherentHarmonicSum& cs) : compare(false), tbase(cs.first_trial()) {
    stat.assign(cs.rungs().size(), std::vector<float>(cs.trials_per_spectrum(), NAN));
    bw.assign(cs.rungs().size(), std::vector<int>(cs.trials_per_spectrum(), -1));
  }
  void on_stats(const CoherentHarmonicSum& cs, int64_t t0, int n, uint64_t) override {
    nchunks++;
    std::vector<float> s(n);
    std::vector<int> w(n);
    for (size_t r = 0; r < cs.rungs().size(); r++) {
      cuda_ok(cudaMemcpy(s.data(), cs.d_stats((int) r), sizeof(float) * n, cudaMemcpyDeviceToHost), "stats");
      cuda_ok(cudaMemcpy(w.data(), cs.d_best_width((int) r), sizeof(int) * n, cudaMemcpyDeviceToHost), "widths");
      for (int j = 0; j < n; j++) {
        const size_t ix = (size_t) (t0 + j - tbase);
        if (!compare) { stat[r][ix] = s[j]; bw[r][ix] = w[j]; continue; }
        ncmp++;
        if (std::memcmp(&stat[r][ix], &s[j], sizeof(float)) != 0 || bw[r][ix] != w[j]) {
          ndiff++;
          max_abs_diff = std::max(max_abs_diff, std::fabs(stat[r][ix] - s[j]));
        }
      }
    }
  }
};

int run_chunk(const Args& a)
{
  const size_t nfft = (size_t) getl(a, "nfft", 1L << 22);
  const double tsamp = getd(a, "tsamp", 64e-6);
  CoherentSumConfig cfg = config_from(a);
  cfg.keep_stats = true;
  cfg.fixed_scale = 0.0;
  const std::vector<float2> spec = white_spectrum(nfft, (unsigned long long) getl(a, "seed", 1));
  cufftComplex* d = upload(spec);
  CoherentSumConfig ca = cfg, cb = cfg;
  ca.blocksize = getl(a, "block_a", 262144);
  cb.blocksize = getl(a, "block_b", 4096);
  std::vector<CoherentSumHit> ra, rb;
  std::unique_ptr<StatStore> store;
  uint64_t chunks_a, chunks_b;
  {
    CoherentHarmonicSum A(ca, nfft, tsamp);
    store.reset(new StatStore(A));
    A.search_raw(d, ra, store.get());
    chunks_a = store->nchunks;
    std::printf("chunk: blocksize %ld: %llu chunks, %zu hits, scale %.9g\n", A.blocksize(),
                (unsigned long long) chunks_a, ra.size(), (double) A.last_scale());
  }
  CoherentHarmonicSum B(cb, nfft, tsamp);
  if (B.first_trial() != store->tbase) throw std::logic_error("grids differ");
  store->compare = true;
  store->nchunks = 0;
  B.search_raw(d, rb, store.get());
  chunks_b = store->nchunks;
  std::printf("chunk: blocksize %ld: %llu chunks, %zu hits, scale %.9g\n", B.blocksize(),
              (unsigned long long) chunks_b, rb.size(), (double) B.last_scale());
  // Nyquist crossings inside the band: harmonics whose window leaves the spectrum in the grid
  int ncross = 0;
  const int64_t namps = (int64_t) (nfft / 2);
  for (int h = 1; h <= cfg.nharms; h++) {
    const int64_t hi = ((namps - 8) * (int64_t) B.q() - 1) / h;
    if (hi >= B.first_trial() && hi < B.last_trial()) ncross++;
  }
  bool hits_same = ra.size() == rb.size();
  for (size_t i = 0; hits_same && i < ra.size(); i++)
    hits_same = ra[i].t == rb[i].t && ra[i].k == rb[i].k && ra[i].width == rb[i].width &&
                std::memcmp(&ra[i].snr, &rb[i].snr, sizeof(float)) == 0 && ra[i].freq == rb[i].freq;
  std::printf("chunk: %d harmonics leave the spectrum inside the searched grid\n", ncross);
  std::printf("chunk: statistics compared %llu, differing %llu (max |diff| %.3g); hit lists %s\n",
              (unsigned long long) store->ncmp, (unsigned long long) store->ndiff, (double) store->max_abs_diff,
              hits_same ? "identical" : "DIFFER");
  const bool pass = store->ndiff == 0 && hits_same && store->ncmp > 0 && ncross > 0;
  std::printf("chunk: %s\n", pass ? "PASS" : "FAIL");
  cudaFree(d);
  return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------
// fft
// ---------------------------------------------------------------------------------------

struct BandStats : public CoherentSumObserver {
  std::vector<double> edges;   // Hz
  std::vector<std::vector<Hist>> h;   // [rung][band]
  double T;
  BandStats(const CoherentHarmonicSum& cs, const std::vector<double>& e) : edges(e), T(cs.tobs()) {
    h.assign(cs.rungs().size(), std::vector<Hist>(edges.size() + 1));
  }
  void on_stats(const CoherentHarmonicSum& cs, int64_t t0, int n, uint64_t) override {
    std::vector<float> s(n);
    for (size_t r = 0; r < cs.rungs().size(); r++) {
      const CoherentSumRung& rg = cs.rungs()[r];
      cuda_ok(cudaMemcpy(s.data(), cs.d_stats((int) r), sizeof(float) * n, cudaMemcpyDeviceToHost), "stats");
      for (int j = 0; j < n; j++) {
        const int64_t t = t0 + j;
        if (!scored(rg, t)) continue;
        const double f = (double) rg.k * t / (cs.q() * T);
        const size_t b = std::upper_bound(edges.begin(), edges.end(), f) - edges.begin();
        h[r][b].add(s[j]);
      }
    }
  }
};

int run_fft(const Args& a)
{
  size_t nfft; double tsamp;
  const std::string path = get(a, "fft", "");
  const std::string out = get(a, "out", "");
  if (path.empty() || out.empty()) { usage(); return 2; }
  const std::vector<float2> spec = read_presto(path, nfft, tsamp);
  CoherentSumConfig cfg = config_from(a);
  cfg.fixed_scale = getd(a, "fixed_scale", 1.0);
  const bool stats = getl(a, "stats", 0) != 0;
  cfg.keep_stats = stats;
  const int repeat = (int) getl(a, "repeat", 1);
  cufftComplex* d = upload(spec);
  size_t free0 = 0, free1 = 0, free2 = 0, total = 0;
  cuda_ok(cudaMemGetInfo(&free0, &total), "meminfo");
  std::unique_ptr<CoherentHarmonicSum> csp(new CoherentHarmonicSum(cfg, nfft, tsamp));
  CoherentHarmonicSum& cs = *csp;
  cuda_ok(cudaMemGetInfo(&free1, &total), "meminfo");
  std::vector<double> edges;
  {
    std::stringstream ss(get(a, "bands", "1,10,100,1000"));
    std::string tok;
    while (std::getline(ss, tok, ',')) edges.push_back(std::atof(tok.c_str()));
  }
  std::unique_ptr<BandStats> bs;
  if (stats) bs.reset(new BandStats(cs, edges));
  const double mp = cs.measure_mean_power(d);
  const CoherentSumSpectrumStatus nst = cs.last_status();
  std::vector<CoherentSumHit> raw;
  std::printf("fft: device memory free %.1f MiB before construction, %.1f MiB after (workspace %.1f MiB, %ld trials per chunk)\n",
              free0 / 1048576.0, free1 / 1048576.0, cs.workspace_bytes() / 1048576.0, cs.blocksize());
  for (int rep = 0; rep < repeat; rep++) {
    raw.clear();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    cs.search_raw(d, raw, rep == 0 ? bs.get() : 0);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    size_t fr = 0;
    cuda_ok(cudaMemGetInfo(&fr, &total), "meminfo");
    std::printf("fft: search %d: %.3f s, %.2f ns per trial fundamental, %zu raw hits, device memory free %.1f MiB%s\n",
                rep, ms / 1000.0, 1e6 * ms / (double) cs.trials_per_spectrum(), raw.size(), fr / 1048576.0,
                (rep == 0 && stats) ? " (with statistics download)" : "");
  }
  const std::vector<CoherentSumHit> sifted = cs.sift(raw);
  const std::vector<CoherentSumHit> kept = cs.remove_periodic(d, sifted);
  CoherentHarmonicSum::write_hits(out + ".raw.txt", raw);
  CoherentHarmonicSum::write_hits(out + ".sift_noperiodic.txt", sifted);
  CoherentHarmonicSum::write_hits(out + ".sift.txt", kept);
  std::printf("fft: %s N %zu dt %.17g T %.17g\n", path.c_str(), nfft, tsamp, cs.tobs());
  std::printf("fft: min_freq %.17g band_max %.17g fund_max %.17g q %d trials %lld..%lld\n", cfg.min_freq,
              cs.band_max(), cs.fund_max(), cs.q(), (long long) cs.first_trial(), (long long) cs.last_trial());
  std::printf("fft: median-based mean power of the input %.6f (empty bins flagged %d, tail ratio %.3f); scale applied %.9g\n",
              mp, (int) nst.empty_excess, nst.tail_ratio, (double) cs.last_scale());
  std::printf("fft: threshold %.4f: %zu raw hits, %zu sifted, %zu after the periodic-comb filter\n", cfg.min_snr,
              raw.size(), sifted.size(), kept.size());
  if (stats) {
    std::printf("\nper-trial statistic by band (Hz, reported frequency k*t/(qT)), scored trials:\n");
    std::printf("k band count q0.5 q0.9 q0.99 q0.999 q1e-4 max\n");
    for (size_t r = 0; r < cs.rungs().size(); r++)
      for (size_t b = 0; b <= edges.size(); b++) {
        const Hist& h = bs->h[r][b];
        if (h.n == 0) continue;
        char band[64];
        std::snprintf(band, sizeof(band), "%g-%g", b == 0 ? 0.0 : edges[b - 1], b == edges.size() ? cs.band_max() : edges[b]);
        std::printf("bq %d %s %llu %.3f %.3f %.3f %.3f %.3f %.3f\n", cs.rungs()[r].k, band, (unsigned long long) h.n,
                    h.upper_quantile(0.5), h.upper_quantile(0.1), h.upper_quantile(0.01), h.upper_quantile(1e-3),
                    h.upper_quantile(1e-4), h.vmax);
      }
  }
  bs.reset();
  csp.reset();
  cuda_ok(cudaMemGetInfo(&free2, &total), "meminfo");
  std::printf("fft: device memory free %.1f MiB after destruction (%.1f MiB before construction)\n",
              free2 / 1048576.0, free0 / 1048576.0);
  // Construct, search and destroy again: free memory must return to the same value every time.
  const int cycles = (int) getl(a, "cycles", 0);
  for (int c = 0; c < cycles; c++) {
    {
      CoherentHarmonicSum again(cfg, nfft, tsamp);
      std::vector<CoherentSumHit> r2;
      again.search_raw(d, r2);
    }
    size_t fr = 0;
    cuda_ok(cudaMemGetInfo(&fr, &total), "meminfo");
    std::printf("fft: cycle %d: device memory free %.1f MiB after construct/search/destroy\n", c, fr / 1048576.0);
  }
  cudaFree(d);
  return 0;
}

// ---------------------------------------------------------------------------------------
// flood
// ---------------------------------------------------------------------------------------

// Every scored statistic of every rung.
struct AllStats : public CoherentSumObserver {
  std::vector<float> v;
  void on_stats(const CoherentHarmonicSum& cs, int64_t t0, int n, uint64_t) override {
    std::vector<float> s(n);
    for (size_t r = 0; r < cs.rungs().size(); r++) {
      cuda_ok(cudaMemcpy(s.data(), cs.d_stats((int) r), sizeof(float) * n, cudaMemcpyDeviceToHost), "stats");
      for (int j = 0; j < n; j++)
        if (scored(cs.rungs()[r], t0 + j)) v.push_back(s[j]);
    }
  }
};

int run_flood(const Args& a)
{
  const size_t nfft = (size_t) getl(a, "nfft", 1L << 22);
  const double tsamp = getd(a, "tsamp", 64e-6);
  CoherentSumConfig cfg = config_from(a);
  cfg.min_snr = (float) getd(a, "min_snr", -1e30);
  cfg.keep_stats = true;
  cfg.fixed_scale = 0.0;
  const std::vector<float2> spec = white_spectrum(nfft, (unsigned long long) getl(a, "seed", 1));
  cufftComplex* d = upload(spec);
  CoherentHarmonicSum cs(cfg, nfft, tsamp);
  AllStats all;
  std::vector<CoherentSumHit> raw;
  auto t0 = std::chrono::steady_clock::now();
  cs.search_raw(d, raw, &all);
  const double t_search = seconds_since(t0);
  const CoherentSumSpectrumStatus st = cs.last_status();
  const size_t cap = (size_t) cfg.max_raw_hits;
  size_t above = 0;
  for (float v : all.v) above += v > cfg.min_snr;
  const size_t expect = std::min(cap, above);
  bool pass = st.searched && raw.size() == expect && st.truncated == (above > cap);
  float floor_true = 0;
  if (above > cap) {
    std::vector<float> v = all.v;
    std::nth_element(v.begin(), v.begin() + (cap - 1), v.end(), std::greater<float>());
    floor_true = v[cap - 1];
    size_t stronger_all = 0, stronger_kept = 0;
    float kept_min = INFINITY;
    for (float x : all.v) stronger_all += x > floor_true;
    for (const auto& h : raw) { stronger_kept += h.snr > floor_true; kept_min = std::min(kept_min, h.snr); }
    pass = pass && st.truncation_snr == floor_true && kept_min >= floor_true && stronger_kept == stronger_all;
    std::printf("flood: %zu scored statistics above %.3g; kept %zu (limit %zu), weakest kept %.6f, true %zu-th largest %.6f; "
                "all %zu stronger than it kept: %s\n", above, (double) cfg.min_snr, raw.size(), cap,
                (double) kept_min, cap, (double) floor_true, stronger_all, stronger_kept == stronger_all ? "yes" : "NO");
  } else {
    std::printf("flood: %zu scored statistics above %.3g; kept %zu (limit %zu), not truncated\n", above,
                (double) cfg.min_snr, raw.size(), cap);
  }
  t0 = std::chrono::steady_clock::now();
  const std::vector<CoherentSumHit> sifted = cs.sift(raw);
  const double t_sift = seconds_since(t0);
  t0 = std::chrono::steady_clock::now();
  const std::vector<CoherentSumHit> kept = cs.remove_periodic(d, sifted);
  const double t_per = seconds_since(t0);
  std::printf("flood: search %.2f s (statistics downloaded), sift %.3f s -> %zu, periodic filter %.3f s -> %zu\n",
              t_search, t_sift, sifted.size(), t_per, kept.size());
  // The kept hits must not depend on the chunk size.
  const long block_b = getl(a, "block_b", 0);
  if (block_b > 0) {
    CoherentSumConfig cb = cfg;
    cb.blocksize = block_b;
    cb.keep_stats = false;
    CoherentHarmonicSum B(cb, nfft, tsamp);
    std::vector<CoherentSumHit> rb;
    t0 = std::chrono::steady_clock::now();
    B.search_raw(d, rb);
    const double tb = seconds_since(t0);
    bool same = rb.size() == raw.size();
    for (size_t i = 0; same && i < raw.size(); i++)
      same = raw[i].t == rb[i].t && raw[i].k == rb[i].k && raw[i].width == rb[i].width &&
             std::memcmp(&raw[i].snr, &rb[i].snr, sizeof(float)) == 0;
    std::printf("flood: blocksize %ld vs %ld (%.2f s): kept hits %s\n", cs.blocksize(), B.blocksize(), tb,
                same ? "identical" : "DIFFER");
    pass = pass && same;
  }
  std::printf("flood: status truncated=%d truncation_snr=%.6f; %s\n", (int) st.truncated, (double) st.truncation_snr,
              pass ? "PASS" : "FAIL");
  cudaFree(d);
  return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------
// empty
// ---------------------------------------------------------------------------------------

int run_empty(const Args& a)
{
  const size_t nfft = (size_t) getl(a, "nfft", 1L << 22);
  const double tsamp = getd(a, "tsamp", 64e-6);
  CoherentSumConfig cfg = config_from(a);
  cfg.fixed_scale = 0.0;
  const std::string pattern = get(a, "pattern", "top");
  const double fill = getd(a, "fill", 0.0);
  const bool zero_phase = get(a, "phase", "random") == "zero";
  const bool search = getl(a, "search", 1) != 0;
  std::vector<double> fractions;
  {
    std::stringstream ss(get(a, "fractions", "0,0.001,0.003,0.01,0.03,0.1,0.3,0.5,0.7,0.9,0.95,0.98,0.985,0.99"));
    std::string tok;
    while (std::getline(ss, tok, ',')) fractions.push_back(std::atof(tok.c_str()));
  }
  const unsigned long long seed = (unsigned long long) getl(a, "seed", 1);
  const std::vector<float2> base = white_spectrum(nfft, seed);
  // The normalisation sample, as measure_mean_power takes it.
  const double T = nfft * tsamp;
  const int64_t namps = (int64_t) (nfft / 2);
  int64_t lo = std::max<int64_t>((int64_t) std::ceil(1.0 * T), 16);
  int64_t count = namps - lo;
  if (count < 1024) { lo = namps / 2; count = namps - lo; }
  const int64_t stride = std::max<int64_t>(1, count / (1 << 18));
  const int nsamp = (int) std::min<int64_t>(count / stride, 1 << 18);
  const int64_t span = namps - lo;
  const int64_t nblocks = span / 64;
  std::vector<int64_t> order(nblocks);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937_64 rng(seed + 7);
  std::shuffle(order.begin(), order.end(), rng);
  std::uniform_real_distribution<double> ph(0.0, 2.0 * M_PI);
  CoherentHarmonicSum cs(cfg, nfft, tsamp);
  std::printf("empty: nfft %zu, sample of %d bins (every %lld-th from bin %lld), pattern %s, empty-bin power %.3g, threshold %.2f\n",
              nfft, nsamp, (long long) stride, (long long) lo, pattern.c_str(), fill, (double) cfg.min_snr);
  std::printf("empty: fraction sample_fraction plain_estimate estimate flagged nempty searched hits_plain hits sifted_plain sifted tail_ratio not_noise_like [reason]\n");
  for (double z : fractions) {
    std::vector<float2> s = base;
    std::vector<char> empty(namps + 1, 0);
    if (pattern == "top") {
      const int64_t first = namps - (int64_t) std::llround(z * span);
      for (int64_t b = first; b < namps; b++) empty[b] = 1;
    } else {
      const int64_t nb = (int64_t) std::llround(z * nblocks);
      for (int64_t i = 0; i < nb; i++)
        for (int64_t b = lo + order[i] * 64; b < lo + order[i] * 64 + 64; b++) empty[b] = 1;
    }
    // phase=zero gives every emptied bin the same real amplitude, which is what peasoup's
    // birdie zapper leaves (it writes 1 + 0i into the dereddened spectrum).
    for (int64_t b = 0; b < namps; b++)
      if (empty[b]) {
        const double amp = std::sqrt(fill), p = zero_phase ? 0.0 : ph(rng);
        s[b] = make_float2((float) (amp * std::cos(p)), (float) (amp * std::sin(p)));
      }
    std::vector<float> samp(nsamp);
    int in_empty = 0;
    for (int i = 0; i < nsamp; i++) {
      const float2 v = s[lo + (int64_t) i * stride];
      samp[i] = v.x * v.x + v.y * v.y;
      in_empty += empty[lo + (int64_t) i * stride];
    }
    std::sort(samp.begin(), samp.end());
    const double med = (nsamp % 2) ? samp[nsamp / 2] : 0.5 * ((double) samp[nsamp / 2 - 1] + (double) samp[nsamp / 2]);
    const double plain = med / std::log(2.0);
    cufftComplex* d = upload(s);
    const double est = cs.measure_mean_power(d);
    const CoherentSumSpectrumStatus st = cs.last_status();
    long hits_plain = -1, hits = -1, sift_plain = -1, sift_new = -1;
    if (search) {
      std::vector<CoherentSumHit> raw;
      cs.search_raw(d, raw);
      if (cs.last_status().searched) {
        hits = (long) raw.size();
        sift_new = (long) cs.remove_periodic(d, cs.sift(raw)).size();
      }
      if (plain > 0) {
        CoherentSumConfig c2 = cfg;
        c2.fixed_scale = 1.0 / std::sqrt(plain);    // the normalisation without the empty-bin test
        CoherentHarmonicSum old(c2, nfft, tsamp);
        std::vector<CoherentSumHit> r2;
        old.search_raw(d, r2);
        hits_plain = (long) r2.size();
        sift_plain = (long) old.remove_periodic(d, old.sift(r2)).size();
      }
    }
    std::printf("em %.4f %.4f %.5f %.5f %d %d %d %ld %ld %ld %ld %.2f %d %s\n", z, (double) in_empty / nsamp, plain, est,
                (int) st.empty_excess, st.nempty, (int) (est > 0), hits_plain, hits, sift_plain, sift_new,
                st.tail_ratio, (int) st.not_noise_like,
                st.skip_reason.empty() ? "" : ("[" + st.skip_reason + "]").c_str());
    cudaFree(d);
  }
  return 0;
}

// ---------------------------------------------------------------------------------------
// harm
// ---------------------------------------------------------------------------------------

int run_harm(const Args& a)
{
  const long n = getl(a, "n", 10000);
  const long families = getl(a, "families", 200);
  std::mt19937_64 rng((unsigned long long) getl(a, "seed", 1));
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<CoherentSumHit> c;
  auto add = [&](double r, double snr) {
    CoherentSumHit h;
    h.t = 0; h.k = 1; h.nharm = 60; h.nbins = 120; h.width = 1;
    h.snr = (float) snr; h.r = r; h.freq = r / 1000.0;
    c.push_back(h);
  };
  // Families: a fundamental and members near (n/m) times it, inside and just outside the
  // 0.25-bin tolerance, so that both outcomes of the rule are exercised.
  for (long f = 0; f < families && (long) c.size() < n; f++) {
    const double r0 = 1000.0 + u01(rng) * 2e5, s0 = 10.0 + 90.0 * u01(rng);
    add(r0, s0);
    for (int j = 0; j < 30 && (long) c.size() < n; j++) {
      const int num = 1 + (int) (u01(rng) * 20), den = 1 + (int) (u01(rng) * 20);
      add(r0 * num / den + (u01(rng) - 0.5) * 0.7, s0 * (0.1 + 0.9 * u01(rng)));
    }
  }
  while ((long) c.size() < n) add(800.0 + u01(rng) * 1e6, 8.0 + 12.0 * u01(rng));
  std::stable_sort(c.begin(), c.end(), [](const CoherentSumHit& x, const CoherentSumHit& y) { return x.freq < y.freq; });
  auto t0 = std::chrono::steady_clock::now();
  const std::vector<CoherentSumHit> fast = CoherentHarmonicSum::remove_harmonics(c);
  const double t_fast = seconds_since(t0);
  t0 = std::chrono::steady_clock::now();
  const std::vector<CoherentSumHit> direct = CoherentHarmonicSum::remove_harmonics_direct(c);
  const double t_direct = seconds_since(t0);
  bool same = fast.size() == direct.size();
  for (size_t i = 0; same && i < fast.size(); i++) same = fast[i].r == direct[i].r && fast[i].snr == direct[i].snr;
  std::printf("harm: %zu hits (%ld families): indexed %zu kept in %.3f s, direct %zu kept in %.3f s: %s\n", c.size(),
              families, fast.size(), t_fast, direct.size(), t_direct, same ? "IDENTICAL" : "DIFFER");
  return same ? 0 : 1;
}

// ---------------------------------------------------------------------------------------
// band
// ---------------------------------------------------------------------------------------

// Reported frequencies (Hz) that rung r scores from trials [t0, t1], widened by half the
// rung's report spacing so that adjacent intervals touch.
struct Cover { double lo, hi; int k; };

void add_cover(std::vector<Cover>& c, int k, int64_t t0, int64_t t1, double qT)
{
  if (t0 > t1) return;
  c.push_back(Cover{(k * (double) t0 - 0.5 * k) / qT, (k * (double) t1 + 0.5 * k) / qT, k});
}

// Total length of [lo, hi] not covered by c.
double uncovered(std::vector<Cover> c, double lo, double hi)
{
  std::sort(c.begin(), c.end(), [](const Cover& x, const Cover& y) { return x.lo < y.lo; });
  double at = lo, gap = 0.0;
  for (const Cover& v : c) {
    if (v.lo > at) gap += std::min(v.lo, hi) - at;
    at = std::max(at, v.hi);
    if (at >= hi) break;
  }
  if (at < hi) gap += hi - at;
  return std::max(gap, 0.0);
}

// For a grid of bands and ladders: every reported frequency in [min_freq, max_freq] must be
// scored by some rung, and by the deepest-folded rung whose trial grid reaches it; the trials
// the reference (CoherentSearch.jl's BandMask) scores must all be scored.  Also prints how much
// of each band the reference's mask leaves unscored.  Then one search of a white spectrum at a
// threshold below the noise, where every scored trial is a detection, checks that the kernels
// score exactly the trials of the masks.
int run_band(const Args& a)
{
  const size_t nfft = (size_t) getl(a, "nfft", 1L << 22);
  const double tsamp = getd(a, "tsamp", 64e-6);
  const std::vector<double> mins = {0.1, 1.0, 10.0, 30.0, 100.0, 150.0, 183.0, 250.0, 400.0, 700.0, 1000.0};
  const std::vector<double> maxs = {50.0, 200.0, 1100.0, 2000.0, 5000.0};
  const std::vector<std::pair<int, int>> ladders = {{60, 6}, {32, 4}, {16, 8}, {60, 1}};
  int nconf = 0, nfail = 0;
  for (const auto& ld : ladders) {
    for (double mx : maxs) {
      for (double mn : mins) {
        if (!(mn < mx)) continue;
        CoherentSumConfig cfg;
        cfg.nharms = ld.first; cfg.maxdecim = ld.second; cfg.min_freq = mn; cfg.max_freq = mx;
        cfg.blocksize = 4096;
        nconf++;
        std::unique_ptr<CoherentHarmonicSum> cs;
        try {
          cs.reset(new CoherentHarmonicSum(cfg, nfft, tsamp));
        } catch (const std::exception& e) {
          std::printf("band nharms %d maxdecim %d %g-%g Hz: FAIL (%s)\n", ld.first, ld.second, mn, mx, e.what());
          nfail++;
          continue;
        }
        const int q = cs->q();
        const double T = cs->tobs(), qT = q * T, fmax = cs->fund_max(), bmax = cs->band_max();
        if (!(mn < bmax)) { nconf--; continue; }   // band entirely above Nyquist
        // The reference's mask, recomputed from its definition.
        const double rfloor = mn * T - 0.25 / q, rceil = fmax * T + 0.25 / q;
        const int64_t t_grid_last = (int64_t) std::floor(q * fmax * T);
        std::vector<Cover> cov, ref;
        bool superset = true, deepest = true;
        int kmax = 0;
        for (const CoherentSumRung& r : cs->rungs()) {
          kmax = std::max(kmax, r.k);
          const int64_t tnyq = ((int64_t) q * (int64_t) (nfft / 2) - 1) / r.k;
          const int64_t a0 = std::max<int64_t>(1, (int64_t) std::ceil(q * rfloor));
          const int64_t a1 = std::min(t_grid_last, tnyq);
          const int64_t b0 = std::max<int64_t>(1, (int64_t) std::ceil(q * rfloor / r.k));
          const int64_t b1 = std::min(std::min(t_grid_last, (int64_t) std::floor(q * rceil / r.k)), tnyq);
          superset = superset && r.a0 == a0 && r.a1 == a1 && r.b0 == b0 && (b0 > b1 || r.b1 >= b1);
          add_cover(cov, r.k, r.a0, r.a1, qT);
          add_cover(cov, r.k, r.b0, r.b1, qT);
          add_cover(ref, r.k, a0, a1, qT);
          add_cover(ref, r.k, b0, b1, qT);
        }
        // The band's edges can fall up to a report spacing short: that is the grid, not a hole.
        const double lo = mn + kmax / qT, hi = bmax - kmax / qT;
        const double hole = uncovered(cov, lo, hi), ref_hole = uncovered(ref, lo, hi);
        // Deepest fold: between any two interval edges, the smallest k that scores the
        // midpoint must be the smallest k whose grid of fundamentals reaches it.
        std::vector<double> edges;
        for (const Cover& v : cov) { edges.push_back(v.lo); edges.push_back(v.hi); }
        edges.push_back(lo); edges.push_back(hi);
        std::sort(edges.begin(), edges.end());
        for (size_t i = 0; i + 1 < edges.size() && deepest; i++) {
          const double m = 0.5 * (edges[i] + edges[i + 1]);
          if (!(m > lo && m < hi) || edges[i + 1] - edges[i] < 4.0 * kmax / qT) continue;
          int kbest = INT_MAX, kreach = INT_MAX;
          for (const Cover& v : cov) if (m >= v.lo && m <= v.hi) kbest = std::min(kbest, v.k);
          for (const CoherentSumRung& r : cs->rungs()) if (m / r.k <= fmax) kreach = std::min(kreach, r.k);
          deepest = kbest == kreach;
        }
        const bool pass = hole == 0.0 && superset && deepest;
        nfail += !pass;
        std::printf("band nharms %d maxdecim %d %g-%g Hz (fundamentals to %.6g Hz): reference leaves %.6g Hz "
                    "unscored, peasoup %.6g Hz; reference trials all scored: %s; deepest rung: %s: %s\n",
                    ld.first, ld.second, mn, mx, fmax, ref_hole, hole, superset ? "yes" : "NO",
                    deepest ? "yes" : "NO", pass ? "PASS" : "FAIL");
      }
    }
  }
  std::printf("band: %d configurations, %d failed\n", nconf, nfail);

  // The kernels score exactly the masked trials.
  CoherentSumConfig cfg = config_from(a);
  cfg.min_freq = getd(a, "search_min_freq", 150.0);
  cfg.max_freq = getd(a, "search_max_freq", 1100.0);
  cfg.min_snr = -1e30f;
  cfg.max_raw_hits = 1L << 26;
  const size_t snfft = (size_t) getl(a, "search_nfft", 1L << 16);
  const std::vector<float2> spec = white_spectrum(snfft, 1);
  cufftComplex* d = upload(spec);
  CoherentHarmonicSum cs(cfg, snfft, tsamp);
  std::vector<CoherentSumHit> raw;
  cs.search_raw(d, raw);
  cudaFree(d);
  std::vector<std::pair<int64_t, int>> got, want;
  for (const CoherentSumHit& h : raw) got.push_back(std::make_pair(h.t, h.k));
  for (int64_t t = cs.first_trial(); t <= cs.last_trial(); t++)
    for (const CoherentSumRung& r : cs.rungs())
      if (scored(r, t)) want.push_back(std::make_pair(t, r.k));
  std::sort(got.begin(), got.end());
  std::sort(want.begin(), want.end());
  const bool same = got == want;
  double fmin_rep = INFINITY, fmax_rep = -INFINITY;
  for (const CoherentSumHit& h : raw) { fmin_rep = std::min(fmin_rep, h.freq); fmax_rep = std::max(fmax_rep, h.freq); }
  std::printf("band search: nfft %zu, %g-%g Hz: %zu detections, %zu masked trials, reported %.6g-%.6g Hz: %s\n",
              snfft, cfg.min_freq, cfg.max_freq, got.size(), want.size(), fmin_rep, fmax_rep,
              same ? "IDENTICAL" : "DIFFER");
  return (nfail == 0 && same) ? 0 : 1;
}

// ---------------------------------------------------------------------------------------
// accplan
// ---------------------------------------------------------------------------------------

int run_accplan(const Args& a)
{
  // The pipeline passes these as floats: tsamp, centre frequency and channel width from the
  // header (MHz converted to Hz), the pulse width in seconds.
  AccelerationPlan plan((float) getd(a, "acc_start", -5.0), (float) getd(a, "acc_end", 5.0),
                        (float) getd(a, "acc_tol", 1.1), (float) (getd(a, "acc_pulse_width", 64.0) * 1e-6),
                        (size_t) getl(a, "nsamps", 1L << 26), (float) getd(a, "tsamp", 64e-6),
                        (float) getd(a, "cfreq", 1400.0) * 1e6f, (float) getd(a, "foff", -1.0) * 1e6f);
  const float cdm = (float) getd(a, "cdm", 0.0);
  const double d0 = getd(a, "dm_start", 0.0), d1 = getd(a, "dm_end", 0.0), ds = getd(a, "dm_step", 1.0);
  long total = 0, ndm = 0, lo = LONG_MAX, hi = 0;
  std::vector<float> acc;
  for (long i = 0; d0 + i * ds <= d1 + 1e-9; i++) {
    const float dm = (float) (d0 + i * ds);
    plan.generate_accel_list(dm, cdm, acc);
    std::printf("accplan dm %.4f trials %zu step %.6g\n", dm, acc.size(), (double) plan.accel_step(dm, cdm));
    total += (long) acc.size(); ndm++;
    lo = std::min(lo, (long) acc.size()); hi = std::max(hi, (long) acc.size());
  }
  std::printf("accplan: %ld DMs, %ld acceleration trials in all, %ld to %ld per DM\n", ndm, total, lo, hi);
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 2) { usage(); return 2; }
  const std::string mode = argv[1];
  Args a;
  for (int i = 2; i < argc; i++) {
    const std::string s = argv[i];
    const size_t eq = s.find('=');
    if (eq == std::string::npos) { usage(); return 2; }
    a[s.substr(0, eq)] = s.substr(eq + 1);
  }
  try {
    if (mode == "interp") return run_interp(a);
    if (mode == "noise") return run_noise(a);
    if (mode == "chunk") return run_chunk(a);
    if (mode == "fft") return run_fft(a);
    if (mode == "flood") return run_flood(a);
    if (mode == "empty") return run_empty(a);
    if (mode == "harm") return run_harm(a);
    if (mode == "band") return run_band(a);
    if (mode == "accplan") return run_accplan(a);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  usage();
  return 2;
}
