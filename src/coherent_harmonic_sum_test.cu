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
//
// Arguments are key=value pairs; see usage().

#include "transforms/coherent_harmonic_sum.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <complex>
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
    "  fft:    fft=PATH.fft out=STEM fixed_scale=1 bands=0.1,1,10,100,1000 stats=1\n");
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
  c.fixed_scale = getd(a, "fixed_scale", 0.0);
  return c;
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
  // false-alarm levels quoted for CoherentSearch.jl at 8.36M trials per rung
  const double ref[2][2] = { {1, 6.167}, {4, 5.514} };
  for (int i = 0; i < 2; i++)
    for (size_t r = 0; r < cs.rungs().size(); r++)
      if (cs.rungs()[r].k == (int) ref[i][0]) {
        const double v = ns.full[r].upper_quantile(1e-5);
        const double dev = v / ref[i][1] - 1.0;
        std::printf("fap1e-5 k=%d: %.3f over %llu full trials, quoted %.3f, deviation %+.2f%%\n", (int) ref[i][0], v,
                    (unsigned long long) ns.full[r].n, ref[i][1], 100 * dev);
      }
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
  const std::vector<CoherentSumHit> kept = cs.sift(raw);
  CoherentHarmonicSum::write_hits(out + ".raw.txt", raw);
  CoherentHarmonicSum::write_hits(out + ".sift.txt", kept);
  std::printf("fft: %s N %zu dt %.17g T %.17g\n", path.c_str(), nfft, tsamp, cs.tobs());
  std::printf("fft: min_freq %.17g band_max %.17g fund_max %.17g q %d trials %lld..%lld\n", cfg.min_freq,
              cs.band_max(), cs.fund_max(), cs.q(), (long long) cs.first_trial(), (long long) cs.last_trial());
  std::printf("fft: median-based mean power of the input %.6f; scale applied %.9g\n", mp, (double) cs.last_scale());
  std::printf("fft: threshold %.4f: %zu raw hits, %zu sifted\n", cfg.min_snr, raw.size(), kept.size());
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
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  usage();
  return 2;
}
