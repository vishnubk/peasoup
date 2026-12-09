// Coherent harmonic sum (see include/transforms/coherent_harmonic_sum.hpp).
//
// Per chunk of trial fundamentals the device work is three stages:
//   1. cohsum_interp_kernel: interpolate harmonics 1..H of every trial and write each rung's
//      harmonic stack [0, A_k, A_2k, ..., A_{H_k k}] in the layout cuFFT reads;
//   2. one batched C2R transform per rung (unnormalised, 2*H_k real points per trial);
//   3. cohsum_boxcar_kernel: peak boxcar statistic per trial and rung, and compaction of the
//      trials above threshold into a hit list.
// Everything on the device is single precision.  Grid positions, frequencies and the
// normalisation constants are computed on the host in 64-bit integers and double precision.

#include "transforms/coherent_harmonic_sum.hpp"
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace {

const int kInterpTile = 32;     // trials per interpolation tile (one warp lane each)
const int kInterpWarps = 8;     // warps per interpolation block; warp w takes h = w+1, w+9, ...
const int kBoxcarBlock = 64;    // trials per boxcar block
const int kWtabStride = COHSUM_TAPS + 1;  // odd row stride: distinct residues hit distinct banks
const long kMinPlanBatch = 4096;
const int kNormSamples = 1 << 18;

struct CohSumRawHit {
  int i;       // trial index within the chunk
  int rung;
  float snr;
  int width;
};

struct CohSumInterpParams {
  const float2* spec;
  int n;
  int q;
  int nharms;
  float scale;
  unsigned long long active;
  int base0[COHSUM_MAX_HARMS];   // floor(h*t0/q) - (m/2 - 1): first bin of the window at t0
  int res0[COHSUM_MAX_HARMS];    // (h*t0) mod q
  int nrungs;
  int k[COHSUM_MAX_RUNGS];
  int nharm[COHSUM_MAX_RUNGS];
  float2* stack[COHSUM_MAX_RUNGS];
};

struct CohSumBoxcarParams {
  const float* prof;
  int nbins;
  int n;
  long long t0;
  int nwidths;
  int widths[COHSUM_MAX_WIDTHS];
  float invsw[COHSUM_MAX_WIDTHS];
  int wmax;
  int stride;
  long long a0, a1, b0, b1;
  float thresh;
  int rung;
  float* stat;
  int* bestw;
  CohSumRawHit* hits;
  unsigned int* nhits;
  unsigned int cap;
};

// Interpolation, after Eqn. 30 of Ransom, Eikenberry & Middleditch (2002): the amplitude at
// r = floor(r) + dr is A(dr) * sum_u F[floor(r) - 7 + u] / (dr - (u - 7)), u = 0..15, with
// A(dr) = conj(sin(pi dr) exp(i pi dr) / pi).  Trial t sits at r = t/q, so harmonic h is at
// h*t/q: its integer part and residue come from exact integer arithmetic and only q residues
// exist, which is why the weights are a q-row table rather than computed per trial.
//
// A block owns a tile of 32 consecutive trials and computes all harmonics for them into
// shared memory, then writes every rung's stacks for the tile.  The stacks are trial-major
// (H_k+1 complex values per trial), so a tile's stack is one contiguous run and the writes
// are coalesced.
__global__ void cohsum_interp_kernel(CohSumInterpParams p, const float* __restrict__ wtab,
                                     const float2* __restrict__ atab)
{
  extern __shared__ float smem[];
  const int q = p.q;
  const int wwords = ((q * kWtabStride + 1) / 2) * 2;   // keep the float2 arrays 8-byte aligned
  float* sw = smem;
  float2* sa = reinterpret_cast<float2*>(smem + wwords);
  float2* tile = sa + q;
  const int tstride = kInterpTile + 1;
  const int nthreads = blockDim.x * blockDim.y;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;

  for (int i = tid; i < q * kWtabStride; i += nthreads) sw[i] = wtab[i];
  for (int i = tid; i < q; i += nthreads) sa[i] = atab[i];

  const int ntiles = (p.n + kInterpTile - 1) / kInterpTile;
  for (int tix = blockIdx.x; tix < ntiles; tix += gridDim.x) {
    __syncthreads();   // tables loaded / previous tile written out
    const int lane = threadIdx.x;
    const int i = tix * kInterpTile + lane;
    for (int h = threadIdx.y + 1; h <= p.nharms; h += blockDim.y) {
      float2 v = make_float2(0.0f, 0.0f);
      if (i < p.n && ((p.active >> (h - 1)) & 1ULL)) {
        // res0 < q and h*i < 64 * 2^20, so the advance fits in 32 bits.
        const int x = p.res0[h - 1] + h * i;
        const int adv = x / q;
        const int res = x - adv * q;
        const float2* f = p.spec + (p.base0[h - 1] + adv);
        const float* w = sw + res * kWtabStride;
        float sr = 0.0f, si = 0.0f;
#pragma unroll
        for (int u = 0; u < COHSUM_TAPS; u++) {
          const float2 a = __ldg(f + u);
          sr = fmaf(w[u], a.x, sr);
          si = fmaf(w[u], a.y, si);
        }
        const float2 A = sa[res];
        v.x = (A.x * sr - A.y * si) * p.scale;
        v.y = (A.x * si + A.y * sr) * p.scale;
      }
      tile[h * tstride + lane] = v;
    }
    __syncthreads();
    const int ntr = min(kInterpTile, p.n - tix * kInterpTile);
    for (int r = 0; r < p.nrungs; r++) {
      const int k = p.k[r];
      const int hk = p.nharm[r];
      const int rows = hk + 1;
      float2* dst = p.stack[r] + (size_t) tix * kInterpTile * rows;
      for (int idx = tid; idx < ntr * rows; idx += nthreads) {
        const int tl = idx / rows;
        const int row = idx - tl * rows;
        float2 v = make_float2(0.0f, 0.0f);       // row 0 is DC, held at zero
        if (row > 0) {
          v = tile[(row * k) * tstride + tl];
          // The profile's own Nyquist harmonic: a C2R transform keeps only its real part.
          // Zeroing the imaginary part makes that explicit rather than library-dependent.
          if (row == hk) v.y = 0.0f;
        }
        dst[idx] = v;
      }
    }
  }
}

// Peak boxcar matched-filter statistic of each trial's profile, as _boxcar_psum! and
// _boxcar_scan compute it: a wrapped prefix sum, then for each width the maximum boxcar sum
// over phase, minus duty times the profile total, times 1/sd(S_w) for this rung's set of
// available harmonics.  The profiles of a block's trials are staged in shared memory with an
// odd stride so that each thread's sequential walk over its own profile is conflict-free.
__global__ void cohsum_boxcar_kernel(CohSumBoxcarParams p)
{
  extern __shared__ float sh[];
  const int tile0 = blockIdx.x * kBoxcarBlock;
  const int nv = min(kBoxcarBlock, p.n - tile0);
  const int nbins = p.nbins;
  const float* g = p.prof + (size_t) tile0 * nbins;
  for (int idx = threadIdx.x; idx < nv * nbins; idx += blockDim.x) {
    const int tl = idx / nbins;
    const int i = idx - tl * nbins;
    sh[tl * p.stride + 1 + i] = g[idx];
  }
  __syncthreads();
  const int tl = threadIdx.x;
  if (tl >= nv) return;
  float* ps = sh + tl * p.stride;
  for (int i = 1; i <= p.wmax; i++) ps[nbins + i] = ps[i];
  ps[0] = 0.0f;
  float acc = 0.0f;
  for (int i = 1; i <= nbins + p.wmax; i++) {
    acc += ps[i];
    ps[i] = acc;
  }
  const float stot = ps[nbins] - ps[0];
  float best = -INFINITY;
  int bw = p.widths[0];
  for (int wi = 0; wi < p.nwidths; wi++) {
    const int w = p.widths[wi];
    const float duty = (float) w / (float) nbins;
    float m = ps[w] - ps[0];
    for (int ph = 1; ph < nbins; ph++) {
      const float d = ps[ph + w] - ps[ph];
      m = (d > m) ? d : m;
    }
    const float c = (m - duty * stot) * p.invsw[wi];
    if (c > best) { best = c; bw = w; }
  }
  const int j = tile0 + tl;
  if (p.stat) { p.stat[j] = best; p.bestw[j] = bw; }
  const long long t = p.t0 + j;
  const bool scored = (t >= p.a0 && t <= p.a1) || (t >= p.b0 && t <= p.b1);
  if (scored && best > p.thresh) {
    const unsigned int slot = atomicAdd(p.nhits, 1u);
    if (slot < p.cap) {
      CohSumRawHit hit;
      hit.i = j; hit.rung = p.rung; hit.snr = best; hit.width = bw;
      p.hits[slot] = hit;
    }
  }
}

__global__ void cohsum_gather_power_kernel(const float2* __restrict__ spec, long long lo,
                                           long long stride, int n, float* __restrict__ out)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float2 f = spec[lo + (long long) i * stride];
    out[i] = f.x * f.x + f.y * f.y;
  }
}

void check_cufft(cufftResult r, const char* what)
{
  if (r != CUFFT_SUCCESS) {
    std::ostringstream s;
    s << "cuFFT error " << (int) r << " in coherent harmonic sum: " << what;
    throw std::runtime_error(s.str());
  }
}

void check_cuda(const char* what)
{
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::ostringstream s;
    s << "CUDA error in coherent harmonic sum (" << what << "): " << cudaGetErrorString(e);
    throw std::runtime_error(s.str());
  }
}

// Integer square root (floor) of a non-negative value.
int64_t isqrt64(int64_t v)
{
  if (v <= 0) return 0;
  int64_t r = (int64_t) std::sqrt((double) v);
  while (r * r > v) r--;
  while ((r + 1) * (r + 1) <= v) r++;
  return r;
}

// _harmonically_related of CoherentSearch.jl: hi/lo close to n/m with 1 <= n, m <= N,
// N = min(numharm, floor(sqrt(lo))), to within tol bins on the common comb.
bool harmonically_related(double r1, double r2, int numharm, double tol)
{
  const double lo = std::min(r1, r2), hi = std::max(r1, r2);
  if (!(lo > 0)) return false;
  int64_t N = isqrt64((int64_t) std::floor(std::max(lo, 0.0)));
  N = std::max<int64_t>(1, std::min<int64_t>(N, std::max(numharm, 1)));
  for (int64_t m = 1; m <= N; m++) {
    const double n = std::nearbyint(m * hi / lo);    // ties to even, as Julia's round
    if (n < 1 || n > N) continue;
    if (std::fabs(m * hi - n * lo) <= tol * m) return true;
  }
  return false;
}

}  // namespace

// ---------------------------------------------------------------------------------------
// Host helpers ported from CoherentSearch.jl src/search.jl
// ---------------------------------------------------------------------------------------

std::vector<int> CoherentHarmonicSum::decimation_set(int nharms, int maxdecim)
{
  std::vector<int> ks;
  for (int k = 1; k <= std::max(1, maxdecim); k++)
    if (nharms / k >= 2) ks.push_back(k);
  return ks;
}

std::vector<int> CoherentHarmonicSum::boxcar_widths(int nbins, double fsp, double maxfrac)
{
  if (nbins < 2) throw std::runtime_error("boxcar_widths needs nbins >= 2");
  const int wmax = std::min(std::max(1, (int) std::floor(maxfrac * nbins)), nbins - 1);
  std::vector<int> ws;
  int w = 1;
  while (w <= wmax) {
    ws.push_back(w);
    w = std::max((int) std::floor(fsp * w), w + 1);
  }
  return ws;
}

// The pruning keeps the diagonal of the (rung, width) grid: width 1 only on the deepest fold
// (k = kmin), widths above 6 only on the shallowest (k = kmax).  It is sound only because the
// other rungs cover what is dropped, hence the checks on the ladder itself.
std::vector<int> CoherentHarmonicSum::ladder_boxcar_widths(int nbins, int k, const std::vector<int>& ks_in)
{
  const int ladder_wmax = 6;
  std::vector<int> ws = boxcar_widths(nbins);
  std::vector<int> ks = ks_in;
  std::sort(ks.begin(), ks.end());
  if (ks.size() <= 1) return ws;
  for (size_t i = 0; i + 1 < ks.size(); i++)
    if (ks[i + 1] > (ladder_wmax / 2) * ks[i]) return ws;
  const int kmin = ks.front(), kmax = ks.back();
  std::vector<int> pruned;
  for (int w : ws)
    if ((w >= 2 || k == kmin) && (w <= ladder_wmax || k == kmax)) pruned.push_back(w);
  return pruned.empty() ? ws : pruned;
}

// var(S_w) of a width-w boxcar sum over a profile made by an unnormalised C2R transform of
// [0, a_1, ..., a_H] (H = nbins/2) whose filled a_j have unit mean power: each filled harmonic
// below the profile's Nyquist contributes 2 D_j^2, the Nyquist one 0.5 D_H^2 (real part only),
// D_j = sin(pi j w / nbins) / sin(pi j / nbins).  The independent-bin form 1/sqrt(w(1 - w/n))
// is wrong here because a band-limited profile's bins are correlated.
double CoherentHarmonicSum::boxcar_variance(int nbins, int w, const std::vector<bool>& filled)
{
  const int H = nbins / 2;
  double v = 0.0;
  for (int j = 1; j <= H - 1; j++) {
    if (!filled[j - 1]) continue;
    const double d = std::sin(M_PI * ((double) (j * w) / nbins)) / std::sin(M_PI * ((double) j / nbins));
    v += 2.0 * d * d;
  }
  if (filled[H - 1]) {
    const double d = std::sin(M_PI * (w / 2.0));
    v += 0.5 * d * d;
  }
  return v;
}

// ---------------------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------------------

CoherentHarmonicSum::CoherentHarmonicSum(const CoherentSumConfig& cfg, size_t fft_size,
                                         double tsamp, size_t free_bytes_budget)
  : cfg_(cfg), N_(fft_size), namps_((int64_t) (fft_size / 2)), tsamp_(tsamp),
    T_((double) fft_size * tsamp), q_(2 * cfg.nharms), m2_(COHSUM_TAPS / 2),
    fund_max_(0), band_max_(0), t_first_(0), t_last_(-1), nprof_(0), ws_bytes_(0),
    d_fftwork_(0), d_wtab_(0), d_atab_(0), d_hits_(0), d_nhits_(0), hit_capacity_(0),
    samp_lo_(0), samp_stride_(1), nsamp_(0), d_samp_(0), d_samp_sorted_(0), d_sort_tmp_(0),
    sort_tmp_bytes_(0), last_mean_power_(0), last_scale_(0)
{
  if (cfg_.nharms < 2 || cfg_.nharms > COHSUM_MAX_HARMS)
    throw std::runtime_error("coherent harmonic sum: nharms must be between 2 and 64");
  if (cfg_.maxdecim < 1)
    throw std::runtime_error("coherent harmonic sum: maxdecim must be at least 1");
  if (!(cfg_.min_freq > 0) || !(cfg_.max_freq > cfg_.min_freq))
    throw std::runtime_error("coherent harmonic sum: need 0 < min_freq < max_freq");
  if (fft_size < 1024 || fft_size % 2)
    throw std::runtime_error("coherent harmonic sum: unsupported FFT size");
  if (namps_ > (int64_t) 1 << 30)
    throw std::runtime_error("coherent harmonic sum: FFT size too large for 32-bit bin indices");

  const std::vector<int> ks = decimation_set(cfg_.nharms, cfg_.maxdecim);
  if (ks.empty() || (int) ks.size() > COHSUM_MAX_RUNGS)
    throw std::runtime_error("coherent harmonic sum: no usable decimation rungs");
  for (int k : ks) {
    CoherentSumRung r;
    r.k = k;
    r.nharm = cfg_.nharms / k;
    r.nbins = 2 * r.nharm;
    r.widths = ladder_boxcar_widths(r.nbins, k, ks);
    if ((int) r.widths.size() > COHSUM_MAX_WIDTHS)
      throw std::runtime_error("coherent harmonic sum: boxcar bank too large");
    rungs_.push_back(r);
  }
  setup_band();
  if (t_last_ < t_first_)
    throw std::runtime_error("coherent harmonic sum: the requested band contains no trials");

  long nprof = std::max<long>(1024, std::min<long>(cfg_.blocksize, 1L << 20));
  if (free_bytes_budget > 0) {
    // Leave a margin for cuFFT's plan-internal allocations and anything else on the device.
    const double usable = 0.85 * (double) free_bytes_budget;
    while (nprof > 4096 && (double) allocate(nprof, true, 0) > usable) nprof /= 2;
    const size_t need = allocate(nprof, true, 0);
    if ((double) need > usable) {
      std::ostringstream s;
      s << "coherent harmonic sum: the workspace needs " << need / 1048576 << " MiB even at "
        << nprof << " trials per chunk, but only " << free_bytes_budget / 1048576
        << " MiB of device memory is free";
      throw std::runtime_error(s.str());
    }
  }
  ws_bytes_ = allocate(nprof, false, 0);
  nprof_ = nprof;
  setup_tables();
  norm_key_.assign(rungs_.size(), ~0ULL);
  norm_val_.assign(rungs_.size(), std::vector<float>());
}

CoherentHarmonicSum::~CoherentHarmonicSum()
{
  release();
}

// The trial grid is anchored at r = 0: trial t is the fundamental t/q bins.  Rung k reports
// k*t/q.  As base_grid_start and BandMask do, the grid reaches down to min_freq/kmax so that
// every rung covers the slow end, and each rung scores
//   [a0, a1]: fundamental at or above min_freq (and at most the highest fundamental), or
//   [b0, b1]: fundamental below min_freq but k times it inside [min_freq, fund_max],
// with the quarter-step slack the reference uses on both edges, and only while k*t/q is below
// Nyquist.  The highest fundamental is band_max/kmax so the deepest rung ends at band_max.
void CoherentHarmonicSum::setup_band()
{
  const int kmax = rungs_.back().k;
  const double f_nyq = 0.5 / tsamp_;
  band_max_ = std::min(cfg_.max_freq, f_nyq);
  fund_max_ = band_max_ / kmax;
  const double q = q_;
  const double rfloor = cfg_.min_freq * T_ - 0.25 / q;
  const double r_hi = fund_max_ * T_;
  const double rceil = r_hi + 0.25 / q;
  const int64_t t_grid_last = (int64_t) std::floor(q * r_hi);
  t_first_ = INT64_MAX;
  t_last_ = -1;
  for (auto& r : rungs_) {
    const int64_t tnyq = ((int64_t) q_ * namps_ - 1) / r.k;     // k*t < q*N/2
    r.a0 = std::max<int64_t>(1, (int64_t) std::ceil(q * rfloor));
    r.a1 = std::min(t_grid_last, tnyq);
    r.b0 = std::max<int64_t>(1, (int64_t) std::ceil(q * rfloor / r.k));
    r.b1 = std::min(std::min(t_grid_last, (int64_t) std::floor(q * rceil / r.k)), tnyq);
    if (r.a0 <= r.a1) { t_first_ = std::min(t_first_, r.a0); t_last_ = std::max(t_last_, r.a1); }
    if (r.b0 <= r.b1) { t_first_ = std::min(t_first_, r.b0); t_last_ = std::max(t_last_, r.b1); }
  }
  if (t_last_ < 0) { t_first_ = 0; return; }

  // A harmonic is available while its whole kernel window lies in bins [0, N/2): that is,
  // floor(h t / q) in [m/2 - 1, N/2 - 1 - m/2] (harmonic_fits).  Both edges are exact integer
  // functions of t, and a chunk must not straddle either, because the normalisation of a
  // chunk is computed from one set of available harmonics.
  std::vector<int64_t> b;
  for (int h = 1; h <= cfg_.nharms; h++) {
    const int64_t lo = ((int64_t) (m2_ - 1) * q_ + h - 1) / h;           // first t that fits
    const int64_t hi = (((int64_t) namps_ - m2_) * q_ - 1) / h;          // last t that fits
    if (lo > t_first_ && lo <= t_last_) b.push_back(lo);
    if (hi + 1 > t_first_ && hi + 1 <= t_last_) b.push_back(hi + 1);
  }
  std::sort(b.begin(), b.end());
  b.erase(std::unique(b.begin(), b.end()), b.end());
  boundaries_ = b;
}

bool CoherentHarmonicSum::harmonic_fits(int h, int64_t t) const
{
  const int64_t base = ((int64_t) h * t) / q_;
  return base >= m2_ - 1 && base <= namps_ - 1 - m2_;
}

void CoherentHarmonicSum::setup_tables()
{
  // Every entry is computed in double and rounded once to float, as build_direct_plans does.
  std::vector<float> w(q_ * kWtabStride, 0.0f);
  std::vector<float2> a(q_);
  for (int res = 0; res < q_; res++) {
    const double dr = (double) res / q_;
    if (res == 0) {
      // On a bin the kernel collapses to that bin: A -> 0 while 1/(dr - 0) -> inf, product 1.
      w[res * kWtabStride + (m2_ - 1)] = 1.0f;
      a[res] = make_float2(1.0f, 0.0f);
      continue;
    }
    for (int u = 0; u < COHSUM_TAPS; u++)
      w[res * kWtabStride + u] = (float) (1.0 / (dr - (double) (u - (m2_ - 1))));
    const double s = std::sin(M_PI * dr), c = std::cos(M_PI * dr);
    // conj(sin(pi dr) * exp(i pi dr) / pi)
    a[res] = make_float2((float) (s * c / M_PI), (float) (-s * s / M_PI));
  }
  cudaMemcpy(d_wtab_, w.data(), sizeof(float) * w.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_atab_, a.data(), sizeof(float2) * a.size(), cudaMemcpyHostToDevice);
  check_cuda("table upload");
}

// Size (dry_run) or allocate the workspace for nprof trials per chunk.  Returns bytes.
size_t CoherentHarmonicSum::allocate(long nprof, bool dry_run, size_t* fft_work_bytes)
{
  const size_t nr = rungs_.size();
  size_t bytes = 0;
  // transform plans: one per rung per batch size nprof, nprof/2, ... (>= kMinPlanBatch)
  std::vector<long> batches;
  for (long b = nprof; ; b = (b + 1) / 2) {
    batches.push_back(b);
    if (b <= kMinPlanBatch) break;
  }
  std::vector<std::vector<cufftHandle>> plans(nr);
  size_t work = 0;
  for (size_t r = 0; r < nr; r++) {
    for (long b : batches) {
      cufftHandle h;
      check_cufft(cufftCreate(&h), "create");
      check_cufft(cufftSetAutoAllocation(h, 0), "auto allocation");
      size_t ws = 0;
      check_cufft(cufftMakePlan1d(h, rungs_[r].nbins, CUFFT_C2R, (int) b, &ws), "make plan");
      work = std::max(work, ws);
      plans[r].push_back(h);
    }
  }
  if (fft_work_bytes) *fft_work_bytes = work;
  bytes += work;
  for (size_t r = 0; r < nr; r++) {
    bytes += sizeof(float2) * (size_t) (rungs_[r].nharm + 1) * nprof;
    bytes += sizeof(float) * (size_t) rungs_[r].nbins * nprof;
    if (cfg_.keep_stats) bytes += (sizeof(float) + sizeof(int)) * (size_t) nprof;
  }
  const size_t cap = (size_t) nprof * nr;
  bytes += sizeof(CohSumRawHit) * cap + sizeof(unsigned int);
  bytes += sizeof(float) * q_ * kWtabStride + sizeof(float2) * q_;

  // normalisation sample: bins above 1 Hz, at most kNormSamples of them at a fixed stride
  int64_t lo = std::max<int64_t>((int64_t) std::ceil(1.0 * T_), 16);
  int64_t count = namps_ - lo;
  if (count < 1024) { lo = namps_ / 2; count = namps_ - lo; }
  const int64_t stride = std::max<int64_t>(1, count / kNormSamples);
  const int nsamp = (int) std::min<int64_t>(count / stride, kNormSamples);
  size_t sort_bytes = 0;
  cub::DeviceRadixSort::SortKeys((void*) 0, sort_bytes, (float*) 0, (float*) 0, nsamp);
  bytes += 2 * sizeof(float) * nsamp + sort_bytes;

  if (dry_run) {
    for (auto& v : plans) for (cufftHandle h : v) cufftDestroy(h);
    return bytes;
  }

  plans_ = plans;
  plan_batch_ = batches;
  cudaMalloc(&d_fftwork_, std::max<size_t>(work, 16));
  check_cuda("allocating transform work area");
  for (auto& v : plans_) for (cufftHandle h : v) check_cufft(cufftSetWorkArea(h, d_fftwork_), "work area");
  d_stack_.assign(nr, 0); d_prof_.assign(nr, 0); d_stat_.assign(nr, 0); d_bestw_.assign(nr, 0);
  for (size_t r = 0; r < nr; r++) {
    cudaMalloc((void**) &d_stack_[r], sizeof(float2) * (size_t) (rungs_[r].nharm + 1) * nprof);
    cudaMalloc((void**) &d_prof_[r], sizeof(float) * (size_t) rungs_[r].nbins * nprof);
    if (cfg_.keep_stats) {
      cudaMalloc((void**) &d_stat_[r], sizeof(float) * nprof);
      cudaMalloc((void**) &d_bestw_[r], sizeof(int) * nprof);
    }
  }
  hit_capacity_ = cap;
  cudaMalloc(&d_hits_, sizeof(CohSumRawHit) * cap);
  cudaMalloc((void**) &d_nhits_, sizeof(unsigned int));
  cudaMalloc((void**) &d_wtab_, sizeof(float) * q_ * kWtabStride);
  cudaMalloc((void**) &d_atab_, sizeof(float2) * q_);
  samp_lo_ = lo; samp_stride_ = stride; nsamp_ = nsamp;
  cudaMalloc((void**) &d_samp_, sizeof(float) * nsamp);
  cudaMalloc((void**) &d_samp_sorted_, sizeof(float) * nsamp);
  sort_tmp_bytes_ = sort_bytes;
  cudaMalloc(&d_sort_tmp_, std::max<size_t>(sort_bytes, 16));
  check_cuda("allocating the workspace");
  return bytes;
}

void CoherentHarmonicSum::release()
{
  for (auto& v : plans_) for (cufftHandle h : v) cufftDestroy(h);
  plans_.clear();
  for (auto p : d_stack_) if (p) cudaFree(p);
  for (auto p : d_prof_) if (p) cudaFree(p);
  for (auto p : d_stat_) if (p) cudaFree(p);
  for (auto p : d_bestw_) if (p) cudaFree(p);
  d_stack_.clear(); d_prof_.clear(); d_stat_.clear(); d_bestw_.clear();
  if (d_fftwork_) cudaFree(d_fftwork_);
  if (d_hits_) cudaFree(d_hits_);
  if (d_nhits_) cudaFree(d_nhits_);
  if (d_wtab_) cudaFree(d_wtab_);
  if (d_atab_) cudaFree(d_atab_);
  if (d_samp_) cudaFree(d_samp_);
  if (d_samp_sorted_) cudaFree(d_samp_sorted_);
  if (d_sort_tmp_) cudaFree(d_sort_tmp_);
  d_fftwork_ = d_hits_ = d_sort_tmp_ = 0;
  d_nhits_ = 0; d_wtab_ = 0; d_atab_ = 0; d_samp_ = d_samp_sorted_ = 0;
}

// ---------------------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------------------

// The search assumes Fourier powers of mean 1 and inflates every statistic, silently, when
// that is wrong.  The spectrum reaching here has been dereddened, zapped, inverse
// transformed, resampled and transformed again without normalisation, so its scale is
// measured.  Noise powers are exponential, so median/ln 2 estimates the mean while being
// insensitive to a bright pulsar or RFI in the sample.  2^18 samples give ~0.3% scatter in
// the power, ~0.14% in the amplitude scale.
double CoherentHarmonicSum::measure_mean_power(const cufftComplex* d_spectrum)
{
  const int threads = 256;
  cohsum_gather_power_kernel<<<(nsamp_ + threads - 1) / threads, threads>>>(
      reinterpret_cast<const float2*>(d_spectrum), samp_lo_, samp_stride_, nsamp_, d_samp_);
  size_t tmp = sort_tmp_bytes_;
  cub::DeviceRadixSort::SortKeys(d_sort_tmp_, tmp, d_samp_, d_samp_sorted_, nsamp_);
  float mid[2];
  const int h = nsamp_ / 2;
  if (nsamp_ % 2) {
    cudaMemcpy(mid, d_samp_sorted_ + h, sizeof(float), cudaMemcpyDeviceToHost);
    mid[1] = mid[0];
  } else {
    cudaMemcpy(mid, d_samp_sorted_ + h - 1, 2 * sizeof(float), cudaMemcpyDeviceToHost);
  }
  check_cuda("normalisation");
  const double median = 0.5 * ((double) mid[0] + (double) mid[1]);
  return median / std::log(2.0);
}

// ---------------------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------------------

std::vector<double> CoherentHarmonicSum::boxcar_norm(int i, uint64_t active) const
{
  const CoherentSumRung& r = rungs_[i];
  std::vector<bool> filled(r.nharm);
  for (int j = 1; j <= r.nharm; j++) filled[j - 1] = (active >> (j * r.k - 1)) & 1ULL;
  std::vector<double> out;
  for (int w : r.widths) {
    const double v = boxcar_variance(r.nbins, w, filled);
    out.push_back(v > 0 ? 1.0 / std::sqrt(v) : 0.0);
  }
  return out;
}

void CoherentHarmonicSum::search_raw(const cufftComplex* d_spectrum, std::vector<CoherentSumHit>& raw,
                                     CoherentSumObserver* obs)
{
  float scale;
  if (cfg_.fixed_scale > 0) {
    last_mean_power_ = 1.0 / (cfg_.fixed_scale * cfg_.fixed_scale);
    scale = (float) cfg_.fixed_scale;
  } else {
    last_mean_power_ = measure_mean_power(d_spectrum);
    if (!(last_mean_power_ > 0))
      throw std::runtime_error("coherent harmonic sum: the spectrum has zero median power");
    scale = (float) (1.0 / std::sqrt(last_mean_power_));
  }
  last_scale_ = scale;

  const size_t first = raw.size();
  int64_t t = t_first_;
  size_t bi = 0;
  while (t <= t_last_) {
    while (bi < boundaries_.size() && boundaries_[bi] <= t) bi++;
    int64_t end = t_first_ + ((t - t_first_) / nprof_ + 1) * nprof_ - 1;
    if (bi < boundaries_.size()) end = std::min(end, boundaries_[bi] - 1);
    end = std::min(end, t_last_);
    bool needed = false;
    for (const auto& r : rungs_)
      needed = needed || (std::max(t, r.a0) <= std::min(end, r.a1)) || (std::max(t, r.b0) <= std::min(end, r.b1));
    if (needed) search_chunk(d_spectrum, scale, t, (int) (end - t + 1), raw, obs);
    t = end + 1;
  }
  std::sort(raw.begin() + first, raw.end(), [](const CoherentSumHit& x, const CoherentSumHit& y) {
    return x.t != y.t ? x.t < y.t : x.k < y.k;
  });
}

void CoherentHarmonicSum::search_chunk(const cufftComplex* d_spectrum, float scale, int64_t t0, int n,
                                       std::vector<CoherentSumHit>& raw, CoherentSumObserver* obs)
{
  // Which harmonics have their window inside the spectrum: the chunk boundaries make this
  // the same for every trial of the chunk, which the check below asserts.
  uint64_t active = 0, active_end = 0;
  for (int h = 1; h <= cfg_.nharms; h++) {
    if (harmonic_fits(h, t0)) active |= 1ULL << (h - 1);
    if (harmonic_fits(h, t0 + n - 1)) active_end |= 1ULL << (h - 1);
  }
  if (active != active_end)
    throw std::logic_error("coherent harmonic sum: a chunk straddles a change of available harmonics");

  CohSumInterpParams ip;
  std::memset(&ip, 0, sizeof(ip));
  ip.spec = reinterpret_cast<const float2*>(d_spectrum);
  ip.n = n;
  ip.q = q_;
  ip.nharms = cfg_.nharms;
  ip.scale = scale;
  ip.active = active;
  for (int h = 1; h <= cfg_.nharms; h++) {
    if (!((active >> (h - 1)) & 1ULL)) continue;
    const int64_t x = (int64_t) h * t0;
    ip.base0[h - 1] = (int) (x / q_ - (m2_ - 1));
    ip.res0[h - 1] = (int) (x % q_);
  }
  ip.nrungs = (int) rungs_.size();
  for (size_t r = 0; r < rungs_.size(); r++) {
    ip.k[r] = rungs_[r].k;
    ip.nharm[r] = rungs_[r].nharm;
    ip.stack[r] = d_stack_[r];
  }
  const int wwords = ((q_ * kWtabStride + 1) / 2) * 2;
  const size_t ishmem = sizeof(float) * wwords + sizeof(float2) * q_ +
                        sizeof(float2) * (size_t) (cfg_.nharms + 1) * (kInterpTile + 1);
  const int ntiles = (n + kInterpTile - 1) / kInterpTile;
  const int iblocks = std::min(ntiles, 2048);
  cohsum_interp_kernel<<<iblocks, dim3(kInterpTile, kInterpWarps), ishmem>>>(ip, d_wtab_, d_atab_);
  check_cuda("interpolation kernel");
  if (obs) { cudaDeviceSynchronize(); obs->on_stacks(*this, t0, n, active); }

  // Smallest plan whose batch covers the chunk; columns past n are stale and ignored.
  size_t pi = 0;
  while (pi + 1 < plan_batch_.size() && plan_batch_[pi + 1] >= n) pi++;
  for (size_t r = 0; r < rungs_.size(); r++)
    check_cufft(cufftExecC2R(plans_[r][pi], reinterpret_cast<cufftComplex*>(d_stack_[r]), d_prof_[r]),
                "profile transform");

  cudaMemsetAsync(d_nhits_, 0, sizeof(unsigned int));
  for (size_t r = 0; r < rungs_.size(); r++) {
    const CoherentSumRung& rg = rungs_[r];
    uint64_t key = 0;
    for (int j = 1; j <= rg.nharm; j++)
      if ((active >> (j * rg.k - 1)) & 1ULL) key |= 1ULL << (j - 1);
    if (norm_key_[r] != key) {
      const std::vector<double> nv = boxcar_norm((int) r, active);
      norm_val_[r].assign(nv.begin(), nv.end());
      norm_key_[r] = key;
    }
    CohSumBoxcarParams bp;
    std::memset(&bp, 0, sizeof(bp));
    bp.prof = d_prof_[r];
    bp.nbins = rg.nbins;
    bp.n = n;
    bp.t0 = t0;
    bp.nwidths = (int) rg.widths.size();
    for (size_t w = 0; w < rg.widths.size(); w++) {
      bp.widths[w] = rg.widths[w];
      bp.invsw[w] = norm_val_[r][w];
    }
    bp.wmax = rg.widths.back();
    bp.stride = rg.nbins + bp.wmax + 1;
    if (bp.stride % 2 == 0) bp.stride++;
    bp.a0 = rg.a0; bp.a1 = rg.a1; bp.b0 = rg.b0; bp.b1 = rg.b1;
    bp.thresh = cfg_.min_snr;
    bp.rung = (int) r;
    bp.stat = d_stat_[r];
    bp.bestw = d_bestw_[r];
    bp.hits = reinterpret_cast<CohSumRawHit*>(d_hits_);
    bp.nhits = d_nhits_;
    bp.cap = (unsigned int) hit_capacity_;
    const size_t bshmem = sizeof(float) * (size_t) kBoxcarBlock * bp.stride;
    cohsum_boxcar_kernel<<<(n + kBoxcarBlock - 1) / kBoxcarBlock, kBoxcarBlock, bshmem>>>(bp);
  }
  check_cuda("boxcar kernel");
  if (obs) { cudaDeviceSynchronize(); obs->on_stats(*this, t0, n, active); }

  unsigned int nh = 0;
  cudaMemcpy(&nh, d_nhits_, sizeof(unsigned int), cudaMemcpyDeviceToHost);
  check_cuda("hit count");
  if (nh > hit_capacity_)
    throw std::logic_error("coherent harmonic sum: hit list overflow");
  if (nh == 0) return;
  h_hits_.resize(sizeof(CohSumRawHit) * nh);
  cudaMemcpy(h_hits_.data(), d_hits_, sizeof(CohSumRawHit) * nh, cudaMemcpyDeviceToHost);
  check_cuda("hit download");
  const CohSumRawHit* hh = reinterpret_cast<const CohSumRawHit*>(h_hits_.data());
  for (unsigned int i = 0; i < nh; i++) {
    const CoherentSumRung& rg = rungs_[hh[i].rung];
    CoherentSumHit c;
    c.t = t0 + hh[i].i;
    c.k = rg.k;
    c.nharm = rg.nharm;
    c.nbins = rg.nbins;
    c.width = hh[i].width;
    c.snr = hh[i].snr;
    const int64_t kt = (int64_t) rg.k * c.t;
    c.r = (double) kt / q_;
    c.freq = (double) kt / ((double) q_ * T_);
    raw.push_back(c);
  }
}

// remove_duplicates (dr_tol = 1 bin) then remove_harmonics (numharm 16, tol 0.25 bin), ported
// from CoherentSearch.jl.  Both sorts are stable, as Julia's are.
std::vector<CoherentSumHit> CoherentHarmonicSum::sift(const std::vector<CoherentSumHit>& raw) const
{
  if (raw.empty()) return std::vector<CoherentSumHit>();
  const double dr_tol = 1.0;
  std::vector<size_t> order(raw.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return raw[a].r < raw[b].r; });
  std::vector<CoherentSumHit> dedup;
  CoherentSumHit best = raw[order[0]];
  double prev_r = best.r;
  for (size_t i = 1; i < order.size(); i++) {
    const CoherentSumHit& c = raw[order[i]];
    if (c.r - prev_r <= dr_tol) {
      if (c.snr > best.snr) best = c;
    } else {
      dedup.push_back(best);
      best = c;
    }
    prev_r = c.r;
  }
  dedup.push_back(best);
  std::stable_sort(dedup.begin(), dedup.end(), [](const CoherentSumHit& a, const CoherentSumHit& b) { return a.freq < b.freq; });

  const int numharm = 16;
  const double tol = 0.25;
  std::vector<size_t> ord2(dedup.size());
  std::iota(ord2.begin(), ord2.end(), 0);
  std::stable_sort(ord2.begin(), ord2.end(), [&](size_t a, size_t b) { return dedup[a].snr > dedup[b].snr; });
  std::vector<CoherentSumHit> kept;
  for (size_t idx : ord2) {
    const CoherentSumHit& c = dedup[idx];
    bool related = false;
    for (const auto& k : kept)
      if (harmonically_related(c.r, k.r, numharm, tol)) { related = true; break; }
    if (!related) kept.push_back(c);
  }
  std::stable_sort(kept.begin(), kept.end(), [](const CoherentSumHit& a, const CoherentSumHit& b) { return a.freq < b.freq; });
  return kept;
}

long CoherentHarmonicSum::blocksize_from_environment()
{
  static const long value = []() -> long {
    const char* s = std::getenv("PEASOUP_COHSUM_BLOCKSIZE");
    if (s == 0 || *s == 0) return COHSUM_DEFAULT_BLOCKSIZE;
    char* end = 0;
    const long v = std::strtol(s, &end, 10);
    if (*end != 0 || v < 1024 || v > (1L << 20))
      throw std::runtime_error("PEASOUP_COHSUM_BLOCKSIZE must be an integer between 1024 and 1048576");
    return v;
  }();
  return value;
}

void CoherentHarmonicSum::write_hits(const std::string& path, const std::vector<CoherentSumHit>& hits)
{
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) throw std::runtime_error("coherent harmonic sum: cannot write " + path);
  std::fprintf(f, "# t k nharm nbins width snr r_bins freq_hz\n");
  for (const auto& h : hits)
    std::fprintf(f, "%lld %d %d %d %d %.9g %.17g %.17g\n", (long long) h.t, h.k, h.nharm, h.nbins,
                 h.width, (double) h.snr, h.r, h.freq);
  if (std::fclose(f) != 0) throw std::runtime_error("coherent harmonic sum: cannot write " + path);
}

// ---------------------------------------------------------------------------------------
// PRESTO dump, for comparison with CoherentSearch.jl
// ---------------------------------------------------------------------------------------

void CoherentHarmonicSum::dump_presto(const cufftComplex* d_spectrum, double scale, const std::string& stem,
                                      double dm, const std::string& note) const
{
  std::vector<float2> h((size_t) namps_ + 1);
  cudaMemcpy(h.data(), d_spectrum, sizeof(float2) * h.size(), cudaMemcpyDeviceToHost);
  check_cuda("spectrum download for dump");
  const float s = (float) scale;
  for (auto& v : h) { v.x *= s; v.y *= s; }
  // PRESTO packs the (real) Nyquist term into the imaginary part of the DC bin.
  h[0].y = h[namps_].x;
  std::ofstream f((stem + ".fft").c_str(), std::ios::binary);
  f.write(reinterpret_cast<const char*>(h.data()), sizeof(float2) * (size_t) namps_);
  if (!f) throw std::runtime_error("coherent harmonic sum: cannot write " + stem + ".fft");
  f.close();
  std::ofstream inf((stem + ".inf").c_str());
  char buf[256];
  const std::string base = stem.substr(stem.find_last_of('/') == std::string::npos ? 0 : stem.find_last_of('/') + 1);
  inf << " Data file name without suffix          =  " << base << "\n";
  inf << " Telescope used                         =  Unknown\n";
  inf << " Instrument used                        =  Unknown\n";
  inf << " Object being observed                  =  Unknown\n";
  inf << " J2000 Right Ascension (hh:mm:ss.ssss)  =  00:00:00.0000\n";
  inf << " J2000 Declination     (dd:mm:ss.ssss)  =  00:00:00.0000\n";
  inf << " Data observed by                       =  Unknown\n";
  inf << " Epoch of observation (MJD)             =  0.0\n";
  inf << " Barycentered?           (1=yes, 0=no)  =  0\n";
  snprintf(buf, sizeof(buf), "%zu", N_);
  inf << " Number of bins in the time series      =  " << buf << "\n";
  snprintf(buf, sizeof(buf), "%.17g", tsamp_);
  inf << " Width of each time series bin (sec)    =  " << buf << "\n";
  inf << " Any breaks in the data? (1 yes, 0 no)  =  0\n";
  inf << " Type of observation (EM band)          =  Radio\n";
  snprintf(buf, sizeof(buf), "%.6f", dm);
  inf << " Dispersion measure (cm-3 pc)           =  " << buf << "\n";
  inf << " Any additional notes:\n    " << note << "\n";
  if (!inf) throw std::runtime_error("coherent harmonic sum: cannot write " + stem + ".inf");
}
