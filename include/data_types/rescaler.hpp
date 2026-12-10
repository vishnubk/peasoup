/*
  rescaler.hpp  (feat/psrfits-input)

  ChannelRescaler: float samples -> 8-bit for dedisp, with digifil's mapping
    out = clamp((int)(z*127.5/6 + 127.5 + 0.5), 0, 255),  z = (x - mean_c) / sigma_c
  (digifil's Rescale + 8-bit digitiser: 6 sigma spans half the range).
  Statistics per channel are the mean and population sigma (sigma 0 -> 1), in double, from either
    - constant mode (interval_nsamps == 0): samples [0, min(stats_nsamps, total)) — like digifil -c, measured once;
    - interval mode: interval k = [k*I, min((k+1)*I, total)) uses its own statistics — like digifil -I.
  Statistics are fetched through `fetch` (the joined, downsampled float stream), computed once per interval and
  cached, so re-reading any span gives identical bytes whatever order or chunking is used.
*/
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

class ChannelRescaler {
 public:
  using Fetch = std::function<void(uint64_t start, uint64_t n, float* out)>;  // out: n*nchans floats

  ChannelRescaler(unsigned nchans, uint64_t total_nsamps, uint64_t stats_nsamps, uint64_t interval_nsamps, Fetch fetch)
      : nchans_(nchans), total_(total_nsamps), stats_nsamps_(stats_nsamps), interval_(interval_nsamps),
        fetch_(std::move(fetch)) {}

  // in/out: n*nchans, samples [start, start+n) of the stream.
  void quantise(uint64_t start, uint64_t n, const float* in, uint8_t* out) {
    uint64_t s = start;
    while (s < start + n) {
      const uint64_t k = interval_ ? s / interval_ : 0;
      const uint64_t end = interval_ ? std::min(start + n, (k + 1) * interval_) : start + n;
      const Stats& st = stats(k);
      for (; s < end; ++s) {
        const float* x = in + (s - start) * nchans_;
        uint8_t* o = out + (s - start) * nchans_;
        for (unsigned c = 0; c < nchans_; ++c) o[c] = digitise((float)(((double)x[c] - st.mean[c]) / st.sigma[c]));
      }
    }
  }

  static uint8_t digitise(float z) {
    if (!(z == z)) return 128;                       // NaN -> the mean
    if (z > 100.0f) return 255;                      // keep the int conversion defined
    if (z < -100.0f) return 0;
    const int v = (int)(z * 127.5f / 6 + 127.5f + 0.5f);
    return (uint8_t)std::min(255, std::max(0, v));
  }

  uint64_t interval_nsamps() const { return interval_; }
  uint64_t stats_nsamps() const { return stats_nsamps_; }

 private:
  struct Stats {
    std::vector<double> mean, sigma;
  };

  const Stats& stats(uint64_t k) {
    auto it = cache_.find(k);
    if (it != cache_.end()) return it->second;
    uint64_t a = 0, b = 0;
    if (interval_ == 0) {
      b = std::min(stats_nsamps_, total_);
    } else {
      a = k * interval_;
      b = std::min((k + 1) * interval_, total_);
    }
    Stats st;
    st.mean.assign(nchans_, 0.0);
    st.sigma.assign(nchans_, 1.0);
    if (b > a) {
      // two passes (mean, then squared deviations), summed in sample order, in double. NaN/Inf samples are left
      // out, so one bad value does not turn the whole channel into a constant.
      std::vector<double> sum(nchans_, 0.0), ss(nchans_, 0.0);
      std::vector<uint64_t> count(nchans_, 0);
      for_each_chunk(a, b, [&](const float* x, uint64_t n) {
        for (uint64_t s = 0; s < n; ++s)
          for (unsigned c = 0; c < nchans_; ++c) {
            const float v = x[s * nchans_ + c];
            if (std::isfinite(v)) { sum[c] += v; ++count[c]; }
          }
      });
      for (unsigned c = 0; c < nchans_; ++c) st.mean[c] = count[c] ? sum[c] / count[c] : 0.0;
      for_each_chunk(a, b, [&](const float* x, uint64_t n) {
        for (uint64_t s = 0; s < n; ++s)
          for (unsigned c = 0; c < nchans_; ++c) {
            const float v = x[s * nchans_ + c];
            if (!std::isfinite(v)) continue;
            const double d = v - st.mean[c];
            ss[c] += d * d;
          }
      });
      for (unsigned c = 0; c < nchans_; ++c) {
        const double sigma = count[c] ? std::sqrt(ss[c] / count[c]) : 0.0;
        st.sigma[c] = (sigma > 0 && std::isfinite(sigma)) ? sigma : 1.0;
      }
    }
    return cache_.emplace(k, std::move(st)).first->second;
  }

  template <typename F> void for_each_chunk(uint64_t a, uint64_t b, F f) {
    const uint64_t chunk = std::max<uint64_t>(1, (uint64_t(1) << 24) / std::max(1u, nchans_));  // <= 64 MB
    std::vector<float> buf;
    for (uint64_t s = a; s < b; s += chunk) {
      const uint64_t n = std::min(chunk, b - s);
      buf.resize(n * nchans_);
      fetch_(s, n, buf.data());
      f(buf.data(), n);
    }
  }

  unsigned nchans_;
  uint64_t total_, stats_nsamps_, interval_;
  Fetch fetch_;
  std::map<uint64_t, Stats> cache_;
};
