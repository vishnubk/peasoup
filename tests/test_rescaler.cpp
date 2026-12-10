// Task 4: ChannelRescaler, float -> 8-bit with the digifil mapping, constant or per-interval statistics.
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "data_types/rescaler.hpp"
#include "test_util.hpp"

static const unsigned NCH = 5;

// Synthetic stream: channel c = c + (c+1)*pattern(s); channel 3 is constant (sigma 0).
static float value(uint64_t s, unsigned c, double step_every = 0) {
  const double pattern = std::sin(0.37 * s) * 3.0 + std::cos(0.011 * s * s) * 1.5;
  double v = c + (c + 1) * pattern;
  if (c == 3) v = 42.0;
  if (step_every > 0) v += 25.0 * std::floor(s / step_every);
  return (float)v;
}

static ChannelRescaler::Fetch fetcher(double step_every = 0) {
  return [step_every](uint64_t start, uint64_t n, float* out) {
    for (uint64_t s = 0; s < n; ++s)
      for (unsigned c = 0; c < NCH; ++c) out[s * NCH + c] = value(start + s, c, step_every);
  };
}

static std::vector<float> data(uint64_t total, double step_every = 0) {
  std::vector<float> d(total * NCH);
  fetcher(step_every)(0, total, d.data());
  return d;
}

// Double-precision reference: mean and population sigma over [a, b).
static void ref_stats(const std::vector<float>& d, uint64_t a, uint64_t b, unsigned c, double& mean, double& sigma) {
  double sum = 0;
  for (uint64_t s = a; s < b; ++s) sum += d[s * NCH + c];
  mean = sum / (b - a);
  double ss = 0;
  for (uint64_t s = a; s < b; ++s) ss += (d[s * NCH + c] - mean) * (d[s * NCH + c] - mean);
  sigma = std::sqrt(ss / (b - a));
  if (sigma == 0) sigma = 1;
}

static std::vector<uint8_t> quantise_in_chunks(ChannelRescaler& r, const std::vector<float>& d, uint64_t total,
                                               std::vector<uint64_t> cuts) {
  std::vector<uint8_t> out(total * NCH, 0);
  cuts.insert(cuts.begin(), 0);
  cuts.push_back(total);
  for (size_t k = 0; k + 1 < cuts.size(); ++k)
    r.quantise(cuts[k], cuts[k + 1] - cuts[k], d.data() + cuts[k] * NCH, out.data() + cuts[k] * NCH);
  return out;
}

int main() {
  // digifil's 8-bit mapping: z*127.5/6 + 127.5, rounded, clipped to 0..255
  CHECK_EQ(ChannelRescaler::digitise(0.0f), (uint8_t)128);
  CHECK_EQ(ChannelRescaler::digitise(6.0f), (uint8_t)255);
  CHECK_EQ(ChannelRescaler::digitise(-7.0f), (uint8_t)0);
  CHECK_EQ(ChannelRescaler::digitise(1.0f), (uint8_t)149);
  CHECK_EQ(ChannelRescaler::digitise(1e30f), (uint8_t)255);   // no int overflow
  CHECK_EQ(ChannelRescaler::digitise(-1e30f), (uint8_t)0);
  CHECK_EQ(ChannelRescaler::digitise(std::numeric_limits<float>::quiet_NaN()), (uint8_t)128);

  const uint64_t T = 1000, STATS = 300, INTERVAL = 250;
  const std::vector<float> d = data(T);

  {  // constant mode: statistics from [0, STATS), applied everywhere
    ChannelRescaler r(NCH, T, STATS, 0, fetcher());
    std::vector<uint8_t> out = quantise_in_chunks(r, d, T, {});
    int bad = 0;
    for (unsigned c = 0; c < NCH; ++c) {
      double mean, sigma;
      ref_stats(d, 0, STATS, c, mean, sigma);
      for (uint64_t s = 0; s < T; ++s)
        if (out[s * NCH + c] != ChannelRescaler::digitise((float)((d[s * NCH + c] - mean) / sigma))) ++bad;
    }
    CHECK_EQ(bad, 0);
    for (uint64_t s = 0; s < T; ++s) CHECK_EQ(out[s * NCH + 3], (uint8_t)128);  // sigma 0 -> 1, x == mean
  }
  {  // stats window longer than the data: uses all of it
    ChannelRescaler r(NCH, 100, 1000000, 0, fetcher());
    std::vector<uint8_t> out = quantise_in_chunks(r, d, 100, {});
    double mean, sigma;
    ref_stats(d, 0, 100, 0, mean, sigma);
    CHECK_EQ(out[7 * NCH + 0], ChannelRescaler::digitise((float)((d[7 * NCH + 0] - mean) / sigma)));
  }
  {  // interval mode: the mean steps by 25 every INTERVAL samples; each interval is centred on its own mean
    const std::vector<float> ds = data(T, INTERVAL);
    ChannelRescaler r(NCH, T, STATS, INTERVAL, fetcher(INTERVAL));
    std::vector<uint8_t> out = quantise_in_chunks(r, ds, T, {});
    for (uint64_t k = 0; k * INTERVAL < T; ++k) {
      double avg = 0;
      for (uint64_t s = k * INTERVAL; s < std::min(T, (k + 1) * INTERVAL); ++s) avg += out[s * NCH + 0];
      avg /= std::min(T, (k + 1) * INTERVAL) - k * INTERVAL;
      CHECK(avg > 126.5 && avg < 129.5);
      double mean, sigma;  // and exactly the per-interval reference
      ref_stats(ds, k * INTERVAL, std::min(T, (k + 1) * INTERVAL), 2, mean, sigma);
      const uint64_t s = k * INTERVAL + 17;
      CHECK_EQ(out[s * NCH + 2], ChannelRescaler::digitise((float)((ds[s * NCH + 2] - mean) / sigma)));
    }
  }
  {  // determinism: one call == any split into chunks, both modes (re-reads must give identical bytes)
    std::mt19937_64 rng(7);
    for (uint64_t interval : {(uint64_t)0, INTERVAL}) {
      ChannelRescaler whole(NCH, T, STATS, interval, fetcher());
      std::vector<uint8_t> ref = quantise_in_chunks(whole, d, T, {});
      for (int trial = 0; trial < 3; ++trial) {
        uint64_t a = 1 + rng() % (T - 2), b = 1 + rng() % (T - 2);
        if (a > b) std::swap(a, b);
        if (a == b) ++b;
        ChannelRescaler chunked(NCH, T, STATS, interval, fetcher());
        CHECK(quantise_in_chunks(chunked, d, T, {a, b}) == ref);
        ChannelRescaler chunked2(NCH, T, STATS, interval, fetcher());
        // later chunk first, then the earlier ones: order of first use must not matter
        std::vector<uint8_t> out(T * NCH, 0);
        chunked2.quantise(b, T - b, d.data() + b * NCH, out.data() + b * NCH);
        chunked2.quantise(0, a, d.data(), out.data());
        chunked2.quantise(a, b - a, d.data() + a * NCH, out.data() + a * NCH);
        CHECK(out == ref);
      }
    }
  }
  {  // a NaN or Inf in the statistics window is left out of the mean and sigma, not spread over the channel
    const uint64_t total = 400;
    std::vector<float> d = data(total);
    d[17 * NCH + 0] = std::numeric_limits<float>::quiet_NaN();
    d[30 * NCH + 1] = std::numeric_limits<float>::infinity();
    ChannelRescaler r(NCH, total, total, 0, [&](uint64_t start, uint64_t n, float* out) {
      std::copy(d.begin() + start * NCH, d.begin() + (start + n) * NCH, out);
    });
    std::vector<uint8_t> out(total * NCH);
    r.quantise(0, total, d.data(), out.data());
    for (unsigned c : {0u, 1u}) {
      std::vector<float> finite;
      for (uint64_t s = 0; s < total; ++s)
        if (std::isfinite(d[s * NCH + c])) finite.push_back(d[s * NCH + c]);
      double m = 0, ss = 0;
      for (float v : finite) m += v;
      m /= finite.size();
      for (float v : finite) ss += (v - m) * (v - m);
      const double sd = std::sqrt(ss / finite.size());
      const uint64_t s = 5;  // any finite sample: digitised with the finite-only statistics
      CHECK_EQ(out[s * NCH + c], ChannelRescaler::digitise((float)((d[s * NCH + c] - m) / sd)));
    }
    CHECK_EQ(out[17 * NCH + 0], (uint8_t)128);  // the NaN itself -> the mean
  }
  return test_main_result();
}
