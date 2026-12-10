/*
  multifile.hpp  (feat/psrfits-input)

  MultiFileFilterbank: several SIGPROC or PSRFITS files joined in time and handed to the dedisperser as one
  Filterbank. Conventions:
    - files are sorted by start time and must be contiguous to within 0.9 samples (dspsr's rule); --cont joins
      them in the order given with no time check (dspsr -cont, PulsarX --cont);
    - nchans, nbits, npol, tsamp, fch1/foff and format must match whatever --cont says;
    - --downsamp N sums N consecutive samples of the joined stream (trailing samples dropped);
    - integer path (SIGPROC 1-16 bit, not --requantise): raw bytes when N = 1, else exact sums in the smallest of
      8/16/32 bits that holds N*(2^nbits - 1);
    - float path (PSRFITS, 32-bit, --requantise): floats summed, then ChannelRescaler to 8 bits (statistics from
      the first 10 s, or per --rescale_interval).
  Sample numbers (load_gulp, start_sample, nsamples) count OUTPUT (downsampled) samples.
*/
#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data_types/filterbank.hpp"
#include "data_types/open_source.hpp"
#include "data_types/rescaler.hpp"

struct MultiFileOptions {
  bool cont = false;
  unsigned downsamp = 1;
  PsrfitsOptions psrfits;
  double rescale_interval_s = 0;  // 0 = constant statistics from the first 10 s
  bool requantise = false;        // force the float -> 8-bit path for SIGPROC 1-16 bit
};

inline const char* input_format_name(InputFormat f) { return f == InputFormat::Psrfits ? "PSRFITS" : "SIGPROC"; }

// The stock SigprocFilterbank (and so the stock results, byte for byte) only for one SIGPROC file of 1-16 bits stored
// high to low frequency, with no reader options. Everything else goes to MultiFileFilterbank: 32-bit (dedisp would read
// it as unsigned ints) and foff > 0 (reversed on reading, so channel 0, and killfile line 1, is always the highest
// frequency, whatever the input).
inline bool use_stock_reader(size_t nfiles, unsigned downsamp, bool requantise, InputFormat format, int nbits,
                             double foff) {
  return nfiles == 1 && downsamp == 1 && !requantise && format == InputFormat::Sigproc && nbits != 32 && foff < 0;
}

// An option that would do nothing for this input is an error naming the flag, rather than silently ignored.
// Returns "" when every given option applies. float_path: the data are rescaled to 8 bits (PSRFITS, 32-bit SIGPROC,
// SIGPROC stored low to high, or --requantise).
inline std::string inapplicable_input_option(const MultiFileOptions& o, size_t nfiles, InputFormat format,
                                             bool float_path) {
  if (format != InputFormat::Psrfits) {
    if (!o.psrfits.scales) return "-noscales only applies to PSRFITS input (DAT_SCL); remove it";
    if (!o.psrfits.offsets) return "-nooffsets only applies to PSRFITS input (DAT_OFFS); remove it";
    if (!o.psrfits.weights) return "-noweights only applies to PSRFITS input (DAT_WTS); remove it";
  }
  if (o.rescale_interval_s > 0 && !float_path)
    return "--rescale_interval only applies when the data are rescaled to 8 bits (PSRFITS or 32-bit input); "
           "remove it, or add --requantise to rescale this input too";
  if (o.cont && nfiles < 2) return "--cont only applies when joining several input files; remove it";
  return "";
}

// What peasoup prints when -k is given: which killfile line is which frequency, and, if any input stored its channels
// low to high (MeerKAT PSRFITS, SIGPROC with foff > 0), that a killfile in that file's own channel numbers must be
// reversed first.
// "" when every input path can be opened; otherwise names the first that cannot. With several paths, also says why a
// stray word ended up in the list: TCLAP gives every word after -i that is not an option to the input list.
inline std::string missing_input_message(const std::vector<std::string>& paths) {
  for (const auto& p : paths) {
    if (std::ifstream(p, std::ios::binary)) continue;
    std::string msg = "input file " + p + " does not exist or cannot be read";
    const size_t dot = p.rfind('.');
    const bool looks_like_a_path = p.find('/') != std::string::npos ||  // a directory, or an extension with a letter
        (dot != std::string::npos && std::any_of(p.begin() + dot, p.end(), [](char c) { return std::isalpha((unsigned char)c); }));
    if (paths.size() > 1 && !looks_like_a_path)
      msg += " (every word after -i that is not an option is read as an input file: is " + p + " a stray word, "
             "e.g. a value given to an option that takes none?)";
    return msg;
  }
  return std::string();
}

inline std::string killfile_order_note(double fch1, double foff, unsigned nchans,
                                       const std::vector<std::string>& reversed_paths) {
  std::ostringstream s;
  s << std::fixed << std::setprecision(3);
  s << "killfile: line 1 is the highest frequency, " << fch1 << " MHz; line " << nchans << " is the lowest, "
    << fch1 + (nchans - 1) * foff << " MHz (peasoup counts channels from the top of the band, as digifil and filtool"
    << " filterbanks do)\n";
  if (!reversed_paths.empty()) {
    s << "killfile: NOTE " << reversed_paths.size() << " input file(s) store channels from low to high frequency and"
      << " were reversed on reading, e.g. " << reversed_paths[0] << "\n"
      << "killfile:   a killfile written in those files' own channel numbers (e.g. channels picked on the PSRFITS"
      << " file in psrchive) would zap the mirror-image channels: reverse it first, e.g. tac old.txt > new.txt\n";
  }
  return s.str();
}

class MultiFileFilterbank : public Filterbank {
 public:
  MultiFileFilterbank(const std::vector<std::string>& paths, const MultiFileOptions& opts, std::size_t start_sample,
                      std::size_t nsamples)
      : MultiFileFilterbank(open_all(paths, opts), opts, start_sample, nsamples) {}

  // Takes already-opened sources (used by the path constructor, and by tests with stub sources).
  MultiFileFilterbank(std::vector<std::unique_ptr<InputSource>> sources, const MultiFileOptions& opts,
                      std::size_t segment_start_sample, std::size_t segment_nsamples)
      : opts_(opts) {
    if (sources.empty()) throw std::runtime_error("no input files given");
    if (opts_.downsamp < 1) throw std::runtime_error("--downsamp must be at least 1");
    for (auto& s : sources)
      if (s->info().nsamples == 0)
        throw std::runtime_error(s->info().path +
                                 " holds no data samples (header only, or truncated): remove it from the input list");
    for (size_t k = 1; k < sources.size(); ++k)
      if (sources[k]->info().format != sources[0]->info().format)
        throw std::runtime_error("all inputs must be the same format: " + sources[0]->info().path + " is " +
                                 input_format_name(sources[0]->info().format) + " but " + sources[k]->info().path +
                                 " is " + input_format_name(sources[k]->info().format));

    // order: by start time (dspsr sorts), or as given with --cont
    std::vector<size_t> order(sources.size());
    std::iota(order.begin(), order.end(), 0);
    if (!opts_.cont)
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return sources[a]->info().tstart_mjd < sources[b]->info().tstart_mjd;
      });
    for (size_t k : order) sources_.push_back(std::move(sources[k]));
    for (auto& s : sources_) ordered_paths_.push_back(s->info().path);

    check_layout();
    if (!opts_.cont) check_contiguous();

    const SourceInfo& first = sources_[0]->info();
    offsets_.push_back(0);
    for (auto& s : sources_) offsets_.push_back(offsets_.back() + s->info().nsamples);
    in_total_ = offsets_.back();
    const uint64_t N = opts_.downsamp;
    out_total_ = in_total_ / N;
    if (out_total_ == 0)
      throw std::runtime_error("--downsamp " + std::to_string(N) + " is more than the " + std::to_string(in_total_) +
                               " samples in the input");
    if (out_total_ > (uint64_t)INT_MAX)
      throw std::runtime_error("the joined input has " + std::to_string(out_total_) + " samples" +
                               (N > 1 ? " after downsampling by " + std::to_string(N) : std::string()) +
                               ", more than 2147483647 (the SIGPROC header's int nsamples): use --downsamp to reduce it");

    integer_ = !opts_.requantise;
    for (auto& s : sources_)
      if (s->info().format != InputFormat::Sigproc || !s->supports_raw()) integer_ = false;
    if (integer_) {
      const uint64_t max_sum = N * ((uint64_t(1) << first.nbits) - 1);
      out_nbits_ = N == 1 ? (unsigned)first.nbits : max_sum <= 255 ? 8u : max_sum <= 65535 ? 16u : 32u;
    } else {
      out_nbits_ = 8;
    }
    if ((uint64_t)first.nchans * out_nbits_ % 8 != 0) throw std::runtime_error("nchans*nbits must be a multiple of 8");

    tsamp_out_ = first.tsamp * N;
    tstart_ = first.tstart_mjd;
    this->total_nsamps = (unsigned int)out_total_;
    this->nchans = first.nchans;
    this->nbits = (unsigned char)out_nbits_;
    this->fch1 = (float)first.fch1;
    this->foff = (float)first.foff;
    this->tsamp = (float)tsamp_out_;

    if (!integer_) {
      const uint64_t stats = (uint64_t)std::llround(10.0 / tsamp_out_);
      const uint64_t interval = (uint64_t)std::llround(opts_.rescale_interval_s / tsamp_out_);
      rescaler_.reset(new ChannelRescaler(first.nchans, out_total_, std::max<uint64_t>(1, stats), interval,
                                          [this](uint64_t s, uint64_t n, float* out) { read_out_float(s, n, out); }));
    }

    // segment, as SigprocFilterbank does it (in output samples)
    this->start_sample = segment_start_sample;
    if (segment_start_sample > out_total_) throw std::runtime_error("Invalid start sample provided.");
    if (segment_nsamples == 0 || segment_start_sample + segment_nsamples > out_total_) {
      if (segment_nsamples != 0)
        std::cerr << "Warning: Requested segment exceeds total samples available in the input. "
                  << "Adjusting to last available sample.\n";
      this->end_sample = out_total_;
    } else {
      this->end_sample = segment_start_sample + segment_nsamples;
    }
    this->effective_nsamps = this->end_sample - this->start_sample;
    printf("Segment start sample: %lu, Segment end sample: %lu\n", this->start_sample, this->end_sample);
    set_data(data_.data());
  }

  MultiFileFilterbank(const MultiFileFilterbank&) = delete;
  MultiFileFilterbank& operator=(const MultiFileFilterbank&) = delete;

  // Output samples [start, start+n) packed for dedisp; returns the number loaded (0 past the end).
  std::size_t load_gulp(std::size_t start, std::size_t n) override {
    if (start >= out_total_) return 0;
    n = (std::size_t)std::min<uint64_t>(n, out_total_ - start);
    const unsigned nch = this->nchans;
    const uint64_t bps = (uint64_t)nch * out_nbits_ / 8;
    data_.resize(n * bps);
    const uint64_t N = opts_.downsamp;
    if (integer_ && N == 1) {
      read_in_raw(start, n, data_.data());
    } else if (integer_) {
      const uint64_t chunk = std::max<uint64_t>(1, (uint64_t(1) << 22) / ((uint64_t)nch * N));
      std::vector<float> in;
      for (uint64_t s = 0; s < n; s += chunk) {
        const uint64_t k = std::min<uint64_t>(chunk, n - s);
        in.resize(k * N * nch);
        read_in_float((start + s) * N, k * N, in.data());
        for (uint64_t t = 0; t < k; ++t)
          for (unsigned c = 0; c < nch; ++c) {
            uint32_t sum = 0;
            for (uint64_t j = 0; j < N; ++j) sum += (uint32_t)std::lrint(in[(t * N + j) * nch + c]);
            const uint64_t idx = (s + t) * nch + c;
            if (out_nbits_ == 8) data_[idx] = (uint8_t)sum;
            else if (out_nbits_ == 16) { const uint16_t v = (uint16_t)sum; std::memcpy(&data_[idx * 2], &v, 2); }
            else std::memcpy(&data_[idx * 4], &sum, 4);
          }
      }
    } else {
      const uint64_t chunk = std::max<uint64_t>(1, (uint64_t(1) << 22) / nch);
      std::vector<float> f;
      for (uint64_t s = 0; s < n; s += chunk) {
        const uint64_t k = std::min<uint64_t>(chunk, n - s);
        f.resize(k * nch);
        read_out_float(start + s, k, f.data());
        rescaler_->quantise(start + s, k, f.data(), data_.data() + s * nch);
      }
    }
    set_data(data_.data());
    return n;
  }

  // The joined, downsampled header; rawdatafile = the first file in joined order.
  SigprocHeader get_header() const {
    const SourceInfo& f = sources_[0]->info();
    SigprocHeader h;
    if (f.format == InputFormat::Sigproc) h = f.sigproc;
    h.source_name = f.source_name;
    h.rawdatafile = ordered_paths_[0];
    h.src_raj = f.src_raj;
    h.src_dej = f.src_dej;
    h.telescope_id = f.telescope_id;
    h.data_type = 1;
    h.tstart = tstart_;
    h.tsamp = tsamp_out_;
    h.fch1 = f.fch1;
    h.foff = f.foff;
    h.nchans = (int)f.nchans;
    h.nbits = (int)out_nbits_;
    h.nifs = 1;
    h.nsamples = (int)out_total_;
    return h;
  }

  const std::vector<std::string>& ordered_paths() const { return ordered_paths_; }
  // Inputs whose channels were stored low to high and reversed on reading (in time order).
  std::vector<std::string> reversed_paths() const {
    std::vector<std::string> r;
    for (const auto& s : sources_)
      if (s->info().reversed) r.push_back(s->info().path);
    return r;
  }
  InputFormat input_format() const { return sources_[0]->info().format; }
  double chan_dm() const { return sources_[0]->info().chan_dm; }
  unsigned out_nbits() const { return out_nbits_; }
  const MultiFileOptions& options() const { return opts_; }
  bool float_path() const { return !integer_; }
  // Input samples at the end that do not fill a whole --downsamp output sample, and are left out.
  uint64_t dropped_input_samples() const { return in_total_ - out_total_ * opts_.downsamp; }

  // Same formulas as SigprocFilterbank, with the joined start time and the output sampling time.
  double get_segment_pepoch_accel_search() override {
    const double start_time = this->start_sample * tsamp_out_ / 86400.0;
    const double end_time = this->size * tsamp_out_ / 86400.0;
    return tstart_ + start_time + 0.5 * end_time;
  }
  double get_segment_pepoch_template_bank() override { return tstart_ + this->start_sample * tsamp_out_ / 86400.0; }

 private:
  static std::vector<std::unique_ptr<InputSource>> open_all(const std::vector<std::string>& paths,
                                                            const MultiFileOptions& opts) {
    if (paths.empty()) throw std::runtime_error("no input files given");
    // sniff every file first, so mixing formats gives one clear message
    const InputFormat f0 = sniff_format(paths[0]);
    for (size_t k = 1; k < paths.size(); ++k) {
      const InputFormat fk = sniff_format(paths[k]);
      if (fk != f0)
        throw std::runtime_error("all inputs must be the same format: " + paths[0] + " is " + input_format_name(f0) +
                                 " but " + paths[k] + " is " + input_format_name(fk));
    }
    std::vector<std::unique_ptr<InputSource>> out;
    for (const auto& p : paths) out.push_back(open_source(p, opts.psrfits));
    return out;
  }

  std::string describe(size_t k) const {
    return "file " + std::to_string(k + 1) + " (" + ordered_paths_[k] + ")";
  }

  void check_layout() const {
    const SourceInfo& a = sources_[0]->info();
    for (size_t k = 1; k < sources_.size(); ++k) {
      const SourceInfo& b = sources_[k]->info();
      auto bad = [&](const std::string& what, const std::string& vb, const std::string& va) {
        throw std::runtime_error(describe(k) + " has " + what + " " + vb + " but " + describe(0) + " has " + va +
                                 ": all input files must have the same nchans, nbits, npol, tsamp, fch1 and foff");
      };
      auto num = [](double v) { std::ostringstream o; o << std::setprecision(15) << v; return o.str(); };
      if (b.nchans != a.nchans) bad("nchans", num(b.nchans), num(a.nchans));
      if (b.nbits != a.nbits) bad("nbits", num(b.nbits), num(a.nbits));
      if (b.npol != a.npol) bad("npol", num(b.npol), num(a.npol));
      if (b.tsamp != a.tsamp) bad("tsamp", num(b.tsamp), num(a.tsamp));
      if (std::fabs(b.fch1 - a.fch1) > 1e-6) bad("fch1", num(b.fch1), num(a.fch1));
      if (std::fabs(b.foff - a.foff) > 1e-6) bad("foff", num(b.foff), num(a.foff));
    }
  }

  void check_contiguous() const {
    const double tsamp = sources_[0]->info().tsamp;
    for (size_t k = 1; k < sources_.size(); ++k) {
      const SourceInfo& prev = sources_[k - 1]->info();
      const SourceInfo& cur = sources_[k]->info();
      const double gap = (cur.tstart_mjd - prev.tstart_mjd) * 86400.0 - (double)prev.nsamples * tsamp;
      if (!(std::fabs(gap) < 0.9 * tsamp)) {
        std::ostringstream msg;
        msg << describe(k) << " is not contiguous with " << describe(k - 1) << ": time gap = " << std::setprecision(9)
            << gap << " s or " << std::setprecision(6) << gap / tsamp
            << " samples (use --cont to join regardless)";
        throw std::runtime_error(msg.str());
      }
    }
  }

  // Input samples [s, s+n) across files.
  template <typename Read> void for_each_file_span(uint64_t s, uint64_t n, Read read) {
    while (n > 0) {
      const size_t k = (size_t)(std::upper_bound(offsets_.begin(), offsets_.end(), s) - offsets_.begin()) - 1;
      const uint64_t take = std::min<uint64_t>(n, offsets_[k + 1] - s);
      read(*sources_[k], s - offsets_[k], take);
      s += take;
      n -= take;
    }
  }

  void read_in_raw(uint64_t s, uint64_t n, uint8_t* out) {
    const uint64_t bps = (uint64_t)this->nchans * sources_[0]->info().nbits / 8;
    for_each_file_span(s, n, [&](InputSource& src, uint64_t local, uint64_t take) {
      src.read_raw(local, take, out);
      out += take * bps;
    });
  }

  void read_in_float(uint64_t s, uint64_t n, float* out) {
    const unsigned nch = this->nchans;
    for_each_file_span(s, n, [&](InputSource& src, uint64_t local, uint64_t take) {
      src.read_float(local, take, out);
      out += take * nch;
    });
  }

  // Output (downsampled) samples [s, s+n) as floats: the stream the rescaler measures and quantises.
  void read_out_float(uint64_t s, uint64_t n, float* out) {
    const uint64_t N = opts_.downsamp;
    const unsigned nch = this->nchans;
    if (N == 1) return read_in_float(s, n, out);
    const uint64_t chunk = std::max<uint64_t>(1, (uint64_t(1) << 22) / ((uint64_t)nch * N));
    std::vector<float> in;
    std::vector<double> acc(nch);
    for (uint64_t o = 0; o < n; o += chunk) {
      const uint64_t k = std::min<uint64_t>(chunk, n - o);
      in.resize(k * N * nch);
      read_in_float((s + o) * N, k * N, in.data());
      for (uint64_t t = 0; t < k; ++t) {
        std::fill(acc.begin(), acc.end(), 0.0);
        for (uint64_t j = 0; j < N; ++j)
          for (unsigned c = 0; c < nch; ++c) acc[c] += in[(t * N + j) * nch + c];
        for (unsigned c = 0; c < nch; ++c) out[(o + t) * nch + c] = (float)acc[c];
      }
    }
  }

  MultiFileOptions opts_;
  std::vector<std::unique_ptr<InputSource>> sources_;
  std::vector<std::string> ordered_paths_;
  std::vector<uint64_t> offsets_;  // cumulative input samples; offsets_[k] = first sample of file k
  uint64_t in_total_ = 0, out_total_ = 0;
  bool integer_ = true;
  unsigned out_nbits_ = 8;
  double tsamp_out_ = 0, tstart_ = 0;
  std::unique_ptr<ChannelRescaler> rescaler_;
  std::vector<uint8_t> data_;
};
