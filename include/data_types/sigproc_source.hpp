/*
  sigproc_source.hpp  (feat/psrfits-input)

  SIGPROC filterbank as an InputSource: 1/2/4/8/16-bit unsigned and 32-bit float samples.
  Sub-byte samples are LSB-first (first channel in the low bits), as sigproc writes and dedisp reads.
  An ascending-frequency file (foff > 0) is delivered flipped by read_float, and is not offered raw.
*/
#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data_types/header.hpp"
#include "data_types/input_source.hpp"

class SigprocSource : public InputSource {
 public:
  explicit SigprocSource(const std::string& path) {
    file_.open(path, std::ios::in | std::ios::binary);
    if (!file_) throw std::runtime_error("cannot open input file: " + path);
    read_header(file_, hdr_);
    const int nb = hdr_.nbits;
    if (nb != 1 && nb != 2 && nb != 4 && nb != 8 && nb != 16 && nb != 32)
      throw std::runtime_error("unsupported nbits " + std::to_string(nb) + " in " + path);
    if (hdr_.nchans <= 0) throw std::runtime_error("nchans must be > 0 in " + path);
    if (hdr_.nifs > 1)
      throw std::runtime_error("nifs = " + std::to_string(hdr_.nifs) + " in " + path + ": only total intensity is supported");
    if ((uint64_t)hdr_.nchans * nb % 8 != 0)
      throw std::runtime_error("nchans*nbits must be a multiple of 8 in " + path);
    bytes_per_sample_ = (uint64_t)hdr_.nchans * nb / 8;

    file_.clear();
    file_.seekg(0, std::ios::end);
    const uint64_t file_size = (uint64_t)file_.tellg();
    // Count samples from the file size in 64 bits (the header's int nsamples and its formula truncate).
    const uint64_t nsamples = (file_size - hdr_.size) / bytes_per_sample_;

    flip_ = hdr_.foff > 0;
    info_.reversed = flip_;
    info_.path = path;
    info_.format = InputFormat::Sigproc;
    info_.nchans = (unsigned)hdr_.nchans;
    info_.nbits = nb;
    info_.npol = 1;
    info_.tsamp = hdr_.tsamp;
    info_.tstart_mjd = hdr_.tstart;
    info_.nsamples = nsamples;
    info_.fch1 = flip_ ? hdr_.fch1 + (hdr_.nchans - 1) * hdr_.foff : hdr_.fch1;
    info_.foff = flip_ ? -hdr_.foff : hdr_.foff;
    info_.source_name = hdr_.source_name;
    info_.telescope_id = hdr_.telescope_id;
    info_.src_raj = hdr_.src_raj;
    info_.src_dej = hdr_.src_dej;
    info_.chan_dm = 0;
    info_.sigproc = hdr_;
  }

  const SourceInfo& info() const override { return info_; }
  bool supports_raw() const override { return info_.nbits != 32 && !flip_; }

  void read_raw(uint64_t start, uint64_t n, uint8_t* out) override {
    check_span(start, n);
    file_.clear();
    file_.seekg((std::streamoff)(hdr_.size + start * bytes_per_sample_), std::ios::beg);
    file_.read(reinterpret_cast<char*>(out), (std::streamsize)(n * bytes_per_sample_));
    if ((uint64_t)file_.gcount() != n * bytes_per_sample_)
      throw std::runtime_error("short read from " + info_.path);
  }

  void read_float(uint64_t start, uint64_t n, float* out) override {
    check_span(start, n);
    const unsigned nchans = info_.nchans;
    const int nb = info_.nbits;
    std::vector<uint8_t> raw(n * bytes_per_sample_);
    // read_raw refuses only flipped/32-bit files for dedisp, but the bytes are the same: read them directly.
    file_.clear();
    file_.seekg((std::streamoff)(hdr_.size + start * bytes_per_sample_), std::ios::beg);
    file_.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)raw.size());
    if ((uint64_t)file_.gcount() != raw.size()) throw std::runtime_error("short read from " + info_.path);
    for (uint64_t s = 0; s < n; ++s) {
      const uint8_t* in = raw.data() + s * bytes_per_sample_;
      float* o = out + s * nchans;
      for (unsigned c = 0; c < nchans; ++c) {
        float v;
        if (nb == 8) {
          v = in[c];
        } else if (nb == 16) {
          uint16_t u;
          std::memcpy(&u, in + 2 * c, 2);
          v = u;
        } else if (nb == 32) {
          std::memcpy(&v, in + 4 * c, 4);
        } else {
          const unsigned bit = c * nb;
          v = (in[bit / 8] >> (bit % 8)) & ((1u << nb) - 1);
        }
        o[flip_ ? nchans - 1 - c : c] = v;
      }
    }
  }

 private:
  void check_span(uint64_t start, uint64_t n) const {
    if (start + n > info_.nsamples)
      throw std::runtime_error("read of samples [" + std::to_string(start) + ", " + std::to_string(start + n) +
                               ") is beyond the end of " + info_.path + " (" + std::to_string(info_.nsamples) +
                               " samples)");
  }

  std::ifstream file_;
  SigprocHeader hdr_;
  SourceInfo info_;
  uint64_t bytes_per_sample_ = 0;
  bool flip_ = false;
};
