/*
  input_source.hpp  (feat/psrfits-input)

  One input file, SIGPROC filterbank or PSRFITS search mode, behind a common interface. MultiFileFilterbank joins
  several of these in time. Every source delivers channels in DESCENDING frequency (fch1 = highest, foff < 0), as
  digifil writes and as dedisp requires, so existing killfiles keep their meaning.
*/
#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include "data_types/header.hpp"

enum class InputFormat { Sigproc, Psrfits };

struct SourceInfo {
  std::string path;
  InputFormat format = InputFormat::Sigproc;
  unsigned nchans = 0;   // as stored
  int nbits = 0;         // as stored
  unsigned npol = 1;     // as stored (PSRFITS NPOL; SIGPROC 1)
  double tsamp = 0;      // s
  double tstart_mjd = 0; // MJD of the first sample
  uint64_t nsamples = 0;
  double fch1 = 0, foff = 0;  // MHz, as DELIVERED: fch1 is the highest channel and foff < 0
  bool reversed = false;      // stored low to high (foff > 0, or ascending DAT_FREQ) and reversed on reading
  std::string source_name;
  int telescope_id = 0;
  double src_raj = 0, src_dej = 0;  // SIGPROC encodings (hhmmss.s, ddmmss.s)
  double chan_dm = 0;               // PSRFITS CHAN_DM (coherent DM), else 0
  SigprocHeader sigproc;            // SIGPROC sources: the header as read
};

// PRESTO convention: scales, offsets and weights are applied unless -noscales/-nooffsets/-noweights.
struct PsrfitsOptions {
  bool scales = true, offsets = true, weights = true;
};

class InputSource {
 public:
  virtual ~InputSource() = default;
  virtual const SourceInfo& info() const = 0;
  // True when read_raw's packed bytes can go to dedisp as they are (descending channels, 1-16 bit unsigned).
  virtual bool supports_raw() const = 0;
  // n samples from sample `start`: n*nchans*nbits/8 bytes, packed exactly as dedisp reads them.
  virtual void read_raw(uint64_t start, uint64_t n, uint8_t* out) = 0;
  // n samples from sample `start`: n*nchans floats, sample-major, channels in descending frequency.
  virtual void read_float(uint64_t start, uint64_t n, float* out) = 0;
};

// SIGPROC: int32 12 followed by "HEADER_START". FITS: a primary header card "SIMPLE  =" with value T.
// "" when nsamps samples leave something to search after the largest dispersion delay (max_delay samples, at
// DM max_dm); otherwise says what is wrong. Without this check the unsigned nsamps - max_delay wraps round and the
// run fails deep inside dedispersion with a C++ library message.
inline std::string too_short_for_dedispersion(uint64_t nsamps, uint64_t max_delay, double tsamp, double max_dm) {
  if (nsamps == 0) return "the data to search hold no data samples (a header-only file?)";
  if (nsamps > max_delay) return std::string();
  std::ostringstream m;
  m << "the data to search hold " << nsamps << " samples (" << nsamps * tsamp << " s), but the dispersion delay "
    << "across the band at DM " << max_dm << " is " << max_delay << " samples (" << max_delay * tsamp
    << " s): lower --dm_end or search a longer stretch of data";
  return m.str();
}

inline InputFormat sniff_format(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open input file: " + path);
  char buf[80] = {0};
  f.read(buf, sizeof(buf));
  const std::streamsize n = f.gcount();
  int32_t len = 0;
  if (n >= 16) std::memcpy(&len, buf, 4);
  if (n >= 16 && len == 12 && std::string(buf + 4, 12) == "HEADER_START") return InputFormat::Sigproc;
  if (n >= 30 && std::string(buf, 9) == "SIMPLE  =" && buf[29] == 'T') return InputFormat::Psrfits;
  throw std::runtime_error("unrecognised input format: " + path + " (expected a SIGPROC filterbank or PSRFITS file)");
}

// open_source(path, opts), which builds the matching reader, lives in data_types/open_source.hpp
// (it needs the concrete readers, which include this header).
