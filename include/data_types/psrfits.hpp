/*
  psrfits.hpp  (feat/psrfits-input)

  PSRFITS search-mode reader (cfitsio). Conventions follow PRESTO and dspsr:
    value = ((raw - |ZERO_OFF|) * DAT_SCL[p*nchan+c] + DAT_OFFS[p*nchan+c]) * DAT_WTS[c], re-read every row;
    scales/offsets/weights are on by default (PRESTO), each switched off by PsrfitsOptions (-noscales, ...);
    sub-byte samples are MSB-first; 16-bit samples are signed; SIGNINT = 1 means signed 8-bit;
    polarisations by POL_TYPE: AABB* -> AA+BB, IQUV/STOKE -> I, INTEN / AA+BB / NPOL=1 -> as is, else an error;
    channels from DAT_FREQ of row 1, always delivered in descending frequency;
    start MJD = STT_IMJD + (STT_SMJD + STT_OFFS)/86400 + NSUBOFFS*NSBLK*TBIN/86400;
    sample count = NSTOT if > 0, else NAXIS2*NSBLK.
  Rows are converted one at a time (one-row cache), so memory stays at one subint.
*/
#pragma once
#include <fitsio.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data_types/input_source.hpp"

namespace psrfits_detail {
inline std::string trim_upper(std::string s) {
  s.erase(0, s.find_first_not_of(" \t"));
  s.erase(s.find_last_not_of(" \t") + 1);
  for (auto& ch : s) ch = (char)std::toupper((unsigned char)ch);
  return s;
}
// "hh:mm:ss.s" / "-dd:mm:ss.s" -> SIGPROC's hhmmss.s / ddmmss.s encoding (sign kept).
inline double sexagesimal_to_sigproc(const std::string& text) {
  std::string t = text;
  t.erase(0, t.find_first_not_of(" \t"));
  if (t.empty()) return 0.0;
  double sign = 1.0;
  if (t[0] == '-' || t[0] == '+') {
    if (t[0] == '-') sign = -1.0;
    t = t.substr(1);
  }
  double part[3] = {0, 0, 0};
  std::stringstream ss(t);
  std::string item;
  for (int k = 0; k < 3 && std::getline(ss, item, ':'); ++k) part[k] = std::stod(item);
  return sign * (part[0] * 10000.0 + part[1] * 100.0 + part[2]);
}
}  // namespace psrfits_detail

class PsrfitsFile : public InputSource {
 public:
  PsrfitsFile(const std::string& path, const PsrfitsOptions& opts) : opts_(opts) {
    info_.path = path;
    info_.format = InputFormat::Psrfits;
    int st = 0;
    fits_open_file(&fptr_, path.c_str(), READONLY, &st);
    check(st, "opening the file");

    // ---- primary header
    const std::string fitstype = psrfits_detail::trim_upper(key_str("FITSTYPE", ""));
    if (fitstype != "PSRFITS")
      throw std::runtime_error(path + ": not a PSRFITS file (FITSTYPE = '" + fitstype + "')");
    const std::string mode = psrfits_detail::trim_upper(key_str("OBS_MODE", ""));
    if (mode != "SEARCH" && mode != "SRCH")
      throw std::runtime_error(path + ": OBS_MODE is '" + mode + "'; only SEARCH-mode PSRFITS is supported");
    const long stt_imjd = key_long("STT_IMJD", 0, true);
    const long stt_smjd = key_long("STT_SMJD", 0, true);
    const double stt_offs = key_dbl("STT_OFFS", 0.0, false);
    const double obsbw = key_dbl("OBSBW", 0.0, false);
    info_.chan_dm = key_dbl("CHAN_DM", 0.0, false);
    info_.source_name = trimmed(key_str("SRC_NAME", ""));
    const std::string telescope = psrfits_detail::trim_upper(key_str("TELESCOP", ""));
    if (telescope == "MEERKAT" || telescope == "MKT") {
      info_.telescope_id = 64;  // as filtool/digifil write for MeerKAT
    } else {
      info_.telescope_id = 0;
      std::cerr << "Warning: " << path << ": telescope '" << telescope
                << "' has no SIGPROC telescope_id mapping here; using 0" << std::endl;
    }
    info_.src_raj = psrfits_detail::sexagesimal_to_sigproc(key_str("RA", ""));
    info_.src_dej = psrfits_detail::sexagesimal_to_sigproc(key_str("DEC", ""));

    // ---- SUBINT table
    fits_movnam_hdu(fptr_, BINARY_TBL, (char*)"SUBINT", 0, &st);
    check(st, "moving to the SUBINT table");
    npol_ = (unsigned)key_long("NPOL", 0, true);
    nchan_ = (unsigned)key_long("NCHAN", 0, true);
    nbits_ = (int)key_long("NBITS", 0, true);
    nsblk_ = (uint64_t)key_long("NSBLK", 0, true);
    const double tbin = key_dbl("TBIN", 0.0, true);
    const long nbin = key_long("NBIN", 1, false);
    const long nsuboffs = key_long("NSUBOFFS", 0, false);
    zero_off_ = std::fabs(key_dbl("ZERO_OFF", 0.0, false));
    signint_ = key_long("SIGNINT", 0, false) == 1;
    const long nstot = key_long("NSTOT", 0, false);
    const std::string pol_type = psrfits_detail::trim_upper(key_str("POL_TYPE", ""));
    long nrows = 0;
    fits_get_num_rows(fptr_, &nrows, &st);
    check(st, "reading the number of rows");
    nrows_ = nrows;
    check_not_truncated(path, nrows, tbin);

    if (nbin != 1) throw std::runtime_error(path + ": NBIN = " + std::to_string(nbin) + "; search mode needs NBIN = 1");
    if (nbits_ != 1 && nbits_ != 2 && nbits_ != 4 && nbits_ != 8 && nbits_ != 16 && nbits_ != 32)
      throw std::runtime_error(path + ": unsupported NBITS " + std::to_string(nbits_));
    if (npol_ == 0 || nchan_ == 0 || nsblk_ == 0 || tbin <= 0)
      throw std::runtime_error(path + ": NPOL, NCHAN, NSBLK and TBIN must all be positive");
    if ((uint64_t)npol_ * nchan_ * nbits_ % 8 != 0)
      throw std::runtime_error(path + ": NPOL*NCHAN*NBITS must be a multiple of 8");

    if (npol_ == 1) pols_ = 1;
    else if (pol_type.rfind("AABB", 0) == 0) pols_ = 2;
    else if (pol_type == "IQUV" || pol_type.rfind("STOKE", 0) == 0 || pol_type == "INTEN" || pol_type == "AA+BB") pols_ = 1;
    else
      throw std::runtime_error(path + ": unsupported POL_TYPE " + pol_type + " (NPOL = " + std::to_string(npol_) +
                               "); supported: AABB..., IQUV, STOKE, INTEN, AA+BB");

    col_data_ = colnum("DATA");
    col_freq_ = colnum("DAT_FREQ");
    col_wts_ = colnum("DAT_WTS");
    col_offs_ = colnum("DAT_OFFS");
    col_scl_ = colnum("DAT_SCL");
    long repeat = 0, width = 0;
    fits_get_coltype(fptr_, col_data_, &data_typecode_, &repeat, &width, &st);
    check(st, "reading the DATA column type");
    fits_get_coltype(fptr_, col_scl_, nullptr, &scl_repeat_, &width, &st);
    fits_get_coltype(fptr_, col_offs_, nullptr, &offs_repeat_, &width, &st);
    check(st, "reading the DAT_SCL/DAT_OFFS column types");

    // ---- frequencies from row 1, delivered descending
    std::vector<double> freq(nchan_);
    int anynul = 0;
    fits_read_col(fptr_, TDOUBLE, col_freq_, 1, 1, nchan_, nullptr, freq.data(), &anynul, &st);
    check(st, "reading DAT_FREQ");
    ascending_ = nchan_ > 1 && freq[nchan_ - 1] > freq[0];
    info_.reversed = ascending_;
    const double df = nchan_ > 1 ? (freq[nchan_ - 1] - freq[0]) / (nchan_ - 1) : key_dbl("CHAN_BW", 0.0, false);
    for (unsigned c = 0; c < nchan_; ++c)
      if (std::fabs(freq[c] - (freq[0] + c * df)) > 1e-6 * std::fabs(df) + 1e-9) {
        std::cerr << "Warning: " << path << ": DAT_FREQ is not uniformly spaced (channel " << c << " = " << freq[c]
                  << " MHz); using a uniform grid from the first and last channels" << std::endl;
        break;
      }
    info_.fch1 = std::max(freq[0], freq[nchan_ - 1]);
    info_.foff = -std::fabs(df);
    const double true_bw = nchan_ * std::fabs(df);
    if (obsbw != 0.0 && std::fabs(std::fabs(obsbw) - true_bw) > 1e-6 * true_bw)
      std::cerr << "Warning: " << path << ": OBSBW = " << obsbw << " MHz disagrees with DAT_FREQ (" << nchan_
                << " channels x " << std::fabs(df) << " MHz = " << true_bw << " MHz); using DAT_FREQ" << std::endl;

    // ---- time
    info_.tstart_mjd = stt_imjd + (stt_smjd + stt_offs) / 86400.0 + nsuboffs * (double)nsblk_ * tbin / 86400.0;
    int col_offs_sub = 0;
    if (fits_get_colnum(fptr_, CASEINSEN, (char*)"OFFS_SUB", &col_offs_sub, &st) == 0) {
      double offs_sub0 = 0;
      fits_read_col(fptr_, TDOUBLE, col_offs_sub, 1, 1, 1, nullptr, &offs_sub0, &anynul, &st);
      check(st, "reading OFFS_SUB");
      const double implied = offs_sub0 - 0.5 * nsblk_ * tbin, from_nsuboffs = nsuboffs * (double)nsblk_ * tbin;
      if (std::fabs(implied - from_nsuboffs) > 0.5 * tbin)
        std::cerr << "Warning: " << path << ": OFFS_SUB of row 1 implies the data start " << implied
                  << " s after STT_*, but NSUBOFFS*NSBLK*TBIN = " << from_nsuboffs << " s; using NSUBOFFS" << std::endl;
    } else {
      st = 0;
      fits_clear_errmsg();
    }
    const uint64_t stored = (uint64_t)nrows_ * nsblk_;
    uint64_t nsamples = stored;
    if (nstot > 0) {
      if ((uint64_t)nstot > stored)
        std::cerr << "Warning: " << path << ": NSTOT = " << nstot << " exceeds the " << stored
                  << " samples stored; using " << stored << std::endl;
      else
        nsamples = (uint64_t)nstot;
    }

    info_.nchans = nchan_;
    info_.nbits = nbits_;
    info_.npol = npol_;
    info_.tsamp = tbin;
    info_.nsamples = nsamples;
  }

  ~PsrfitsFile() override {
    int st = 0;
    if (fptr_) fits_close_file(fptr_, &st);
  }
  PsrfitsFile(const PsrfitsFile&) = delete;
  PsrfitsFile& operator=(const PsrfitsFile&) = delete;

  const SourceInfo& info() const override { return info_; }
  bool supports_raw() const override { return false; }

  void read_raw(uint64_t, uint64_t, uint8_t*) override {
    throw std::runtime_error(info_.path + ": PSRFITS data are read as floats (scales/offsets/weights applied)");
  }

  void read_float(uint64_t start, uint64_t n, float* out) override {
    if (start + n > info_.nsamples)
      throw std::runtime_error("read of samples [" + std::to_string(start) + ", " + std::to_string(start + n) +
                               ") is beyond the end of " + info_.path + " (" + std::to_string(info_.nsamples) +
                               " samples)");
    uint64_t s = start;
    float* o = out;
    while (s < start + n) {
      const long row = (long)(s / nsblk_);
      const uint64_t off = s % nsblk_;
      const uint64_t take = std::min<uint64_t>(nsblk_ - off, start + n - s);
      load_row(row);
      std::memcpy(o, row_vals_.data() + off * nchan_, take * nchan_ * sizeof(float));
      s += take;
      o += take * nchan_;
    }
  }

 private:
  static std::string trimmed(std::string s) {
    s.erase(0, s.find_first_not_of(" \t"));
    s.erase(s.find_last_not_of(" \t") + 1);
    return s;
  }

  // A recording stopped mid-write leaves a SUBINT table shorter than NAXIS2 promises; cfitsio would only fail
  // partway through the search. Compare the file size with the end of the table the header describes.
  void check_not_truncated(const std::string& path, long nrows, double tbin) {
    for (const char* z : {".gz", ".bz2", ".Z", ".zip"}) {  // cfitsio decompresses these: sizes don't compare
      const std::string ext(z);
      if (path.size() > ext.size() && path.compare(path.size() - ext.size(), ext.size(), ext) == 0) return;
    }
    struct stat sb;
    if (stat(path.c_str(), &sb) != 0) return;  // e.g. a cfitsio extended file name: leave it to cfitsio
    int st = 0;
    LONGLONG head = 0, data = 0, end = 0;
    long row_bytes = 0;
    fits_get_hduaddrll(fptr_, &head, &data, &end, &st);
    fits_read_key(fptr_, TLONG, "NAXIS1", &row_bytes, nullptr, &st);
    if (st != 0 || row_bytes <= 0 || (LONGLONG)sb.st_size >= end) return;
    const long complete = std::max<long>(0, std::min<long>(nrows, (long)(((LONGLONG)sb.st_size - data) / row_bytes)));
    const double row_s = (double)nsblk_ * tbin;
    std::ostringstream msg;
    msg << path << ": truncated: the header says " << nrows << " rows (" << nrows * row_s << " s) but the file is "
        << sb.st_size << " bytes, " << (end - (LONGLONG)sb.st_size) << " short";
    if (complete >= nrows)
      msg << " (every row is there but the FITS end padding is missing, and cfitsio cannot read the last block)";
    else
      msg << "; it holds only " << complete << " complete rows (" << complete * row_s << " s)";
    msg << ". Was the recording stopped while writing?";
    throw std::runtime_error(msg.str());
  }

  void check(int st, const std::string& what) const {
    if (st) {
      char msg[FLEN_STATUS];
      fits_get_errstatus(st, msg);
      throw std::runtime_error(info_.path + ": cfitsio error " + std::to_string(st) + " (" + msg + ") while " + what);
    }
  }

  std::string key_str(const char* key, const std::string& dflt) {
    char value[FLEN_VALUE] = {0};
    int st = 0;
    fits_read_key(fptr_, TSTRING, (char*)key, value, nullptr, &st);
    if (st) { fits_clear_errmsg(); return dflt; }
    return std::string(value);
  }
  long key_long(const char* key, long dflt, bool required) {
    long value = 0;
    int st = 0;
    fits_read_key(fptr_, TLONG, (char*)key, &value, nullptr, &st);
    if (st) {
      if (required) check(st, std::string("reading keyword ") + key);
      fits_clear_errmsg();
      return dflt;
    }
    return value;
  }
  double key_dbl(const char* key, double dflt, bool required) {
    double value = 0;
    int st = 0;
    fits_read_key(fptr_, TDOUBLE, (char*)key, &value, nullptr, &st);
    if (st) {
      if (required) check(st, std::string("reading keyword ") + key);
      fits_clear_errmsg();
      return dflt;
    }
    return value;
  }
  int colnum(const char* name) {
    int col = 0, st = 0;
    fits_get_colnum(fptr_, CASEINSEN, (char*)name, &col, &st);
    check(st, std::string("finding column ") + name);
    return col;
  }

  // Read and convert one row into row_vals_ (nsblk x nchan floats, pols combined, descending frequency).
  void load_row(long row) {
    if (row == cached_row_) return;
    int st = 0, anynul = 0;
    const uint64_t nelem = nsblk_ * npol_ * nchan_;
    std::vector<double> scl(npol_ * nchan_, 1.0), offs(npol_ * nchan_, 0.0), wts(nchan_, 1.0);
    if (opts_.weights) {
      std::vector<float> w(nchan_);
      fits_read_col(fptr_, TFLOAT, col_wts_, row + 1, 1, nchan_, nullptr, w.data(), &anynul, &st);
      check(st, "reading DAT_WTS");
      for (unsigned c = 0; c < nchan_; ++c) wts[c] = w[c];
    }
    if (opts_.scales) read_per_pol_chan(col_scl_, scl_repeat_, row, scl, "DAT_SCL");
    if (opts_.offsets) read_per_pol_chan(col_offs_, offs_repeat_, row, offs, "DAT_OFFS");

    row_vals_.assign(nsblk_ * nchan_, 0.0f);
    if (nbits_ <= 8) {
      bytes_.resize(nelem * nbits_ / 8);
      fits_read_col(fptr_, TBYTE, col_data_, row + 1, 1, bytes_.size(), nullptr, bytes_.data(), &anynul, &st);
      check(st, "reading DATA");
    } else if (nbits_ == 16) {
      shorts_.resize(nelem);
      if (data_typecode_ == TSHORT) {
        fits_read_col(fptr_, TSHORT, col_data_, row + 1, 1, nelem, nullptr, shorts_.data(), &anynul, &st);
      } else {  // 16-bit samples in a byte column: native order, as PRESTO reads them
        bytes_.resize(nelem * 2);
        fits_read_col(fptr_, TBYTE, col_data_, row + 1, 1, bytes_.size(), nullptr, bytes_.data(), &anynul, &st);
        std::memcpy(shorts_.data(), bytes_.data(), bytes_.size());
      }
      check(st, "reading DATA");
    } else {
      floats_.resize(nelem);
      if (data_typecode_ == TFLOAT) {
        fits_read_col(fptr_, TFLOAT, col_data_, row + 1, 1, nelem, nullptr, floats_.data(), &anynul, &st);
      } else {
        bytes_.resize(nelem * 4);
        fits_read_col(fptr_, TBYTE, col_data_, row + 1, 1, bytes_.size(), nullptr, bytes_.data(), &anynul, &st);
        std::memcpy(floats_.data(), bytes_.data(), bytes_.size());
      }
      check(st, "reading DATA");
    }

    const unsigned mask = nbits_ < 8 ? (1u << nbits_) - 1 : 0xFFu;
    std::vector<double> acc(nchan_);  // pols summed in double: AA and BB can nearly cancel after offsets
    for (uint64_t s = 0; s < nsblk_; ++s) {
      std::fill(acc.begin(), acc.end(), 0.0);
      for (unsigned p = 0; p < pols_; ++p) {
        for (unsigned c = 0; c < nchan_; ++c) {
          const uint64_t k = (s * npol_ + p) * nchan_ + c;
          double raw;
          if (nbits_ == 8) {
            raw = signint_ ? (double)(int8_t)bytes_[k] : (double)bytes_[k];
          } else if (nbits_ < 8) {
            const uint64_t bit = k * nbits_;
            raw = (bytes_[bit >> 3] >> (8 - nbits_ - (bit & 7))) & mask;
          } else if (nbits_ == 16) {
            raw = shorts_[k];
          } else {
            raw = floats_[k];
          }
          const unsigned pc = p * nchan_ + c;
          acc[c] += ((raw - zero_off_) * scl[pc] + offs[pc]) * wts[c];
        }
      }
      float* o = row_vals_.data() + s * nchan_;
      for (unsigned c = 0; c < nchan_; ++c) o[ascending_ ? nchan_ - 1 - c : c] = (float)acc[c];
    }
    cached_row_ = row;
  }

  // DAT_SCL / DAT_OFFS hold npol*nchan values; some writers give only nchan (same for every pol).
  void read_per_pol_chan(int col, long repeat, long row, std::vector<double>& out, const char* name) {
    int st = 0, anynul = 0;
    const long n = repeat >= (long)(npol_ * nchan_) ? (long)(npol_ * nchan_) : (long)nchan_;
    std::vector<float> v(n);
    fits_read_col(fptr_, TFLOAT, col, row + 1, 1, n, nullptr, v.data(), &anynul, &st);
    check(st, std::string("reading ") + name);
    for (unsigned p = 0; p < npol_; ++p)
      for (unsigned c = 0; c < nchan_; ++c)
        out[p * nchan_ + c] = v[n == (long)nchan_ ? c : p * nchan_ + c];
  }

  PsrfitsOptions opts_;
  SourceInfo info_;
  fitsfile* fptr_ = nullptr;
  unsigned npol_ = 0, nchan_ = 0, pols_ = 1;
  int nbits_ = 0;
  uint64_t nsblk_ = 0;
  long nrows_ = 0;
  double zero_off_ = 0;
  bool signint_ = false, ascending_ = false;
  int col_data_ = 0, col_freq_ = 0, col_wts_ = 0, col_offs_ = 0, col_scl_ = 0;
  int data_typecode_ = 0;
  long scl_repeat_ = 0, offs_repeat_ = 0;
  long cached_row_ = -1;
  std::vector<float> row_vals_;
  std::vector<uint8_t> bytes_;
  std::vector<int16_t> shorts_;
  std::vector<float> floats_;
};
