// Task 3: PsrfitsFile, the PSRFITS search-mode reader.
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <cstdio>
#include <fstream>
#include <fitsio.h>
#include "data_types/open_source.hpp"
#include "test_util.hpp"

using test_util::fixture;
using test_util::json_num;
using test_util::json_str;

// Runs f with std::cerr captured; returns what was written.
template <typename F> static std::string capture_cerr(F f) {
  std::ostringstream buf;
  std::streambuf* old = std::cerr.rdbuf(buf.rdbuf());
  try { f(); } catch (...) { std::cerr.rdbuf(old); throw; }
  std::cerr.rdbuf(old);
  return buf.str();
}

static size_t count_of(const std::string& hay, const std::string& needle) {
  size_t n = 0;
  for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + 1)) ++n;
  return n;
}

static void check_read(InputSource& src, const std::string& expected_path, uint64_t start, uint64_t n) {
  std::vector<float> want = test_util::read_floats(expected_path);
  CHECK_EQ(want.size(), (size_t)(n * src.info().nchans));
  std::vector<float> got(n * src.info().nchans, -999.0f);
  src.read_float(start, n, got.data());
  CHECK_FLOATS(got.data(), want, 1e-6);
}

static void check_psrfits_fixture(const std::string& name) {
  const std::string path = fixture(name), js = path + ".json";
  std::fprintf(stderr, "-- %s\n", name.c_str());
  CHECK(sniff_format(path) == InputFormat::Psrfits);
  std::unique_ptr<InputSource> src;
  std::string warnings = capture_cerr([&] { src = open_source(path, PsrfitsOptions()); });
  const SourceInfo& in = src->info();
  CHECK(in.format == InputFormat::Psrfits);
  CHECK_EQ(in.path, path);
  CHECK_EQ(in.nchans, (unsigned)json_num(js, "nchans"));
  CHECK_EQ(in.nbits, (int)json_num(js, "nbits"));
  CHECK_EQ(in.npol, (unsigned)json_num(js, "npol"));
  CHECK_NEAR(in.tsamp, json_num(js, "tsamp"), 1e-15);
  CHECK_NEAR(in.tstart_mjd, json_num(js, "tstart_mjd"), 1e-12);
  CHECK_EQ(in.nsamples, (uint64_t)json_num(js, "nsamples"));
  CHECK_NEAR(in.fch1, json_num(js, "fch1"), 1e-9);
  CHECK_NEAR(in.foff, json_num(js, "foff"), 1e-9);
  CHECK(in.fch1 > in.fch1 + (in.nchans - 1) * in.foff);  // delivered descending
  CHECK_EQ(in.source_name, json_str(js, "source_name"));
  CHECK_EQ(in.telescope_id, (int)json_num(js, "telescope_id"));
  CHECK_NEAR(in.src_raj, json_num(js, "src_raj"), 1e-6);
  CHECK_NEAR(in.src_dej, json_num(js, "src_dej"), 1e-6);
  CHECK_NEAR(in.chan_dm, json_num(js, "chan_dm"), 1e-9);
  CHECK(!src->supports_raw());
  std::vector<uint8_t> raw(16);
  CHECK_THROWS(src->read_raw(0, 1, raw.data()), "PSRFITS");

  CHECK_EQ(count_of(warnings, "OBSBW"), (size_t)json_num(js, "obsbw_warning"));
  CHECK_EQ(count_of(warnings, "OFFS_SUB") > 0, json_num(js, "offs_sub_warning") != 0);

  check_read(*src, path + ".expected", (uint64_t)json_num(js, "read_start"), (uint64_t)json_num(js, "read_n"));
  std::vector<float> buf(2 * in.nchans);
  CHECK_THROWS(src->read_float(in.nsamples - 1, 2, buf.data()), "beyond the end");
}

int main() {
  for (const char* name : {"pf_8bit_aabbcrci_asc.sf", "pf_8bit_inten.sf", "pf_4bit_msb.sf", "pf_2bit_msb.sf",
                           "pf_1bit_msb.sf", "pf_16bit_signed.sf", "pf_32bit_float.sf", "pf_8bit_signint.sf",
                           "pf_iquv.sf", "pf_desc_freq.sf", "pf_nstot_partial.sf", "pf_nsuboffs.sf",
                           "pf_offs_sub_mismatch.sf"})
    check_psrfits_fixture(name);

  // PRESTO's -noscales / -nooffsets / -noweights, one at a time
  const std::string ptuse = fixture("pf_8bit_aabbcrci_asc.sf");
  const uint64_t start = (uint64_t)json_num(ptuse + ".json", "read_start"), n = (uint64_t)json_num(ptuse + ".json", "read_n");
  struct Variant { const char* suffix; PsrfitsOptions opts; };
  PsrfitsOptions noscales, nooffsets, noweights;
  noscales.scales = false;
  nooffsets.offsets = false;
  noweights.weights = false;
  for (const Variant& v : {Variant{"noscales", noscales}, Variant{"nooffsets", nooffsets}, Variant{"noweights", noweights}}) {
    std::fprintf(stderr, "-- variant %s\n", v.suffix);
    std::unique_ptr<InputSource> src;
    capture_cerr([&] { src = open_source(ptuse, v.opts); });
    check_read(*src, ptuse + "." + v.suffix + ".expected", start, n);
  }

  {  // MeerKAT stores channels low to high: reversed on reading, and the source says so
    std::unique_ptr<InputSource> asc, desc;
    capture_cerr([&] {
      asc = open_source(fixture("pf_8bit_aabbcrci_asc.sf"), PsrfitsOptions());
      desc = open_source(fixture("pf_desc_freq.sf"), PsrfitsOptions());
    });
    CHECK(asc->info().reversed);
    CHECK(!desc->info().reversed);
  }

  // A file cut short (e.g. a recording stopped mid-write) is caught at open, naming the rows it really holds.
  {
    const std::string full = fixture("pf_8bit_inten.sf"), cut = fixture("tmp_cut.sf");
    fitsfile* f = nullptr;
    int st = 0;
    long naxis1 = 0, naxis2 = 0;
    LONGLONG head = 0, data = 0, end = 0;
    fits_open_file(&f, full.c_str(), READONLY, &st);
    fits_movnam_hdu(f, BINARY_TBL, (char*)"SUBINT", 0, &st);
    fits_read_key(f, TLONG, "NAXIS1", &naxis1, nullptr, &st);
    fits_read_key(f, TLONG, "NAXIS2", &naxis2, nullptr, &st);
    fits_get_hduaddrll(f, &head, &data, &end, &st);
    fits_close_file(f, &st);
    CHECK_EQ(st, 0);
    const std::vector<unsigned char> bytes = test_util::read_bytes(full);
    auto write_first = [&](size_t n) { std::ofstream(cut, std::ios::binary).write((const char*)bytes.data(), n); };

    write_first((size_t)(data + naxis1 * (naxis2 - 1) + naxis1 / 2));  // last row half written
    CHECK_THROWS(open_source(cut, PsrfitsOptions()), "truncated");
    CHECK_THROWS(open_source(cut, PsrfitsOptions()), "holds only " + std::to_string(naxis2 - 1) + " complete rows");

    // every row present but the FITS end padding missing: cfitsio cannot read the last 2880-byte block, so also an error
    write_first((size_t)(data + naxis1 * naxis2));
    CHECK_THROWS(open_source(cut, PsrfitsOptions()), "truncated");
    CHECK_THROWS(open_source(cut, PsrfitsOptions()), "end padding");

    write_first(bytes.size());  // the whole file opens
    CHECK_EQ(open_source(cut, PsrfitsOptions())->info().nsamples, (uint64_t)24);
    std::remove(cut.c_str());
  }

  // A polarisation layout we do not know how to combine is an error, not a guess.
  std::string w = capture_cerr([] {
    CHECK_THROWS(open_source(fixture("pf_bad_poltype.sf"), PsrfitsOptions()), "unsupported POL_TYPE XXYY");
  });
  return test_main_result();
}
