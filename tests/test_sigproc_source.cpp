// Task 2: InputSource interface, format sniffing and SigprocSource (1/2/4/8/16/32-bit SIGPROC filterbanks).
#include <string>
#include <vector>

#include "data_types/open_source.hpp"
#include "test_util.hpp"

using test_util::fixture;
using test_util::json_num;
using test_util::json_str;

static void check_sigproc_fixture(const std::string& name) {
  const std::string path = fixture(name), js = path + ".json";
  CHECK(sniff_format(path) == InputFormat::Sigproc);
  auto src = open_source(path, PsrfitsOptions());
  const SourceInfo& in = src->info();
  CHECK(in.format == InputFormat::Sigproc);
  CHECK_EQ(in.path, path);
  CHECK_EQ(in.nchans, (unsigned)json_num(js, "nchans"));
  CHECK_EQ(in.nbits, (int)json_num(js, "nbits"));
  CHECK_EQ(in.npol, 1u);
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
  CHECK_EQ(in.chan_dm, 0.0);
  CHECK_EQ(in.sigproc.nbits, in.nbits);  // the header as read is kept
  CHECK_EQ(src->supports_raw(), json_num(js, "supports_raw") != 0);

  if (src->supports_raw()) {  // packed bytes exactly as stored
    const size_t hsize = (size_t)json_num(js, "header_size"), nbytes = (size_t)json_num(js, "data_bytes");
    std::vector<unsigned char> want = test_util::read_bytes(path, hsize, nbytes);
    std::vector<unsigned char> got(nbytes, 0xAB);
    src->read_raw(0, in.nsamples, got.data());
    CHECK(got == want);
  }
  // unpacked floats, descending frequency, from an offset inside the file
  const uint64_t start = (uint64_t)json_num(js, "read_start"), n = (uint64_t)json_num(js, "read_n");
  std::vector<float> want = test_util::read_floats(path + ".expected");
  CHECK_EQ(want.size(), (size_t)(n * in.nchans));
  std::vector<float> got(n * in.nchans, -1.0f);
  src->read_float(start, n, got.data());
  CHECK_FLOATS(got.data(), want, 0.0);
  // reading past the end is an error, not a short read
  CHECK_THROWS(src->read_float(in.nsamples - 1, 2, got.data()), "beyond the end");
}

int main() {
  for (const char* name : {"sig_1bit.fil", "sig_2bit.fil", "sig_4bit.fil", "sig_8bit.fil", "sig_16bit.fil",
                           "sig_f32.fil", "sig_8bit_asc.fil"}) {
    std::fprintf(stderr, "-- %s\n", name);
    check_sigproc_fixture(name);
  }
  // channels stored low to high are reversed on reading, and the source says so (the killfile note names such files)
  CHECK(SigprocSource(fixture("sig_8bit_asc.fil")).info().reversed);
  CHECK(!SigprocSource(fixture("sig_8bit.fil")).info().reversed);
  CHECK_THROWS(sniff_format(fixture("sig_badmagic.bin")), "unrecognised input format: fixtures/out/sig_badmagic.bin");
  CHECK_THROWS(sniff_format(fixture("does_not_exist.fil")), "cannot open");
  return test_main_result();
}
