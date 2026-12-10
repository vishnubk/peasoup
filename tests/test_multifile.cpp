// Task 5: MultiFileFilterbank - joining files in time, contiguity, downsampling, integer and float paths.
#include <climits>
#include <cmath>
#include <string>
#include <vector>

#include "data_types/multifile.hpp"
#include "test_util.hpp"

using test_util::fixture;

static const double TSAMP = 64e-6, TSTART = 60000.5, TBIN = 1e-4;

// Every output sample [start, end) via load_gulp in gulps of `gulp` samples, as the dedisperser reads.
static std::vector<uint8_t> read_all(Filterbank& fb, size_t start, size_t end, size_t gulp, size_t bytes_per_sample) {
  std::vector<uint8_t> out;
  for (size_t s = start; s < end;) {
    const size_t got = fb.load_gulp(s, std::min(gulp, end - s));
    if (got == 0) break;
    out.insert(out.end(), fb.get_data(), fb.get_data() + got * bytes_per_sample);
    s += got;
  }
  return out;
}

// The data bytes of a SIGPROC file, straight from disk.
static std::vector<uint8_t> whole_bytes(const std::string& path) {
  SigprocSource src(path);
  return test_util::read_bytes(path, src.info().sigproc.size);
}

// What stock SigprocFilterbank delivers. Its sample count comes from read_header's int formula, which rounds
// 1- and 2-bit counts down (30 samples of 16 channels -> 24 at 1 bit, 28 at 2 bits), so it can be a prefix.
static std::vector<uint8_t> stock_bytes(const std::string& path) {
  SigprocFilterbank whole(path, 0, 0);
  const size_t bps = (size_t)whole.get_nchans() * (size_t)whole.get_nbits() / 8;
  return read_all(whole, 0, whole.get_total_nsamps(), 1000, bps);
}

static std::vector<float> floats_of(const std::string& path) {
  auto src = open_source(path, PsrfitsOptions());
  std::vector<float> v(src->info().nsamples * src->info().nchans);
  src->read_float(0, src->info().nsamples, v.data());
  return v;
}

static std::vector<uint8_t> rescaled(const std::vector<float>& x, unsigned nchans, uint64_t stats_nsamps) {
  const uint64_t n = x.size() / nchans;
  ChannelRescaler r(nchans, n, stats_nsamps, 0, [&](uint64_t s, uint64_t k, float* o) {
    std::copy(x.begin() + s * nchans, x.begin() + (s + k) * nchans, o);
  });
  std::vector<uint8_t> out(x.size());
  r.quantise(0, n, x.data(), out.data());
  return out;
}

static std::vector<float> downsampled(const std::vector<float>& x, unsigned nchans, unsigned N) {
  const uint64_t n = x.size() / nchans / N;
  std::vector<float> out(n * nchans, 0.0f);
  for (uint64_t s = 0; s < n; ++s)
    for (unsigned c = 0; c < nchans; ++c) {
      double sum = 0;
      for (unsigned k = 0; k < N; ++k) sum += x[(s * N + k) * nchans + c];
      out[s * nchans + c] = (float)sum;
    }
  return out;
}

// A source that only has a header: for counts too large to put in a fixture.
class StubSource : public InputSource {
 public:
  StubSource(uint64_t nsamples, double tstart) {
    info_.path = "stub" + std::to_string((long long)(tstart * 1e6));
    info_.format = InputFormat::Sigproc;
    info_.nchans = 8;
    info_.nbits = 8;
    info_.tsamp = TSAMP;
    info_.tstart_mjd = tstart;
    info_.nsamples = nsamples;
    info_.fch1 = 1500;
    info_.foff = -1;
  }
  const SourceInfo& info() const override { return info_; }
  bool supports_raw() const override { return true; }
  void read_raw(uint64_t, uint64_t, uint8_t*) override {}
  void read_float(uint64_t, uint64_t, float*) override {}
 private:
  SourceInfo info_;
};

int main() {
  const MultiFileOptions plain;

  for (int nbits : {1, 2, 8}) {  // shuffled parts join back into whole.fil, byte for byte
    const std::string d = fixture("split_" + std::to_string(nbits) + "bit/");
    std::fprintf(stderr, "-- split_%dbit\n", nbits);
    MultiFileFilterbank mf({d + "p3.fil", d + "p1.fil", d + "p2.fil"}, plain, 0, 0);
    CHECK(mf.ordered_paths() == (std::vector<std::string>{d + "p1.fil", d + "p2.fil", d + "p3.fil"}));
    CHECK(mf.input_format() == InputFormat::Sigproc);
    CHECK_EQ(mf.out_nbits(), (unsigned)nbits);
    CHECK_EQ(mf.get_total_nsamps(), 30u);
    CHECK_EQ(mf.get_effective_nsamps(), 30ul);
    std::vector<uint8_t> want = whole_bytes(d + "whole.fil");
    CHECK_EQ(want.size(), (size_t)(30 * 16 * nbits / 8));
    CHECK(read_all(mf, 0, 30, 7, 16 * nbits / 8) == want);
    std::vector<uint8_t> stock = stock_bytes(d + "whole.fil");  // stock reads the same bytes, as far as it reads
    CHECK(stock.size() <= want.size() && std::equal(stock.begin(), stock.end(), want.begin()));
    SigprocHeader h = mf.get_header();
    CHECK_NEAR(h.tstart, TSTART, 1e-12);
    CHECK_EQ(h.nsamples, 30);
    CHECK_EQ(h.nbits, nbits);
    CHECK_EQ(h.rawdatafile, d + "p1.fil");
    // a segment, in output samples
    MultiFileFilterbank seg({d + "p1.fil", d + "p2.fil", d + "p3.fil"}, plain, 5, 20);
    CHECK_EQ(seg.get_start_sample(), 5ul);
    CHECK_EQ(seg.get_end_sample(), 25ul);
    CHECK_EQ(seg.get_effective_nsamps(), 20ul);
  }

  {  // a missing part: dspsr's contiguity error, unless --cont
    const std::string d = fixture("split_gap/");
    CHECK_THROWS(MultiFileFilterbank({d + "p1.fil", d + "p3.fil"}, plain, 0, 0), "is not contiguous");
    CHECK_THROWS(MultiFileFilterbank({d + "p1.fil", d + "p3.fil"}, plain, 0, 0), "samples (use --cont");
    MultiFileOptions cont;
    cont.cont = true;
    MultiFileFilterbank mf({d + "p1.fil", d + "p3.fil"}, cont, 0, 0);
    CHECK_EQ(mf.get_total_nsamps(), 19u);
    std::vector<uint8_t> whole = whole_bytes(d + "whole.fil"), want(whole.begin(), whole.begin() + 10 * 16);
    want.insert(want.end(), whole.begin() + 21 * 16, whole.end());
    CHECK(read_all(mf, 0, 19, 7, 16) == want);
  }
  {  // layout mismatch is fatal even with --cont
    const std::string d = fixture("split_layout/");
    MultiFileOptions cont;
    cont.cont = true;
    CHECK_THROWS(MultiFileFilterbank({d + "p1.fil", d + "p2.fil"}, plain, 0, 0), "nchans");
    CHECK_THROWS(MultiFileFilterbank({d + "p1.fil", d + "p2.fil"}, cont, 0, 0), "nchans");
  }
  {  // review focus 2 and 3: the same file twice; formats mixed
    const std::string p1 = fixture("split_8bit/p1.fil");
    CHECK_THROWS(MultiFileFilterbank({p1, p1}, plain, 0, 0), "is not contiguous");
    CHECK_THROWS(MultiFileFilterbank({fixture("sig_8bit.fil"), fixture("pf_8bit_inten.sf")}, plain, 0, 0),
                 "all inputs must be the same format");
  }
  {  // integer downsampling: exact sums in the smallest of 8/16/32 bits
    const std::string d = fixture("split_8bit/");
    MultiFileOptions ds;
    ds.downsamp = 4;
    MultiFileFilterbank mf({d + "p1.fil", d + "p2.fil", d + "p3.fil"}, ds, 0, 0);
    CHECK_EQ(mf.out_nbits(), 16u);
    CHECK_EQ(mf.get_total_nsamps(), 7u);  // floor(30/4)
    CHECK_NEAR(mf.get_header().tsamp, 4 * TSAMP, 1e-15);
    std::vector<float> want = downsampled(floats_of(d + "whole.fil"), 16, 4);
    std::vector<uint8_t> got = read_all(mf, 0, 7, 3, 16 * 2);
    int bad = 0;
    for (size_t k = 0; k < want.size(); ++k) {
      uint16_t v;
      std::memcpy(&v, got.data() + 2 * k, 2);
      if (v != (uint16_t)want[k]) ++bad;
    }
    CHECK_EQ(bad, 0);

    const std::string d2 = fixture("split_2bit/");
    MultiFileFilterbank mf2({d2 + "p1.fil", d2 + "p2.fil", d2 + "p3.fil"}, ds, 0, 0);
    CHECK_EQ(mf2.out_nbits(), 8u);
    std::vector<float> want2 = downsampled(floats_of(d2 + "whole.fil"), 16, 4);
    std::vector<uint8_t> got2 = read_all(mf2, 0, 7, 3, 16);
    bad = 0;
    for (size_t k = 0; k < want2.size(); ++k)
      if (got2[k] != (uint8_t)want2[k]) ++bad;
    CHECK_EQ(bad, 0);
  }
  {  // PSRFITS: float path, rescaled to 8 bits (constant statistics over the first 10 s = all of it here)
    const std::string d = fixture("pf_split/");
    std::vector<float> all = test_util::read_floats(d + "all.expected");
    MultiFileFilterbank mf({d + "p2.sf", d + "p1.sf"}, plain, 0, 0);
    CHECK(mf.ordered_paths() == (std::vector<std::string>{d + "p1.sf", d + "p2.sf"}));
    CHECK(mf.input_format() == InputFormat::Psrfits);
    CHECK_NEAR(mf.chan_dm(), 52.0, 1e-9);
    CHECK_EQ(mf.out_nbits(), 8u);
    CHECK_EQ(mf.get_total_nsamps(), 32u);
    SigprocHeader h = mf.get_header();
    CHECK(h.fch1 > 0 && h.foff < 0);
    CHECK_NEAR(h.tsamp, TBIN, 1e-15);
    CHECK_EQ(h.nbits, 8);
    CHECK(read_all(mf, 0, 32, 7, 16) == rescaled(all, 16, 100000));

    MultiFileOptions ds;
    ds.downsamp = 2;
    MultiFileFilterbank mf2({d + "p1.sf", d + "p2.sf"}, ds, 0, 0);
    CHECK_NEAR(mf2.get_header().tsamp, 2 * TBIN, 1e-15);
    CHECK_EQ(mf2.get_total_nsamps(), 16u);
    CHECK(read_all(mf2, 0, 16, 5, 16) == rescaled(downsampled(all, 16, 2), 16, 50000));
  }
  {  // 32-bit SIGPROC goes through the float path to 8 bits
    const std::string d = fixture("split_f32/");
    MultiFileFilterbank mf({d + "p1.fil", d + "p2.fil", d + "p3.fil"}, plain, 0, 0);
    CHECK_EQ(mf.out_nbits(), 8u);
    CHECK(read_all(mf, 0, 30, 7, 16) == rescaled(floats_of(d + "whole.fil"), 16, (uint64_t)std::llround(10.0 / TSAMP)));
  }
  {  // review focus 4: more than INT_MAX samples joined -> suggest --downsamp
    auto two = [](unsigned downsamp) {
      std::vector<std::unique_ptr<InputSource>> s;
      const uint64_t n = 1200000000ull;
      s.emplace_back(new StubSource(n, 60000.0));
      s.emplace_back(new StubSource(n, 60000.0 + n * TSAMP / 86400.0));
      MultiFileOptions o;
      o.downsamp = downsamp;
      return MultiFileFilterbank(std::move(s), o, 0, 0).get_total_nsamps();
    };
    CHECK_THROWS(two(1), "--downsamp");
    CHECK_EQ(two(2), 1200000000u);
  }
  {  // a header-only file in a join is named; --downsamp larger than the whole input says so
    auto join = [](uint64_t n2, unsigned downsamp) {
      std::vector<std::unique_ptr<InputSource>> s;
      s.emplace_back(new StubSource(100, 60000.0));
      s.emplace_back(new StubSource(n2, 60000.0 + 100 * TSAMP / 86400.0));
      MultiFileOptions o;
      o.downsamp = downsamp;
      return MultiFileFilterbank(std::move(s), o, 0, 0).get_total_nsamps();
    };
    CHECK_THROWS(join(0, 1), "holds no data samples");
    CHECK_THROWS(join(0, 1), "stub60000000000");  // which file: the empty one, by path
    CHECK_THROWS(join(50, 200), "--downsamp 200 is more than the 150 samples");
    CHECK_EQ(join(50, 2), 75u);
  }
  {  // a word after -i that is not a file: named, with the reason it was taken as an input file
    const std::string a = fixture("sig_8bit.fil");
    CHECK_EQ(missing_input_message({a}), std::string());
    CHECK_EQ(missing_input_message({a, a}), std::string());
    const std::string one = missing_input_message({"nofile.fil"});
    CHECK(one.find("nofile.fil does not exist or cannot be read") != std::string::npos);
    CHECK(one.find("every word after -i") == std::string::npos);  // a single file: just say it is missing
    const std::string two = missing_input_message({a, "8"});
    CHECK(two.find("8 does not exist or cannot be read") != std::string::npos);
    CHECK(two.find("every word after -i that is not an option is read as an input file") != std::string::npos);
    // a missing file that looks like a path (a '/' or an extension) is just missing: no stray-word hint
    const std::string path = missing_input_message({a, "/no/such/dir/b.sf"});
    CHECK(path.find("/no/such/dir/b.sf does not exist or cannot be read") != std::string::npos);
    CHECK(path.find("every word after -i") == std::string::npos);
    CHECK(missing_input_message({a, "b.fil"}).find("every word after -i") == std::string::npos);
    CHECK(missing_input_message({a, "0.5"}).find("every word after -i") != std::string::npos);  // a number, not a file
  }
  {  // data too short to dedisperse: a message instead of an unsigned underflow deep in dedisp
    CHECK_EQ(too_short_for_dedispersion(1000, 999, 64e-6, 100), std::string());
    const std::string none = too_short_for_dedispersion(0, 0, 64e-6, 0);
    CHECK(none.find("no data samples") != std::string::npos);
    const std::string few = too_short_for_dedispersion(24, 1234, 64e-6, 202);
    CHECK(few.find("24 samples") != std::string::npos);
    CHECK(few.find("1234 samples") != std::string::npos);
    CHECK(few.find("DM 202") != std::string::npos);
    CHECK(few.find("--dm_end") != std::string::npos);
    CHECK(!too_short_for_dedispersion(1234, 1234, 64e-6, 202).empty());  // nothing left after the delay
  }
  {  // samples left over at the end by --downsamp are counted, so peasoup can say how many it drops
    auto dropped = [](unsigned downsamp) {
      std::vector<std::unique_ptr<InputSource>> s;
      s.emplace_back(new StubSource(150, 60000.0));
      MultiFileOptions o;
      o.downsamp = downsamp;
      return MultiFileFilterbank(std::move(s), o, 0, 0).dropped_input_samples();
    };
    CHECK_EQ(dropped(1), (uint64_t)0);
    CHECK_EQ(dropped(2), (uint64_t)0);
    CHECK_EQ(dropped(4), (uint64_t)2);
    CHECK_EQ(dropped(7), (uint64_t)3);
  }
  {  // killfile channel order: always counted from the highest frequency; inputs reversed on reading are named
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };
    MultiFileOptions plain;
    MultiFileFilterbank asc({fixture("sig_8bit_asc.fil")}, plain, 0, 0);
    CHECK(asc.reversed_paths() == std::vector<std::string>{fixture("sig_8bit_asc.fil")});
    MultiFileFilterbank desc({fixture("sig_8bit.fil")}, plain, 0, 0);
    CHECK(desc.reversed_paths().empty());
    const std::string note = killfile_order_note(1087.875, -0.53125, 1024, {});
    CHECK(has(note, "line 1 is the highest frequency, 1087.875 MHz"));
    CHECK(has(note, "line 1024 is the lowest, 544.406 MHz"));
    CHECK(!has(note, "tac"));
    const std::string rev = killfile_order_note(1087.875, -0.53125, 1024, {"/a/x.sf", "/a/y.sf"});
    CHECK(has(rev, "2 input file(s) store channels from low to high frequency"));
    CHECK(has(rev, "/a/x.sf"));
    CHECK(has(rev, "tac"));
  }
  {  // an option that does nothing for this input is an error that names the flag
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };
    auto opts = [](bool noscales, bool nooffsets, bool noweights, double rescale, bool cont) {
      MultiFileOptions o;
      o.psrfits.scales = !noscales;
      o.psrfits.offsets = !nooffsets;
      o.psrfits.weights = !noweights;
      o.rescale_interval_s = rescale;
      o.cont = cont;
      return o;
    };
    CHECK(inapplicable_input_option(opts(false, false, false, 0, false), 1, InputFormat::Sigproc, false).empty());
    CHECK(has(inapplicable_input_option(opts(true, false, false, 0, false), 1, InputFormat::Sigproc, false),
              "-noscales only applies to PSRFITS input"));
    CHECK(has(inapplicable_input_option(opts(false, true, false, 0, false), 1, InputFormat::Sigproc, false),
              "-nooffsets only applies to PSRFITS input"));
    CHECK(has(inapplicable_input_option(opts(false, false, true, 0, false), 1, InputFormat::Sigproc, false),
              "-noweights only applies to PSRFITS input"));
    CHECK(inapplicable_input_option(opts(true, true, true, 0, false), 1, InputFormat::Psrfits, true).empty());
    CHECK(has(inapplicable_input_option(opts(false, false, false, 10, false), 1, InputFormat::Sigproc, false),
              "--rescale_interval only applies"));
    CHECK(has(inapplicable_input_option(opts(false, false, false, 10, false), 1, InputFormat::Sigproc, false),
              "--requantise"));
    CHECK(inapplicable_input_option(opts(false, false, false, 10, false), 1, InputFormat::Psrfits, true).empty());
    CHECK(has(inapplicable_input_option(opts(false, false, false, 0, true), 1, InputFormat::Sigproc, false),
              "--cont only applies when joining several input files"));
    CHECK(inapplicable_input_option(opts(false, false, false, 0, true), 2, InputFormat::Sigproc, false).empty());
  }
  {  // the stock reader only for one descending 1-16-bit SIGPROC file with no reader options
    CHECK(use_stock_reader(1, 1, false, InputFormat::Sigproc, 8, -1.0));
    CHECK(use_stock_reader(1, 1, false, InputFormat::Sigproc, 2, -1.0));
    CHECK(!use_stock_reader(1, 1, false, InputFormat::Sigproc, 8, +1.0));  // ascending: reversed by the new reader
    CHECK(!use_stock_reader(1, 1, false, InputFormat::Sigproc, 32, -1.0));
    CHECK(!use_stock_reader(2, 1, false, InputFormat::Sigproc, 8, -1.0));
    CHECK(!use_stock_reader(1, 2, false, InputFormat::Sigproc, 8, -1.0));
    CHECK(!use_stock_reader(1, 1, true, InputFormat::Sigproc, 8, -1.0));
    CHECK(!use_stock_reader(1, 1, false, InputFormat::Psrfits, 8, -1.0));
  }
  return test_main_result();
}
