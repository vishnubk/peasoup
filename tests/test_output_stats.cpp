// Task 6: XML from the reader: add_header(SigprocHeader) and the input-reader elements in search_parameters.
#include <string>
#include <vector>

#include "data_types/candidates.hpp"
#include "data_types/filterbank.hpp"
#include "data_types/multifile.hpp"
#include "transforms/template_bank_reader.hpp"
#include "utils/cmdline.hpp"
#include "utils/output_stats.hpp"
#include "test_util.hpp"

using test_util::fixture;

static std::string block(const std::string& xml, const std::string& tag) {
  const size_t a = xml.find("<" + tag + ">"), b = xml.find("</" + tag + ">");
  if (a == std::string::npos || b == std::string::npos) return "";
  return xml.substr(a, b + tag.size() + 3 - a);
}

static CmdLineOptions parsed(std::vector<std::string> words) {
  words.insert(words.begin(), "peasoup");
  std::vector<char*> argv;
  for (auto& w : words) argv.push_back(&w[0]);
  CmdLineOptions a;
  read_cmdline_options(a, (int)words.size(), argv.data());
  return a;
}

int main() {
  {  // add_header(SigprocHeader) == add_header(filename)
    const std::string path = fixture("sig_8bit.fil");
    OutputFileWriter by_name, by_header;
    by_name.add_header(path);
    SigprocFilterbank fb(path, 0, 0);
    by_header.add_header(fb.get_header());
    CHECK(by_name.to_string() == by_header.to_string());
    CHECK(block(by_name.to_string(), "header_parameters").find("<nbits>8</nbits>") != std::string::npos);
  }
  const std::vector<std::string> order = {"input_format", "input_files", "downsamp", "cont", "requantise",
                                          "scales", "offsets", "weights", "rescale_interval"};
  {  // new path: input elements appended at the end of search_parameters
    const std::string d = fixture("pf_split/");
    CmdLineOptions args = parsed({"-i", d + "p2.sf", d + "p1.sf", "-noweights"});
    MultiFileOptions mo;
    mo.psrfits.weights = false;
    MultiFileFilterbank mf(args.infilenames, mo, 0, 0);
    OutputFileWriter w;
    w.add_input_parameters(mf, args);
    w.add_search_parameters(args, nullptr);
    const std::string sp = block(w.to_string(), "search_parameters");
    size_t last = sp.find("<template_bank_file>");
    CHECK(last != std::string::npos);
    for (const auto& tag : order) {  // each after the previous, all after the stock elements
      const size_t p = sp.find("<" + tag + ">");
      CHECK(p != std::string::npos && p > last);
      last = p;
    }
    const size_t end_last = sp.find("</rescale_interval>");
    CHECK(end_last != std::string::npos);
    CHECK(sp.find_first_not_of(" \t\n", end_last + 19) == sp.find("</search_parameters>"));
    const std::string files = block(sp, "input_files");
    CHECK_EQ(files.find(d + "p1.sf") < files.find(d + "p2.sf"), true);  // joined order
    size_t nfile = 0;
    for (size_t p = files.find("<file>"); p != std::string::npos; p = files.find("<file>", p + 1)) ++nfile;
    CHECK_EQ(nfile, (size_t)2);
    CHECK(sp.find("<input_format>PSRFITS</input_format>") != std::string::npos);
    CHECK(sp.find("<weights>0</weights>") != std::string::npos);
    CHECK(sp.find("<scales>1</scales>") != std::string::npos);
    CHECK(sp.find("<requantise>0</requantise>") != std::string::npos);
  }
  // SIGPROC on the new path: no PSRFITS-only switches; the rescale interval only when the data are rescaled
  auto sigproc_sp = [](const std::vector<std::string>& words, bool requantise) {
    const std::string d = fixture("split_8bit/");
    std::vector<std::string> w = {"-i", d + "p1.fil", d + "p2.fil"};
    w.insert(w.end(), words.begin(), words.end());
    CmdLineOptions args = parsed(w);
    MultiFileOptions mo;
    mo.requantise = requantise;
    MultiFileFilterbank mf(args.infilenames, mo, 0, 0);
    OutputFileWriter out;
    out.add_input_parameters(mf, args);
    out.add_search_parameters(args, nullptr);
    return block(out.to_string(), "search_parameters");
  };
  {
    const std::string sp = sigproc_sp({}, false);
    CHECK(sp.find("<input_format>SIGPROC</input_format>") != std::string::npos);
    CHECK(sp.find("<requantise>0</requantise>") != std::string::npos);
    for (const char* tag : {"<scales>", "<offsets>", "<weights>", "<rescale_interval>"})
      CHECK(sp.find(tag) == std::string::npos);
  }
  {
    const std::string sp = sigproc_sp({"--requantise", "--rescale_interval", "10"}, true);
    CHECK(sp.find("<requantise>1</requantise>") != std::string::npos);
    CHECK(sp.find("<rescale_interval>10</rescale_interval>") != std::string::npos);
    CHECK(sp.find("<scales>") == std::string::npos);
  }
  {  // stock reader: no new elements
    CmdLineOptions args = parsed({"-i", fixture("sig_8bit.fil")});
    OutputFileWriter w;
    w.add_search_parameters(args, nullptr);
    const std::string sp = block(w.to_string(), "search_parameters");
    for (const auto& tag : order) CHECK(sp.find("<" + tag + ">") == std::string::npos);
  }
  return test_main_result();
}
