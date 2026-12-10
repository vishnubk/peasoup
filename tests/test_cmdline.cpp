// Task 1: command-line options for the input reader (multi-file -i, PRESTO-style flags).
#include <sys/wait.h>
#include <unistd.h>

#include <string>
#include <vector>

#include "test_util.hpp"
#include "utils/cmdline.hpp"

static bool parse(CmdLineOptions& a, std::vector<std::string> words) {
  words.insert(words.begin(), "peasoup");
  std::vector<char*> argv;
  for (auto& w : words) argv.push_back(&w[0]);
  argv.push_back(nullptr);
  return read_cmdline_options(a, (int)words.size(), argv.data());
}

// Runs the parse in a child so a TCLAP exit() cannot end the test run. Returns 0 if parse returned true,
// 3 if it returned false, otherwise the child's exit status (e.g. 1 from TCLAP's own error exit).
static int parse_status(std::vector<std::string> words) {
  pid_t pid = fork();
  if (pid == 0) {
    CmdLineOptions a;
    bool ok = parse(a, words);
    _exit(ok ? 0 : 3);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// As parse_status, but returns what the parse wrote to stderr.
static std::string parse_stderr(std::vector<std::string> words) {
  int fd[2];
  if (pipe(fd) != 0) return "pipe failed";
  pid_t pid = fork();
  if (pid == 0) {
    close(fd[0]);
    dup2(fd[1], 2);
    CmdLineOptions a;
    bool ok = parse(a, words);
    _exit(ok ? 0 : 3);
  }
  close(fd[1]);
  std::string out;
  char buf[512];
  for (ssize_t n; (n = read(fd[0], buf, sizeof buf)) > 0;) out.append(buf, (size_t)n);
  close(fd[0]);
  int status = 0;
  waitpid(pid, &status, 0);
  return out;
}

int main() {
  {  // single file: defaults
    CmdLineOptions a;
    CHECK(parse(a, {"-i", "a.fil"}));
    CHECK_EQ(a.infilename, std::string("a.fil"));
    CHECK_EQ(a.infilenames.size(), (size_t)1);
    CHECK_EQ(a.infilenames[0], std::string("a.fil"));
    CHECK_EQ(a.downsamp, 1u);
    CHECK(!a.cont);
    CHECK(!a.noscales);
    CHECK(!a.nooffsets);
    CHECK(!a.noweights);
    CHECK(!a.requantise);
    CHECK(!a.cdm_given);
    CHECK_EQ(a.rescale_interval, 0.0);
  }
  {  // several files in order + PRESTO-style single-dash flags
    CmdLineOptions a;
    CHECK(parse(a, {"-i", "a.sf", "b.sf", "c.sf", "-downsamp", "4", "-cont", "-noweights"}));
    CHECK_EQ(a.infilenames.size(), (size_t)3);
    if (a.infilenames.size() == 3) {
      CHECK_EQ(a.infilenames[0], std::string("a.sf"));
      CHECK_EQ(a.infilenames[1], std::string("b.sf"));
      CHECK_EQ(a.infilenames[2], std::string("c.sf"));
    }
    CHECK_EQ(a.infilename, std::string("a.sf"));
    CHECK_EQ(a.downsamp, 4u);
    CHECK(a.cont);
    CHECK(a.noweights);
    CHECK(!a.noscales);
    CHECK(!a.nooffsets);
  }
  {  // double-dash spellings and the remaining options
    CmdLineOptions a;
    CHECK(parse(a, {"-i", "a.sf", "--downsamp", "2", "--noscales", "--nooffsets", "--rescale_interval", "10",
                    "--requantise"}));
    CHECK_EQ(a.downsamp, 2u);
    CHECK(a.noscales);
    CHECK(a.nooffsets);
    CHECK_EQ(a.rescale_interval, 10.0);
    CHECK(a.requantise);
  }
  {  // -d stays the time-series dump directory
    CmdLineOptions a;
    CHECK(parse(a, {"-i", "a.fil", "-d", "/tmp/x"}));
    CHECK_EQ(a.timeseries_dump_dir, std::string("/tmp/x"));
    CHECK_EQ(a.downsamp, 1u);
    CHECK_EQ(a.infilenames.size(), (size_t)1);
  }
  {  // --cdm given / not given
    CmdLineOptions a;
    CHECK(parse(a, {"-i", "a.sf", "--cdm", "52"}));
    CHECK(a.cdm_given);
    CHECK_EQ(a.cdm, 52.0f);
    CmdLineOptions b;
    CHECK(parse(b, {"-i", "a.sf"}));
    CHECK(!b.cdm_given);
  }
  // -scloffs is not an option (PRESTO convention: scales applied by default) -> parse returns false
  CHECK_EQ(parse_status({"-i", "a.sf", "-scloffs"}), 3);
  CHECK_EQ(parse_status({"-i", "a.sf", "b.sf", "--not_an_option"}), 3);
  CHECK_EQ(parse_status({"-i", "a.sf", "-downsamp", "0"}), 3);  // a factor of 0 is meaningless
  CHECK_EQ(parse_status({"-i", "a.sf", "--downsamp", "-1"}), 3);  // not wrapped to 4294967295
  CHECK_EQ(parse_status({"-i", "a.sf", "-downsamp", "-3"}), 3);
  CHECK_EQ(parse_status({"-i", "a.sf", "--downsamp", "5000000000"}), 3);
  CHECK(parse_stderr({"-i", "a.sf", "--downsamp", "5000000000"}).find("at most 4294967295") != std::string::npos);
  CHECK(parse_stderr({"-i", "a.sf", "--downsamp", "0"}).find("1 or more") != std::string::npos);
  CHECK_EQ(parse_status({"-i", "a.sf", "--rescale_interval", "-1"}), 3);
  // normalise_presto_style_args maps exactly the five PRESTO flags and leaves everything else alone
  {
    std::vector<std::string> w = {"peasoup", "-downsamp", "4", "-cont", "-noscales", "-nooffsets", "-noweights",
                                  "-d", "x", "-cdm", "--cont", "-downsampX"};
    std::vector<char*> argv;
    for (auto& s : w) argv.push_back(&s[0]);
    auto out = normalise_presto_style_args((int)w.size(), argv.data());
    std::vector<std::string> want = {"peasoup", "--downsamp", "4", "--cont", "--noscales", "--nooffsets",
                                     "--noweights", "-d", "x", "-cdm", "--cont", "-downsampX"};
    CHECK(out == want);
  }
  return test_main_result();
}
