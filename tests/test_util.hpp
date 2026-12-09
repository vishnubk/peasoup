// Minimal unit-test helpers for peasoup host-side code (no framework dependency).
// Each test file is one int main() that ends with `return test_main_result();`.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <sstream>
#include <string>

namespace test_util {
inline int& failures() { static int n = 0; return n; }
inline int& checks() { static int n = 0; return n; }
inline void fail(const char* file, int line, const std::string& msg) {
  ++failures();
  std::fprintf(stderr, "%s:%d: FAIL: %s\n", file, line, msg.c_str());
}
template <typename T> std::string str(const T& v) { std::ostringstream o; o.precision(17); o << v; return o.str(); }
inline std::string str(unsigned char v) { return std::to_string((unsigned)v); }
inline std::string str(signed char v) { return std::to_string((int)v); }
}  // namespace test_util

#define CHECK(cond) do { ++test_util::checks(); \
  if (!(cond)) test_util::fail(__FILE__, __LINE__, "CHECK(" #cond ")"); } while (0)

#define CHECK_EQ(a, b) do { ++test_util::checks(); auto _va = (a); auto _vb = (b); \
  if (!(_va == _vb)) test_util::fail(__FILE__, __LINE__, "CHECK_EQ(" #a ", " #b "): " + \
    test_util::str(_va) + " != " + test_util::str(_vb)); } while (0)

#define CHECK_NEAR(a, b, tol) do { ++test_util::checks(); double _va = (a), _vb = (b); \
  if (!(std::fabs(_va - _vb) <= (tol))) test_util::fail(__FILE__, __LINE__, "CHECK_NEAR(" #a ", " #b ", " #tol "): " + \
    test_util::str(_va) + " vs " + test_util::str(_vb)); } while (0)

// Passes only if expr throws a std::exception whose what() contains substring.
#define CHECK_THROWS(expr, substring) do { ++test_util::checks(); bool _thrown = false; \
  try { (void)(expr); } catch (const std::exception& _e) { _thrown = true; \
    if (std::string(_e.what()).find(substring) == std::string::npos) \
      test_util::fail(__FILE__, __LINE__, "CHECK_THROWS(" #expr "): message '" + std::string(_e.what()) + \
        "' lacks '" + std::string(substring) + "'"); } \
  catch (...) { _thrown = true; test_util::fail(__FILE__, __LINE__, "CHECK_THROWS(" #expr "): non-std exception"); } \
  if (!_thrown) test_util::fail(__FILE__, __LINE__, "CHECK_THROWS(" #expr "): nothing thrown"); } while (0)

// ---- fixture helpers (fixtures live in tests/fixtures/out; tests run from ./tests) ----
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace test_util {
inline std::string fixture(const std::string& name) { return "fixtures/out/" + name; }

inline std::vector<unsigned char> read_bytes(const std::string& path, size_t offset = 0, size_t n = (size_t)-1) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("test: cannot open " + path);
  f.seekg(0, std::ios::end);
  size_t size = f.tellg();
  if (offset > size) offset = size;
  if (n > size - offset) n = size - offset;
  std::vector<unsigned char> out(n);
  f.seekg(offset);
  f.read(reinterpret_cast<char*>(out.data()), n);
  return out;
}

inline std::vector<float> read_floats(const std::string& path) {
  auto b = read_bytes(path);
  std::vector<float> out(b.size() / sizeof(float));
  std::memcpy(out.data(), b.data(), out.size() * sizeof(float));
  return out;
}

// Value of "key" in a flat JSON object written by make_fixtures.py (numbers and plain strings only).
inline std::string json_raw(const std::string& path, const std::string& key) {
  auto b = read_bytes(path);
  std::string s(b.begin(), b.end());
  size_t p = s.find("\"" + key + "\":");
  if (p == std::string::npos) throw std::runtime_error("test: no key " + key + " in " + path);
  p = s.find_first_not_of(" ", p + key.size() + 3);
  if (s[p] == '"') return s.substr(p + 1, s.find('"', p + 1) - p - 1);
  return s.substr(p, s.find_first_of(",}\n", p) - p);
}
inline double json_num(const std::string& path, const std::string& key) { return std::stod(json_raw(path, key)); }
inline std::string json_str(const std::string& path, const std::string& key) { return json_raw(path, key); }

// Element-wise float comparison; reports the first mismatch only.
inline bool floats_match(const float* got, const std::vector<float>& want, double tol, std::string& why) {
  for (size_t k = 0; k < want.size(); ++k)
    if (!(std::fabs((double)got[k] - (double)want[k]) <= tol * (1.0 + std::fabs((double)want[k])))) {
      why = "index " + std::to_string(k) + ": got " + str(got[k]) + " want " + str(want[k]);
      return false;
    }
  return true;
}
}  // namespace test_util

#define CHECK_FLOATS(got_ptr, want_vec, tol) do { ++test_util::checks(); std::string _why; \
  if (!test_util::floats_match((got_ptr), (want_vec), (tol), _why)) \
    test_util::fail(__FILE__, __LINE__, "CHECK_FLOATS(" #got_ptr "): " + _why); } while (0)

inline int test_main_result() {
  std::fprintf(stderr, "%d checks, %d failures\n", test_util::checks(), test_util::failures());
  return test_util::failures() == 0 ? 0 : 1;
}
