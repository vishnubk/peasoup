// Minimal unit-test helpers for peasoup host-side code (no framework dependency).
// Each test file is one int main() that ends with `return test_main_result();`.
#pragma once
#include <cmath>
#include <cstdio>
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

inline int test_main_result() {
  std::fprintf(stderr, "%d checks, %d failures\n", test_util::checks(), test_util::failures());
  return test_util::failures() == 0 ? 0 : 1;
}
