/*
  open_source.hpp  (feat/psrfits-input)

  open_source(): sniff the file and construct the matching InputSource.
*/
#pragma once
#include <memory>
#include <stdexcept>
#include <string>

#include "data_types/input_source.hpp"
#include "data_types/sigproc_source.hpp"

inline std::unique_ptr<InputSource> open_source(const std::string& path, const PsrfitsOptions& opts) {
  switch (sniff_format(path)) {
    case InputFormat::Sigproc:
      return std::unique_ptr<InputSource>(new SigprocSource(path));
    case InputFormat::Psrfits:
      throw std::runtime_error("PSRFITS input is not available in this build: " + path);
  }
  throw std::runtime_error("unrecognised input format: " + path);
}
