#pragma once
#include "data_types/fourierseries.hpp"
#include "kernels/kernels.h"
#include "kernels/defaults.h"
#include "utils/utils.hpp"
#include <iostream>
#include <string>
#include <vector>
#include <iterator>
#include <algorithm>
#include <cmath>
#include <cstdint>

class Zapper {
private:
  bool d_mem_allocated;
  std::vector<float> birdies;
  std::vector<float> widths;
  float* d_birdies; //device memory
  float* d_widths; //device memory

  std::vector<std::string> split(std::string const &input) { 
    std::stringstream buffer(input);
    std::vector<std::string> ret;
    std::copy(std::istream_iterator<std::string>(buffer), 
              std::istream_iterator<std::string>(),
              std::back_inserter(ret));
    return ret;
  }
  
public:
  Zapper(std::string zaplist)
  {
    d_mem_allocated = false;
    append_from_file(zaplist);
  }
  
  void append_from_file(std::string zaplist){
    std::string line;
    std::ifstream infile(zaplist.c_str());
    ErrorChecker::check_file_error(infile, zaplist);
    while (std::getline(infile,line)){
      std::vector<std::string> split_line = split(line);
      if (split_line.size()>0){
	birdies.push_back(::atof(split_line[0].c_str()));
	widths.push_back(::atof(split_line[1].c_str()));
      }
    }
    infile.close();

    if (d_mem_allocated){
      Utils::device_free(d_birdies);
      Utils::device_free(d_widths);
    } else {
      Utils::device_malloc<float>(&d_birdies,birdies.size());
      Utils::device_malloc<float>(&d_widths,birdies.size());
      d_mem_allocated=true;
    }
    Utils::h2dcpy(d_birdies,&birdies[0],birdies.size());
    Utils::h2dcpy(d_widths,&widths[0],widths.size());

  }

  // fill is what zapped bins are set to.  1 + 0i (the default) sits at the median of a
  // dereddened spectrum, so the incoherent harmonic sum sees neither a dip nor a spike.
  // The coherent harmonic sum needs 0: a constant complex value has a constant phase, and
  // harmonics that all fall in zapped bins would add up as if they came from a pulsar.
  void zap(DeviceFourierSeries<cufftComplex>& fseries, cuComplex fill = make_cuComplex(1.0f, 0.0f)){
    float bin_width = fseries.get_bin_width();
    unsigned int nbins = fseries.get_nbins();
    zap(fseries.get_data(),bin_width,nbins,fill);
  }

  void zap(cufftComplex* fseries, float bin_width, unsigned int nbins,
           cuComplex fill = make_cuComplex(1.0f, 0.0f)){
    device_zap_birdies(fseries, d_birdies, d_widths,
                       bin_width, birdies.size(), nbins,
                       MAX_BLOCKS, MAX_THREADS, fill);
  }

  // How many of the bins lo, lo + stride, ... (n of them) the list zaps, with the bin
  // arithmetic of the zap kernel; and how many zap intervals reach into that range.
  long count_zapped(int64_t lo, int64_t stride, long n, float bin_width, unsigned int nbins,
                    long* nintervals = nullptr) const {
    long count = 0, touched = 0;
    const int64_t last = lo + (n - 1) * stride;
    for (size_t i = 0; i < birdies.size(); i++) {
      int64_t low = (int64_t) std::floor((birdies[i] - widths[i]) / bin_width);
      int64_t high = (int64_t) std::ceil((birdies[i] + widths[i]) / bin_width);
      if (low < 0) low = 0;
      if (low >= (int64_t) nbins) continue;
      if (high >= (int64_t) nbins) high = nbins - 1;
      // sample indices j with low <= lo + j*stride < high
      const int64_t a = std::max<int64_t>(0, (low - lo + stride - 1) / stride);
      const int64_t b = std::min<int64_t>(n, high > lo ? (high - lo + stride - 1) / stride : 0);
      if (b > a) count += b - a;
      if (high > lo && low <= last) touched++;
    }
    if (nintervals) *nintervals = touched;
    return count;
  }
    
};
