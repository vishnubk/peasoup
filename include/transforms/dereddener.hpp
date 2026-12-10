#pragma once
#include "transforms/ffter.hpp"
#include "data_types/fourierseries.hpp"
#include "kernels/kernels.h"
#include "kernels/defaults.h"
#include "utils/utils.hpp"
#include "utils/exceptions.hpp"
#include <iostream>
#include <algorithm>
#include <utility>
#include <vector>

class Dereddener {
private:
  unsigned int size;
  float boundary_5_freq;
  float boundary_25_freq;
  float* median_5;
  float* median_25;
  float* median_125;
  float* median;
  float* intermediate;
  // Coarser medians for the wide windows, allocated on first use (see widen_baseline).
  static const int nwide = 3;
  float* median_wide[nwide];
  static unsigned int wide_window(int i) {
    const unsigned int bins[nwide] = {625, 3125, 15625};
    return bins[i];
  }

public:
  Dereddener(unsigned int size)
    :size(size)
  {
    Utils::device_malloc(&intermediate,size);
    Utils::device_malloc(&median,size);
    Utils::device_malloc(&median_5,size/5);
    Utils::device_malloc(&median_25,size/5/5);
    Utils::device_malloc(&median_125,size/5/5/5);
    for (int i = 0; i < nwide; i++) median_wide[i] = nullptr;
  }
  
  virtual ~Dereddener()
  {
    Utils::device_free(median);
    Utils::device_free(median_5);
    Utils::device_free(median_25);
    Utils::device_free(median_125);
    Utils::device_free(intermediate);
    for (int i = 0; i < nwide; i++)
      if (median_wide[i]) Utils::device_free(median_wide[i]);
  }

  void calculate_median(DevicePowerSpectrum<float>& powers, 
			float boundary_5_freq=0.05,
			float boundary_25_freq=0.5,
			bool wide_windows=false)
  {
    if (powers.get_nbins()!=size)
      ErrorChecker::throw_error("Bad data length given to running_median()");
  
    int pos5  = (int) (boundary_5_freq/powers.get_bin_width());
    int pos25 = (int) (boundary_25_freq/powers.get_bin_width());
    median_scrunch5(powers.get_data(),size,median_5);
    median_scrunch5(median_5,size/5,median_25);
    median_scrunch5(median_25,size/5/5,median_125);
    
    linear_stretch(median_5,size/5,intermediate,size);
    Utils::d2dcpy(median,intermediate,pos5);
    
    linear_stretch(median_25,size/5/5,intermediate,size);
    Utils::d2dcpy(median+pos5,intermediate+pos5,pos25);
    
    linear_stretch(median_125,size/5/5/5,intermediate,size);
    Utils::d2dcpy(median+pos25,intermediate+pos25,size-pos25);

    if (wide_windows) widen_baseline(powers.get_bin_width(), pos25);
  }

  // --wide_deredden.  Above a few Hz the spectrum is close to flat, and there a 125-bin
  // median is a poor baseline: it scatters by about 7% from block to block, and since every
  // bin is divided by it, that scatter costs about 1% S/N and roughly doubles the number of
  // noise peaks above a 6-sigma threshold.  A binary pulsar whose power drifts over hundreds
  // of bins also lifts a 125-bin median under itself and is partly divided away before the
  // acceleration search can recover it.  So the baseline uses blocks of 625, 3125 and 15625
  // bins from the bins wide_starts gives.  Below the first of them it is the default one.
  // Each block's median is placed at the block's centre.  (linear_stretch, which the default
  // windows use, places it at the block's start, so the baseline at a bin is the level half a
  // block above it: 7812 bins for a 15625-bin block, about 1 Hz at 2^26, which on a spectrum
  // whose amplitude falls as 1/f puts the baseline 4.6% low just above 20 Hz.)
  void widen_baseline(float bin_width, int start)
  {
    const std::vector<long> pos = wide_starts(size, bin_width, start);
    const float* finer = median_125;
    for (int i = 0; i < nwide && pos[i] < (long) size; i++) {
      const unsigned int block = wide_window(i);
      if (!median_wide[i]) Utils::device_malloc(&median_wide[i], size/block);
      median_scrunch5(finer, size/(block/5), median_wide[i]);
      centred_stretch(median_wide[i], size/block, block, intermediate, size);
      Utils::d2dcpy(median+pos[i], intermediate+pos[i], size-pos[i]);
      finer = median_wide[i];
    }
  }

  // First bin of each wide window size, for nbins bins of width bin_width whose 125-bin
  // windows start at bin start: from 2, 5 and 20 Hz, but never below ten window widths, so
  // that on a short FFT the baseline still follows the spectral colour (for a 600 s FFT the
  // switches are at 10.4, 52 and 260 Hz).  nbins means the size is not used.
  static std::vector<long> wide_starts(unsigned int nbins, float bin_width, long start)
  {
    const float from_freq[nwide] = {2.0f, 5.0f, 20.0f};
    std::vector<long> pos(nwide);
    long p = start;
    for (int i = 0; i < nwide; i++) {
      p = std::max(p, std::max((long) (from_freq[i]/bin_width), 10L * wide_window(i)));
      pos[i] = std::min(p, (long) nbins);
    }
    return pos;
  }

  // The window sizes --wide_deredden uses and the frequency each starts at, computed as
  // calculate_median does; sizes that do not fit below nbins are left out.
  static std::vector<std::pair<unsigned int, double>> wide_switches(unsigned int nbins, float bin_width,
                                                                    float boundary_25_freq)
  {
    const std::vector<long> pos = wide_starts(nbins, bin_width, (int) (boundary_25_freq/bin_width));
    std::vector<std::pair<unsigned int, double>> out;
    for (int i = 0; i < nwide && pos[i] < (long) nbins; i++)
      out.push_back(std::make_pair(wide_window(i), pos[i] * (double) bin_width));
    return out;
  }

  void deredden(DeviceFourierSeries<cufftComplex>& spectrum){
    device_divide_c_by_f(spectrum.get_data(),median,spectrum.get_nbins(),MAX_BLOCKS,MAX_THREADS);
  }
  
};
