#pragma once
#include "transforms/ffter.hpp"
#include "data_types/fourierseries.hpp"
#include "kernels/kernels.h"
#include "kernels/defaults.h"
#include "utils/utils.hpp"
#include "utils/exceptions.hpp"
#include <iostream>
#include <algorithm>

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
  // acceleration search can recover it.  So from 2, 5 and 20 Hz upwards the baseline uses
  // blocks of 625, 3125 and 15625 bins.  A block is never used below ten block widths, so
  // that on short FFTs the baseline still follows the spectral colour.  Below the first
  // switch the baseline is the default one.
  void widen_baseline(float bin_width, int start)
  {
    const unsigned int block[nwide] = {625, 3125, 15625};
    const float from_freq[nwide] = {2.0f, 5.0f, 20.0f};
    const float* finer = median_125;
    long pos = start;
    for (int i = 0; i < nwide; i++) {
      pos = std::max(pos, std::max((long) (from_freq[i]/bin_width), 10L * block[i]));
      if (pos >= (long) size) break;
      if (!median_wide[i]) Utils::device_malloc(&median_wide[i], size/block[i]);
      median_scrunch5(finer, size/(block[i]/5), median_wide[i]);
      linear_stretch(median_wide[i], size/block[i], intermediate, size);
      Utils::d2dcpy(median+pos, intermediate+pos, size-pos);
      finer = median_wide[i];
    }
  }
  
  void deredden(DeviceFourierSeries<cufftComplex>& spectrum){
    device_divide_c_by_f(spectrum.get_data(),median,spectrum.get_nbins(),MAX_BLOCKS,MAX_THREADS);
  }
  
};
