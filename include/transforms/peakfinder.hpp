#pragma once
#include <iostream>
#include "data_types/candidates.hpp"
#include "data_types/fourierseries.hpp"
#include "kernels/kernels.h"
#include <thrust/device_vector.h>
#include "utils/utils.hpp"
#include <cmath>
#include <algorithm>
#include "utils/sigma_table.hpp"

class PeakFinder {
private:
  float threshold; //Sigma threshold
  float min_freq;
  float max_freq;
  int min_gap; //The minimum gap between adjacent peaks such that the are considered unique
  unsigned int max_cands; //This value is hardcoded (could cause segfault)
  std::vector<int> idxs;
  std::vector<float> snrs;
  std::vector<int> peakidxs;
  std::vector<float> peaksnrs;
  std::vector<float> peakfreqs;
  std::vector<float> peaksigmas;
  float min_sigma;      // <=0: disabled (use raw threshold only)
  bool rank_by_sigma;
  bool sigma_trials;
  thrust::device_vector<int> d_idxs;
  thrust::device_vector<float> d_snrs;
  cached_allocator allocator;
  
  int identify_unique_peaks(unsigned int count)
  {
    int ii;
    float cpeak;
    int cpeakidx;
    int lastidx= -1 * min_gap;
    int npeaks=0;
    ii=0;

    while (ii<count){
      cpeak=snrs[ii];
      cpeakidx=idxs[ii];
      lastidx=idxs[ii];
      ii++;

      while (ii<count && (idxs[ii]-lastidx) < min_gap){
        if (snrs[ii]>cpeak)
	  {                                                                                
	    cpeak=snrs[ii];
	    cpeakidx=idxs[ii];
	    lastidx=idxs[ii];
	  }
        ii++;
      }
      peakidxs[npeaks]=cpeakidx;
      peaksnrs[npeaks]=cpeak;
      npeaks++;
    }
    return npeaks;
  }

public:
  PeakFinder(float threshold, float min_freq, float max_freq, unsigned int size, int min_gap=30)
    :threshold(threshold), min_freq(min_freq), 
     max_freq(max_freq),min_gap(min_gap),max_cands(100000),
     min_sigma(0.0),rank_by_sigma(false),sigma_trials(false)
  {
    idxs.resize(max_cands);
    snrs.resize(max_cands);
    peakidxs.resize(max_cands);
    peaksnrs.resize(max_cands);
    peakfreqs.resize(max_cands);
    peaksigmas.resize(max_cands);
    d_idxs.resize(size);
    d_snrs.resize(size);
  }

  void set_sigma_options(float min_sigma_, bool rank_by_sigma_, bool sigma_trials_){
    min_sigma = min_sigma_; rank_by_sigma = rank_by_sigma_; sigma_trials = sigma_trials_;
  }

  float level_threshold(int nh){
    if (min_sigma <= 0) return threshold;
    return std::max(threshold, SigmaTable::snr_for_sigma(min_sigma, nh, sigma_trials));
  }

  void find_candidates(HarmonicSums<float>& sums, SpectrumCandidates& cands){
    for (int ii=0;ii<sums.size();ii++)
      find_candidates(*sums[ii],cands);
  }
  
  void find_candidates(DevicePowerSpectrum<float>& pspec, SpectrumCandidates& cands){
    int size = pspec.get_nbins();
    float nyquist = pspec.get_bin_width()*size;
    int orig_size = 2.0*(size-1.0);
    int nh = pspec.get_nh();
    int max_bin = (int)((max_freq/pspec.get_bin_width())*pow(2.0,nh));
    int start_idx = (int)(orig_size*(min_freq/nyquist)*pow(2.0,nh));
    int count = device_find_peaks(std::min(size,max_bin),
                                  start_idx, pspec.get_data(),
                                  level_threshold(nh), &idxs[0], &snrs[0],
				  d_idxs,d_snrs,allocator);
    int npeaks = identify_unique_peaks(count);
    float factor = 1.0/size*nyquist/pow(2.0,(float)nh);
    for (int ii=0;ii<npeaks;ii++){
      peakfreqs[ii] = peakidxs[ii]*factor;
      peaksigmas[ii] = rank_by_sigma ? SigmaTable::sigma(peaksnrs[ii], nh, sigma_trials) : peaksnrs[ii];
    }
    cands.append(&peaksnrs[0],&peaksigmas[0],&peakfreqs[0],nh,npeaks);
  }
};
