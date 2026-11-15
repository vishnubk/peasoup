#pragma once
// Coherent harmonic re-scoring of spectrum peaks ("Fourier-domain folding"), xml_candidate_study / sigma_ranking.
#include <vector>
#include <cmath>
#include "data_types/candidates.hpp"
#include "data_types/fourierseries.hpp"
#include "kernels/kernels.h"
#include "utils/utils.hpp"

class CoherentRescorer {
private:
  int H;
  float search_bins;
  int capacity;
  double* d_r0;
  float* d_out;
  std::vector<double> h_r0;
  std::vector<float> h_out;
  void ensure(int n) {
    if (n <= capacity) return;
    if (capacity > 0) { cudaFree(d_r0); cudaFree(d_out); }
    capacity = std::max(n, 2 * capacity);
    cudaMalloc((void**)&d_r0, sizeof(double) * capacity);
    cudaMalloc((void**)&d_out, sizeof(float) * capacity);
  }
public:
  CoherentRescorer(int H = 60, float search_bins = 1.0f) : H(H), search_bins(search_bins), capacity(0), d_r0(0), d_out(0) {}
  // spectrum: complex Fourier series of the (dereddened, possibly resampled) time series for this DM/acc trial
  void rescore(DeviceFourierSeries<cufftComplex>& spectrum, std::vector<Candidate>& cands) {
    int n = cands.size();
    if (n == 0) return;
    ensure(n);
    long nbins = spectrum.get_nbins();
    double bw = spectrum.get_bin_width();
    float meanpow = device_mean_power(spectrum.get_data(), 10, nbins);
    float norm = meanpow > 0 ? 1.0f / sqrtf(meanpow) : 1.0f;
    h_r0.resize(n); h_out.resize(n);
    for (int i = 0; i < n; i++) h_r0[i] = (double) cands[i].freq / bw;
    cudaMemcpy(d_r0, &h_r0[0], sizeof(double) * n, cudaMemcpyHostToDevice);
    device_coherent_rescore(spectrum.get_data(), nbins, norm, d_r0, n, H, search_bins, d_out);
    cudaMemcpy(&h_out[0], d_out, sizeof(float) * n, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) cands[i].coh_snr = h_out[i];
  }
  virtual ~CoherentRescorer() { if (capacity > 0) { cudaFree(d_r0); cudaFree(d_out); } }
};
