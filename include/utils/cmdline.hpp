#pragma once
#include <tclap/CmdLine.h>
#include <string>
#include <iostream>
#include <vector>
#include <ctime>

struct CmdLineOptions {
  std::string infilename;
  std::string outdir;
  std::string killfilename;
  std::string zapfilename;
  int max_num_threads;
  unsigned int size;
  float cdm;
  float dm_start;
  float dm_end;
  float dm_tol;
  float dm_pulse_width;
  std::string dm_file;
  int dedisp_gulp;
  float host_ram_limit_gb;
  float acc_start;
  float acc_end;
  float acc_tol;
  float acc_pulse_width;
  float boundary_5_freq;
  float boundary_25_freq;
  int nharmonics;
  int npdmp;
  int limit;
  float min_snr;
  float min_freq;
  float max_freq;
  int max_harm;
  float freq_tol;
  bool verbose;
  bool progress_bar;
  long  start_sample;
  long nsamples;
  std::string timeseries_dump_dir;
  bool no_search;
  bool distill_circular_orbit_cands;
  bool single_precision_harmonic_sums;
  bool no_deredden;
  bool exact_resampler;
  std::string keplerian_tb_file;
  // xml_candidate_study additions
  float min_sigma;
  bool rank_by_sigma;
  bool sigma_trials;
  bool coherent;
  int coh_nharms;
  bool rank_by_coherent;
  float min_coh_snr;
  // ---- input reader (feat/psrfits-input) ----
  std::vector<std::string> infilenames; // -i FILE [FILE ...] (SIGPROC or PSRFITS); infilename == infilenames[0]
  bool cont;                // join files even when not contiguous in time (dspsr -cont, PulsarX --cont)
  unsigned downsamp;        // PRESTO -downsamp: add this many samples together (1 = none)
  bool noscales;            // PRESTO -noscales:  ignore PSRFITS DAT_SCL
  bool nooffsets;           // PRESTO -nooffsets: ignore PSRFITS DAT_OFFS
  bool noweights;           // PRESTO -noweights: ignore PSRFITS DAT_WTS
  double rescale_interval;  // s; 0 = per-channel mean/sigma measured once over the first 10 s and held
  bool requantise;          // force the float -> 8-bit path even for 1-16 bit SIGPROC input (testing)
  bool cdm_given;           // --cdm was on the command line (else PSRFITS CHAN_DM is used)
};

struct FFACmdLineOptions {
  std::string infilename;
  std::string outfilename;
  std::string killfilename;
  int max_num_threads;
  unsigned int nstreams;
  float dm_start;
  float dm_end;
  float dm_tol;
  float dm_pulse_width;
  float p_start;
  float p_end;
  float min_dc;
  bool verbose;
  bool progress_bar;
};


std::string get_utc_str()
{
  char buf[128];
  std::time_t t = std::time(NULL);
  std::strftime(buf, 128, "./%Y-%m-%d-%H:%M_peasoup/", std::gmtime(&t));
  return std::string(buf);
}

std::string get_default_ffa_output_filename()
{
  char buf[128];
  std::time_t t = std::time(NULL);
  std::strftime(buf, 128, "%Y-%m-%d-%H:%M_ffaster.output", std::gmtime(&t));
  return std::string(buf);
}

// PRESTO spells these with one dash; TCLAP needs two for long names. Exactly these five words are rewritten;
// every other argument (including -d, -k, ...) is passed through unchanged.
inline std::vector<std::string> normalise_presto_style_args(int argc, char** argv)
{
  static const char* presto_flags[] = {"-downsamp", "-cont", "-noscales", "-nooffsets", "-noweights"};
  std::vector<std::string> out;
  out.reserve(argc);
  for (int i = 0; i < argc; ++i) {
    std::string word(argv[i]);
    for (const char* flag : presto_flags)
      if (word == flag) { word = "-" + word; break; }
    out.push_back(word);
  }
  return out;
}

bool read_cmdline_options(CmdLineOptions& args, int argc, char **argv)
{
  try
    {
      TCLAP::CmdLine cmd("Peasoup - a GPU pulsar search pipeline that performs Polynomial and Keplerian parameter searches", ' ', "2.0");

      TCLAP::ValueArg<std::string> arg_infilename("i", "inputfile",
						  "Input file(s), SIGPROC filterbank or PSRFITS search mode; several are joined in start-time order (see --cont)",
                                                  true, "", "string", cmd);

      TCLAP::ValueArg<std::string> arg_outdir("o", "outdir",
					      "The output directory",
					      false, get_utc_str(), "string",cmd);

      TCLAP::ValueArg<std::string> arg_killfilename("k", "killfile",
						    "Channel mask: one line per channel, 1 = keep, 0 = zap. Line 1 is the HIGHEST "
						    "frequency for every input (as in digifil filterbanks); MeerKAT PSRFITS store low "
						    "to high, so reverse a mask made in their channel order (tac). peasoup prints the "
						    "frequencies of lines 1 and N",
						    false, "", "string",cmd);

      TCLAP::ValueArg<std::string> arg_zapfilename("z", "zapfile",
                                                   "Birdie list file",
                                                   false, "", "string",cmd);

      TCLAP::ValueArg<int> arg_max_num_threads("t", "num_threads",
                                               "The number of GPUs to use",
                                               false, 14, "int", cmd);

      TCLAP::ValueArg<int> arg_limit("", "limit",
				     "upper limit on number of candidates to write out",
				     false, 1000, "int", cmd);

      TCLAP::ValueArg<size_t> arg_size("", "fft_size",
                                       "Transform size to use (defaults to lower power of two)",
                                       false, 0, "size_t", cmd);

      TCLAP::ValueArg<std::string> arg_dm_file("", "dm_file",
                                          "filename with dm list",
                                          false, "none", "string", cmd);
      TCLAP::ValueArg<float> arg_cdm("", "cdm",
                                          "Coherent DM of filterbank file",
                                          false, 0.0, "float", cmd);
      TCLAP::ValueArg<float> arg_dm_start("", "dm_start",
                                          "First DM to dedisperse to",
                                          false, 0.0, "float", cmd);

      TCLAP::ValueArg<float> arg_dm_end("", "dm_end",
                                        "Last DM to dedisperse to",
                                        false, 0.0, "float", cmd);

      TCLAP::ValueArg<float> arg_dm_tol("", "dm_tol",
                                        "DM smearing tolerance (1.11=10%)",
                                        false, 1.11, "float",cmd);

      TCLAP::ValueArg<float> arg_dm_pulse_width("", "dm_pulse_width",
                                                "Minimum pulse width for which dm_tol is valid",
                                                false, 64.0, "float (us)",cmd);

      TCLAP::ValueArg<float> arg_host_ram_limit_gb("", "ram_limit_gb",
                                                "The maximum host RAM to be used during processing. Default: 20GB (affects the number of file reads to be made during dedispersion)",
                                                false, 20.0, "float", cmd);

      TCLAP::ValueArg<int> arg_dedisp_gulp("", "dedisp_gulp",
                                                "Number of samples to read at a time during dedispersion, default: 1 million",
                                                false, 1e6, "int", cmd);

      TCLAP::ValueArg<float> arg_acc_start("", "acc_start",
					   "First acceleration to resample to",
					   false, 0.0, "float", cmd);

      TCLAP::ValueArg<float> arg_acc_end("", "acc_end",
					 "Last acceleration to resample to",
					 false, 0.0, "float", cmd);

      TCLAP::ValueArg<float> arg_acc_tol("", "acc_tol",
					 "Acceleration smearing tolerance (1.11=10%)",
					 false, 1.10, "float",cmd);

      TCLAP::ValueArg<float> arg_acc_pulse_width("", "acc_pulse_width",
                                                 "Minimum pulse width for which acc_tol is valid",
						 false, 64.0, "float (us)",cmd);
      


      TCLAP::ValueArg<float> arg_boundary_5_freq("", "boundary_5_freq",
                                                 "Frequency at which to switch from median5 to median25",
                                                 false, 0.05, "float", cmd);

      TCLAP::ValueArg<float> arg_boundary_25_freq("", "boundary_25_freq",
						  "Frequency at which to switch from median25 to median125",
						  false, 0.5, "float", cmd);

      TCLAP::ValueArg<int> arg_nharmonics("n", "nharmonics",
                                          "Number of harmonic sums to perform",
                                          false, 4, "int", cmd);

      TCLAP::ValueArg<int> arg_npdmp("", "npdmp",
                                     "Number of candidates to fold and pdmp",
                                     false, 0, "int", cmd);

      TCLAP::ValueArg<float> arg_min_snr("m", "min_snr",
                                         "The minimum S/N for a candidate",
                                         false, 9.0, "float",cmd);

      TCLAP::ValueArg<float> arg_min_freq("", "min_freq",
                                          "Lowest Fourier freqency to consider",
                                          false, 0.1, "float",cmd);

      TCLAP::ValueArg<float> arg_max_freq("", "max_freq",
                                          "Highest Fourier freqency to consider",
                                          false, 1100.0, "float",cmd);

      TCLAP::ValueArg<int> arg_max_harm("", "max_harm_match",
                                        "Maximum harmonic for related candidates",
                                        false, 16, "float",cmd);

      TCLAP::ValueArg<float> arg_freq_tol("", "freq_tol",
                                          "Tolerance for distilling frequencies (0.0001 = 0.01%)",
                                          false, 0.0001, "float",cmd);

      TCLAP::SwitchArg arg_verbose("v", "verbose", "verbose mode", cmd);

      TCLAP::SwitchArg arg_progress_bar("p", "progress_bar", "Enable progress bar for DM search", cmd);

      TCLAP::ValueArg<unsigned int> arg_start_sample("", "start_sample",
						 "Start from this sample",
						 false, 0, "long", cmd);  

      TCLAP::ValueArg<unsigned int> arg_nsamples("", "nsamples",
						 "Only take this many samples from start sample. Default: Until EOF",
						 false, 0, "long", cmd);     
             
      TCLAP::ValueArg<std::string> arg_timeseries_dump_dir("d", "timeseries_dump_dir",
        "dump dedispersed time series to this directory",
        false, "", "string",cmd);

      TCLAP::ValueArg<float> arg_min_sigma("", "min_sigma",
                                           "Per-harmonic-level threshold at equal false-alarm probability (Gaussian-equivalent sigma; <=0 disables). Effective threshold = max(min_snr, snr_L(min_sigma))",
                                           false, 0.0, "float", cmd);
      TCLAP::SwitchArg arg_rank_by_sigma("", "rank_by_sigma", "Rank/distill/limit candidates by calibrated sigma instead of raw snr", cmd);
      TCLAP::SwitchArg arg_sigma_trials("", "sigma_trials", "Include the 2^nh trials factor of each harmonic level in sigma", cmd);
      TCLAP::SwitchArg arg_coherent("", "coherent", "Coherently re-score every spectrum peak (Fourier-domain fold). Distillation stays stock (by snr), so the snr candidate list is unchanged; writes coh_snr (of the kept candidate) and coh_snr_best + coh_best_period/dm/acc/nh (best coherent S/N among all of its distilled duplicates). Recommended: select on snr as before and additionally fold high coh_snr_best.", cmd);
      TCLAP::ValueArg<int> arg_coh_nharms("", "coh_nharms", "Harmonics summed coherently (<=64)", false, 60, "int", cmd);
      TCLAP::SwitchArg arg_rank_by_coherent("", "rank_by_coherent", "Rank/distill/limit candidates by coherent S/N (implies --coherent). NOTE: changes which duplicate is kept, so the snr candidate list differs from stock; prefer --coherent + coh_snr_best for purely additive use", cmd);
      TCLAP::ValueArg<float> arg_min_coh_snr("", "min_coh_snr", "Drop peaks whose coherent S/N is below this (implies --coherent; 0 = keep all)", false, 0.0, "float", cmd);

      TCLAP::SwitchArg arg_no_search("", "nosearch", "Do not search while dumping timeseries, no effect otherwise", cmd);
      TCLAP::SwitchArg arg_distill_circular_orbit_cands("", "distill_circular_orbit_cands", "Distill candidates from circular orbit searches", cmd);
      TCLAP::SwitchArg arg_single_precision_harmonic_sums("", "single_precision_harmonic_sums", "Perform harmonic sums with single precision instead of double.", cmd);
      TCLAP::SwitchArg arg_no_deredden("", "no_deredden", "Skip rednoise removal (running-median whitening) of the Fourier spectrum. The running median rides up onto bright signals whose orbital smear is narrow (Pb >> Tobs), suppressing their S/N before resampling.", cmd);
      TCLAP::SwitchArg arg_exact_resampler("", "exact_resampler", "Run exact resampler using linear interpolation", cmd);


      TCLAP::ValueArg<std::string> arg_keplerian_template_bank_filename("K", "keplerian_template_bank_file",
                                                                         "filename of keplerian template bank",
                                                                         false, "none", "string", cmd);

      // ---- input reader (feat/psrfits-input) ----
      // Signed so that a negative value is rejected below instead of wrapping round to 4294967295.
      TCLAP::ValueArg<long long> arg_downsamp("", "downsamp",
        "Add this many consecutive input samples together before searching (PRESTO -downsamp; -downsamp also accepted)",
        false, 1, "integer", cmd);
      TCLAP::SwitchArg arg_cont("", "cont",
        "Join input files even if they are not contiguous in time (as dspsr -cont / PulsarX --cont); -cont also accepted", cmd);
      TCLAP::SwitchArg arg_noscales("", "noscales", "PSRFITS: do not apply DAT_SCL (PRESTO -noscales). Rescaling removes a constant per-channel scale, so this matters "
        "only when scales change between subints or differ between the polarisations summed", cmd);
      TCLAP::SwitchArg arg_nooffsets("", "nooffsets", "PSRFITS: do not apply DAT_OFFS (PRESTO -nooffsets). Rescaling removes a constant per-channel offset, so this "
        "matters only when offsets change between subints", cmd);
      TCLAP::SwitchArg arg_noweights("", "noweights", "PSRFITS: do not apply DAT_WTS (PRESTO -noweights). Rescaling removes a constant per-channel weight, so only "
        "zero weights (flagged channels) and weights that change between subints make a difference", cmd);
      TCLAP::ValueArg<double> arg_rescale_interval("", "rescale_interval",
        "When converting to 8 bits (PSRFITS, 32-bit, --requantise): re-measure each channel's mean/sigma every this "
        "many seconds (digifil uses 10). 0 = measure once over the first 10 s and hold it",
        false, 0.0, "seconds", cmd);
      TCLAP::SwitchArg arg_requantise("", "requantise",
        "Convert 1-16 bit SIGPROC input through the same float -> 8-bit path as PSRFITS (for tests)", cmd);
      TCLAP::UnlabeledMultiArg<std::string> arg_more_inputs("more_inputs", "further input files after -i",
                                                             false, "file", cmd);

      std::vector<std::string> words = normalise_presto_style_args(argc, argv);
      std::vector<char*> word_ptrs;
      for (auto& w : words) word_ptrs.push_back(&w[0]);
      word_ptrs.push_back(nullptr);
      cmd.parse((int)words.size(), word_ptrs.data());

      // TCLAP hands any unmatched word to the unlabeled list, so an unknown option lands there: reject it.
      for (const auto& extra : arg_more_inputs.getValue())
        if (!extra.empty() && extra[0] == '-') {
          std::cerr << "Error: unknown option " << extra << " (see --help)" << std::endl;
          return false;
        }
      if (arg_downsamp.getValue() < 1) {
        std::cerr << "Error: --downsamp must be a whole number of 1 or more" << std::endl;
        return false;
      }
      if (arg_downsamp.getValue() > 4294967295LL) {
        std::cerr << "Error: --downsamp " << arg_downsamp.getValue() << " is too large (at most 4294967295)" << std::endl;
        return false;
      }
      if (arg_rescale_interval.getValue() < 0) {
        std::cerr << "Error: --rescale_interval must be >= 0 (0 = constant)" << std::endl;
        return false;
      }
      args.infilenames.clear();
      args.infilenames.push_back(arg_infilename.getValue());
      for (const auto& extra : arg_more_inputs.getValue()) args.infilenames.push_back(extra);
      args.cont              = arg_cont.getValue();
      args.downsamp          = (unsigned)arg_downsamp.getValue();
      args.noscales          = arg_noscales.getValue();
      args.nooffsets         = arg_nooffsets.getValue();
      args.noweights         = arg_noweights.getValue();
      args.rescale_interval  = arg_rescale_interval.getValue();
      args.requantise        = arg_requantise.getValue();
      args.cdm_given         = arg_cdm.isSet();

      args.infilename        = arg_infilename.getValue();
      args.outdir            = arg_outdir.getValue();
      args.killfilename      = arg_killfilename.getValue();
      args.zapfilename       = arg_zapfilename.getValue();
      args.max_num_threads   = arg_max_num_threads.getValue();
      args.limit             = arg_limit.getValue();
      args.size              = arg_size.getValue();
      args.dm_file           = arg_dm_file.getValue();
      args.cdm               = arg_cdm.getValue();
      args.dm_end            = arg_dm_end.getValue();
      args.dm_start          = arg_dm_start.getValue();
      args.dm_tol            = arg_dm_tol.getValue();
      args.dm_pulse_width    = arg_dm_pulse_width.getValue();
      args.host_ram_limit_gb = arg_host_ram_limit_gb.getValue();
      args.dedisp_gulp       = arg_dedisp_gulp.getValue();
      args.acc_start         = arg_acc_start.getValue();
      args.acc_end           = arg_acc_end.getValue();
      args.acc_tol           = arg_acc_tol.getValue();
      args.acc_pulse_width   = arg_acc_pulse_width.getValue();
      args.boundary_5_freq   = arg_boundary_5_freq.getValue();
      args.boundary_25_freq  = arg_boundary_25_freq.getValue();
      args.nharmonics        = arg_nharmonics.getValue();
      args.npdmp             = arg_npdmp.getValue();
      args.min_snr           = arg_min_snr.getValue();
      args.min_freq          = arg_min_freq.getValue();
      args.max_freq          = arg_max_freq.getValue();
      args.max_harm          = arg_max_harm.getValue();
      args.freq_tol          = arg_freq_tol.getValue();
      args.verbose           = arg_verbose.getValue();
      args.progress_bar      = arg_progress_bar.getValue();
      args.start_sample      = arg_start_sample.getValue();
      args.nsamples           = arg_nsamples.getValue();
      args.timeseries_dump_dir = arg_timeseries_dump_dir.getValue();
      args.no_search         = arg_no_search.getValue();
      args.distill_circular_orbit_cands = arg_distill_circular_orbit_cands.getValue();
      args.single_precision_harmonic_sums = arg_single_precision_harmonic_sums.getValue();
      args.no_deredden = arg_no_deredden.getValue();
      args.exact_resampler   = arg_exact_resampler.getValue();
      args.keplerian_tb_file = arg_keplerian_template_bank_filename.getValue();
      args.min_sigma         = arg_min_sigma.getValue();
      args.rank_by_sigma     = arg_rank_by_sigma.getValue();
      args.sigma_trials      = arg_sigma_trials.getValue();
      args.coh_nharms        = arg_coh_nharms.getValue();
      args.rank_by_coherent  = arg_rank_by_coherent.getValue();
      args.min_coh_snr       = arg_min_coh_snr.getValue();
      args.coherent          = arg_coherent.getValue() || args.rank_by_coherent || args.min_coh_snr > 0;


    }catch (TCLAP::ArgException &e) {
    std::cerr << "Error: " << e.error() << " for arg " << e.argId()
              << std::endl;
    return false;
  }
  return true;
}

bool read_ffa_cmdline_options(FFACmdLineOptions& args, int argc, char **argv)
{
  try
    {
      TCLAP::CmdLine cmd("Peasoup/FFAster extension - a GPU FFA pulsar search pipeline", ' ', "1.0");

      TCLAP::ValueArg<std::string> arg_infilename("i", "inputfile",
                                                  "File to process (.fil)",
                                                  true, "", "string", cmd);

      TCLAP::ValueArg<std::string> arg_outfilename("o", "outfilename",
						   "The output filename",
						   false, get_default_ffa_output_filename(),
						   "string",cmd);

      TCLAP::ValueArg<std::string> arg_killfilename("k", "killfile",
                                                    "Channel mask file",
                                                    false, "", "string",cmd);

      TCLAP::ValueArg<int> arg_max_num_threads("t", "num_threads",
                                               "The number of GPUs to use",
                                               false, 14, "int", cmd);

      TCLAP::ValueArg<unsigned int> arg_nstreams("", "nstreams",
						 "The number of CUDA streams to use",
						 false, 16, "unsigned int", cmd);

           

      /*TCLAP::ValueArg<float> arg_dm_start("", "dm_start",
                                          "First DM to dedisperse to",
                                          false, 0.0, "float", cmd);

      TCLAP::ValueArg<float> arg_dm_end("", "dm_end",
                                        "Last DM to dedisperse to",
                                        false, 100.0, "float", cmd);

      TCLAP::ValueArg<float> arg_dm_tol("", "dm_tol",
                                        "DM smearing tolerance (1.11=10%)",
                                        false, 1.10, "float",cmd);

      TCLAP::ValueArg<float> arg_dm_pulse_width("", "dm_pulse_width",
                                                "Minimum pulse width for which dm_tol is valid",
                                                false, 64.0, "float (us)",cmd);*/

      TCLAP::ValueArg<float> arg_p_start("", "p_start",
					 "Start period for FFA search",
					 false, 0.8, "float (s)",cmd);

      TCLAP::ValueArg<float> arg_p_end("", "p_end",
				       "End period for FFA search",
				       false, 20.0, "float (s)",cmd);

      TCLAP::ValueArg<float> arg_min_dc("", "min_dc",
					"Minimum duty cycle",
					false, 0.001, "float (fraction)",cmd);
                       

      TCLAP::SwitchArg arg_verbose("v", "verbose", "verbose mode", cmd);

      TCLAP::SwitchArg arg_progress_bar("p", "progress_bar", "Enable progress bar for DM search", cmd);

      cmd.parse(argc, argv);
      args.infilename        = arg_infilename.getValue();
      args.outfilename       = arg_outfilename.getValue();
      args.killfilename      = arg_killfilename.getValue();
      args.max_num_threads   = arg_max_num_threads.getValue();
      args.nstreams          = arg_nstreams.getValue();
      //args.dm_start          = arg_dm_start.getValue();
      //args.dm_end            = arg_dm_end.getValue();
      //args.dm_tol            = arg_dm_tol.getValue();
      //args.dm_pulse_width    = arg_dm_pulse_width.getValue();
      args.p_start           = arg_p_start.getValue();
      args.p_end             = arg_p_end.getValue();
      args.min_dc            = arg_min_dc.getValue();
      args.verbose           = arg_verbose.getValue();
      args.progress_bar      = arg_progress_bar.getValue();

    }catch (TCLAP::ArgException &e) {
    std::cerr << "Error: " << e.error() << " for arg " << e.argId()
              << std::endl;
    return false;
  }
  return true;
}
