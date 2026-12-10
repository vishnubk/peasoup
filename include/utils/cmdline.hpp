#pragma once
#include <tclap/CmdLine.h>
#include <string>
#include <vector>
#include <iostream>

// The bundled TCLAP reports a parse failure itself and exits from inside CmdLine::parse.
// This output hands the failure back to the caller instead, so that every option error
// leaves through the same path: one "Error:" line on stderr and a non-zero exit status.
// Help and version output are unchanged.
class ReturnParseFailure : public TCLAP::StdOutput {
public:
  virtual void failure(TCLAP::CmdLineInterface&, TCLAP::ArgException& e) { throw e; }
};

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
  // Coherent re-scoring of the incoherent harmonic sum's detections
  bool rescore_coherent;
  int rescore_nharms;
  bool rank_by_rescore;
  float rescore_min_snr;
  // How harmonics are combined: "incoherent" (default) or "coherent"
  std::string harmonic_sum;
  bool coherent_harmonic_sum;   // harmonic_sum == "coherent"
  int coherent_sum_nharms;
  float coherent_sum_min_snr;
  int coherent_sum_maxdecim;
  std::string coherent_sum_dump_fft;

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

bool read_cmdline_options(CmdLineOptions& args, int argc, char **argv)
{
  ReturnParseFailure parse_output;
  try
    {
      TCLAP::CmdLine cmd("Peasoup - a GPU pulsar search pipeline that performs Polynomial and Keplerian parameter searches", ' ', "2.0");
      cmd.setOutput(&parse_output);

      TCLAP::ValueArg<std::string> arg_infilename("i", "inputfile",
						  "File to process (.fil)",
                                                  true, "", "string", cmd);

      TCLAP::ValueArg<std::string> arg_outdir("o", "outdir",
					      "The output directory",
					      false, get_utc_str(), "string",cmd);

      TCLAP::ValueArg<std::string> arg_killfilename("k", "killfile",
						    "Channel mask file",
						    false, "", "string",cmd);

      TCLAP::ValueArg<std::string> arg_zapfilename("z", "zapfile",
                                                   "Birdie list file: one frequency and half-width (Hz) per line. "
                                                   "Zapped Fourier bins are set to the median noise level, or to "
                                                   "zero with --harmonic_sum coherent",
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
      // Harmonic summing method.  Every option name and help string of the coherent harmonic
      // sum and of the coherent re-scorer is defined here and nowhere else.
      std::vector<std::string> harmonic_sum_values;
      harmonic_sum_values.push_back("incoherent");
      harmonic_sum_values.push_back("coherent");
      TCLAP::ValuesConstraint<std::string> harmonic_sum_constraint(harmonic_sum_values);
      TCLAP::ValueArg<std::string> arg_harmonic_sum("", "harmonic_sum",
          "How harmonics are combined when searching each spectrum: incoherent (sum of powers, the classic method) "
          "or coherent (sum of complex amplitudes with their phases, after Ransom 2026). The coherent harmonic sum "
          "searches --min_freq to --max_freq with its own --coherent_sum_* options (-m, -n, --min_sigma, --rank_by_sigma, "
          "--sigma_trials and --single_precision_harmonic_sums belong to the incoherent harmonic sum and are refused), "
          "and writes its detections to overview.xml with snr and sigma both set to the coherent statistic (sigma is then "
          "not a calibrated significance, and is not comparable with the sigma of an incoherent search). Each spectrum's detections are sifted as CoherentSearch.jl does: "
          "duplicates, then harmonics, then periodic combs (detections whose power sits in a few high harmonics, "
          "such as a subharmonic of a bright pulsar)",
          false, "incoherent", &harmonic_sum_constraint, cmd);
      TCLAP::ValueArg<int> arg_coherent_sum_nharms("", "coherent_sum_nharms",
          "Coherent harmonic sum: harmonics summed per trial fundamental (2-64)",
          false, 60, "int", cmd);
      TCLAP::ValueArg<float> arg_coherent_sum_min_snr("", "coherent_sum_min_snr",
          "Coherent harmonic sum: detection threshold on the coherent statistic",
          false, 8.0, "float", cmd);
      TCLAP::ValueArg<int> arg_coherent_sum_maxdecim("", "coherent_sum_maxdecim",
          "[advanced] Coherent harmonic sum: deepest rung of the decimation ladder (rung k sums every k-th "
          "harmonic). The highest trial fundamental is --max_freq divided by this",
          false, 6, "int", cmd);
      TCLAP::ValueArg<std::string> arg_coherent_sum_dump_fft("", "coherent_sum_dump_fft",
          "[developer] Coherent harmonic sum: write every searched spectrum, normalised, to this directory as a "
          "PRESTO .fft/.inf pair, with its raw and sifted detections at full precision",
          false, "", "string", cmd);

      TCLAP::SwitchArg arg_rescore_coherent("", "rescore_coherent",
          "After an incoherent harmonic-sum search, re-score each detection with a coherent harmonic sum. "
          "Distillation stays by snr, so the candidate list is unchanged; writes coh_snr for each candidate and "
          "coh_snr_best with coh_best_period/dm/acc/nh for the best coherent re-score among its distilled duplicates",
          cmd);
      TCLAP::ValueArg<int> arg_rescore_nharms("", "rescore_nharms",
          "Harmonics summed by --rescore_coherent (<=64)", false, 60, "int", cmd);
      TCLAP::SwitchArg arg_rank_by_rescore("", "rank_by_rescore",
          "Rank, distill and limit candidates by the coherent re-score instead of snr (needs --rescore_coherent). "
          "This changes which duplicate is kept, so the candidate list differs from the default", cmd);
      TCLAP::ValueArg<float> arg_rescore_min_snr("", "rescore_min_snr",
          "Drop detections whose coherent re-score is below this (needs --rescore_coherent; 0 keeps all)",
          false, 0.0, "float", cmd);

      TCLAP::SwitchArg arg_no_search("", "nosearch", "Do not search while dumping timeseries, no effect otherwise", cmd);
      TCLAP::SwitchArg arg_distill_circular_orbit_cands("", "distill_circular_orbit_cands", "Distill candidates from circular orbit searches", cmd);
      TCLAP::SwitchArg arg_single_precision_harmonic_sums("", "single_precision_harmonic_sums", "Perform harmonic sums with single precision instead of double.", cmd);
      TCLAP::SwitchArg arg_no_deredden("", "no_deredden", "Skip rednoise removal (running-median whitening) of the Fourier spectrum. The running median rides up onto bright signals whose orbital smear is narrow (Pb >> Tobs), suppressing their S/N before resampling.", cmd);
      TCLAP::SwitchArg arg_exact_resampler("", "exact_resampler", "Run exact resampler using linear interpolation", cmd);


      TCLAP::ValueArg<std::string> arg_keplerian_template_bank_filename("K", "keplerian_template_bank_file",
                                                                         "filename of keplerian template bank",
                                                                         false, "none", "string", cmd);
      

      cmd.parse(argc, argv);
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
      args.rescore_coherent  = arg_rescore_coherent.getValue();
      args.rescore_nharms    = arg_rescore_nharms.getValue();
      args.rank_by_rescore   = arg_rank_by_rescore.getValue();
      args.rescore_min_snr   = arg_rescore_min_snr.getValue();
      args.harmonic_sum      = arg_harmonic_sum.getValue();
      args.coherent_harmonic_sum = (args.harmonic_sum == "coherent");
      args.coherent_sum_nharms   = arg_coherent_sum_nharms.getValue();
      args.coherent_sum_min_snr  = arg_coherent_sum_min_snr.getValue();
      args.coherent_sum_maxdecim = arg_coherent_sum_maxdecim.getValue();
      args.coherent_sum_dump_fft = arg_coherent_sum_dump_fft.getValue();

      // Options that belong to a mode other than the one selected are rejected rather than
      // silently ignored.  "Given" means given on the command line, whatever its value.
      const std::string hs_flag = "--" + arg_harmonic_sum.getName() + " coherent";
      const std::string rc_flag = "--" + arg_rescore_coherent.getName();
      std::vector<TCLAP::Arg*> cohsum_opts;
      cohsum_opts.push_back(&arg_coherent_sum_nharms);
      cohsum_opts.push_back(&arg_coherent_sum_min_snr);
      cohsum_opts.push_back(&arg_coherent_sum_maxdecim);
      cohsum_opts.push_back(&arg_coherent_sum_dump_fft);
      std::vector<TCLAP::Arg*> rescore_opts;
      rescore_opts.push_back(&arg_rescore_nharms);
      rescore_opts.push_back(&arg_rescore_min_snr);
      rescore_opts.push_back(&arg_rank_by_rescore);
      // Options of the incoherent harmonic sum and its peak finder, which the coherent harmonic
      // sum does not use, with what to use instead.
      std::vector<std::pair<TCLAP::Arg*, std::string>> incoherent_opts;
      incoherent_opts.push_back(std::make_pair(&arg_min_snr, "use --" + arg_coherent_sum_min_snr.getName()));
      incoherent_opts.push_back(std::make_pair(&arg_nharmonics, "use --" + arg_coherent_sum_nharms.getName()));
      incoherent_opts.push_back(std::make_pair(&arg_min_sigma, "the coherent statistic has no calibrated sigma"));
      incoherent_opts.push_back(std::make_pair(&arg_rank_by_sigma, "the coherent statistic has no calibrated sigma"));
      incoherent_opts.push_back(std::make_pair(&arg_sigma_trials, "the coherent statistic has no calibrated sigma"));
      incoherent_opts.push_back(std::make_pair(&arg_single_precision_harmonic_sums, "it has no effect there"));
      auto flag_name = [](TCLAP::Arg* a) {
        return (a->getFlag().empty() ? "" : "-" + a->getFlag() + "/") + "--" + a->getName();
      };
      std::string conflict;
      if (args.coherent_harmonic_sum) {
        for (size_t i = 0; conflict.empty() && i < incoherent_opts.size(); i++)
          if (incoherent_opts[i].first->isSet())
            conflict = flag_name(incoherent_opts[i].first) + " applies to the incoherent harmonic sum, not to "
                       + hs_flag + "; " + incoherent_opts[i].second + " or remove "
                       + flag_name(incoherent_opts[i].first);
        if (conflict.empty() && arg_rescore_coherent.isSet())
          conflict = rc_flag + " re-scores the detections of the incoherent harmonic sum and cannot be used with "
                     + hs_flag + "; remove " + rc_flag;
        for (size_t i = 0; conflict.empty() && i < rescore_opts.size(); i++)
          if (rescore_opts[i]->isSet())
            conflict = "--" + rescore_opts[i]->getName() + " belongs to " + rc_flag
                       + ", which cannot be used with " + hs_flag + "; remove --" + rescore_opts[i]->getName();
      } else {
        for (size_t i = 0; conflict.empty() && i < cohsum_opts.size(); i++)
          if (cohsum_opts[i]->isSet())
            conflict = "--" + cohsum_opts[i]->getName() + " applies only to the coherent harmonic sum; add "
                       + hs_flag + " or remove --" + cohsum_opts[i]->getName();
        for (size_t i = 0; conflict.empty() && !arg_rescore_coherent.isSet() && i < rescore_opts.size(); i++)
          if (rescore_opts[i]->isSet())
            conflict = "--" + rescore_opts[i]->getName() + " needs " + rc_flag + "; add " + rc_flag
                       + " or remove --" + rescore_opts[i]->getName();
      }
      if (conflict.empty() && args.coherent_harmonic_sum) {
        if (args.coherent_sum_nharms < 2 || args.coherent_sum_nharms > 64)
          conflict = "--" + arg_coherent_sum_nharms.getName() + " must be between 2 and 64";
        else if (args.coherent_sum_maxdecim < 1)
          conflict = "--" + arg_coherent_sum_maxdecim.getName() + " must be at least 1";
      }
      if (!conflict.empty()) {
        std::cerr << "Error: " << conflict << std::endl;
        return false;
      }


    }catch (TCLAP::ArgException &e) {
    // argId() is "Argument: <name>", or blank when the error is not tied to one argument.
    std::string id = e.argId();
    std::cerr << "Error: " << e.error();
    if (id.find_first_not_of(' ') != std::string::npos)
      std::cerr << " (" << id << ")";
    std::cerr << "; run with --help for the list of options" << std::endl;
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
