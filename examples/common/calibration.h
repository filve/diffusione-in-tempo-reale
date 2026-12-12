#ifndef __EXAMPLES_COMMON_CALIBRATION_H__
#define __EXAMPLES_COMMON_CALIBRATION_H__

#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include <json.hpp>

#include "common.h"
#include "profile.h"

// --profile calibrate: before the request runs, a few configurations run it for a few steps each, and the fastest
// one that keeps the memory of the GPUs and the RAM under the limit is used. What the trials measured is saved
// with what they ran on, and the next run on the same machine, model files and request shape uses it again.
namespace sd_calibration {

    // A configuration to try: a profile level and whether the weights wait in RAM until they are needed
    // (--offload-to-cpu).
    struct Candidate {
        sd_profile::Level level = sd_profile::Level::MAX;
        bool offload            = false;
    };
    bool operator==(const Candidate& a, const Candidate& b);
    bool operator!=(const Candidate& a, const Candidate& b);

    // "balanced", "lite+offload", ...
    std::string candidate_name(const Candidate& candidate);
    bool parse_candidate(const std::string& name, Candidate& candidate);

    // The configurations worth a trial, heaviest first: the level --profile auto picks and the ones around it
    // that can be faster on a machine where the model does not fit.
    std::vector<Candidate> candidates(const sd_profile::Resources& resources);

    // The configuration to try after `last` when none so far stayed under the limit. Without a GPU the levels
    // that hand work to the CPU are left out. False when there is none.
    bool next_lighter(const Candidate& last, bool has_gpu, Candidate& next);

    // Sets the options of the candidate. Options given on the command line win.
    void apply(const Candidate& candidate, SDContextParams& ctx, SDGenerationParams& gen);

    // The steps a trial runs for a request of `steps`: the whole request when it is short.
    int trial_steps(int steps);

    struct Trial {
        Candidate candidate;
        bool ok               = false;
        sd_error_code_t error = SD_ERROR_NONE;  // SD_ERROR_CANCELLED: stopped for being too slow
        std::string error_name;                 // sd_error_code_name() of the error, kept in the plan file
        std::string message;
        double seconds          = 0;  // the whole trial: the context, the model, the steps and the decoding
        int requested_steps     = 0;  // the steps the trial asked for
        int sampled_steps       = 0;  // the steps the engine ran: fewer with img2img, more with a second pass
        double step_seconds     = 0;  // the median step, without the first step of each pass
        double gpu_peak_percent = 0;  // the highest share of a GPU's memory in use, other programs included
        double ram_peak_percent = 0;  // the same for the RAM
    };

    // How long a request of `steps` steps would take with the configuration of the trial; infinity when the
    // trial failed.
    double predict_seconds(const Trial& trial, int steps);

    struct Choice {
        int index         = -1;     // into the trials; -1 when none worked
        bool within_limit = false;  // false when every trial that worked went over the limit
    };
    // The fastest trial whose peaks stay at or under limit_percent; one up to 3% slower wins with a lower peak.
    // When none stays under the limit, the fastest of those whose peak is within 2 points of the lowest.
    Choice choose(const std::vector<Trial>& trials, int steps, int limit_percent);

    struct MemoryReading {
        double gpu_percent = 0;  // the fullest discrete GPU or accelerator: share of its memory in use
        double ram_percent = 0;  // share of the RAM in use
    };
    MemoryReading read_memory();

    // Collects what a trial shows: the pace of the steps from the progress events and the peaks of the memory
    // readings. The runner passes progress_callback to the context, with the recorder as its data.
    class Recorder {
    public:
        void on_progress(const sd_generation_progress_t& event);
        void on_memory(const MemoryReading& reading);
        static void progress_callback(const sd_generation_progress_t* event, void* recorder);

        // How the runner stops its generation; the recorder calls it once when the trial passes its deadline, or is
        // bound to pass it at the pace of its steps so far.
        void set_cancel(std::function<void()> cancel);
        void set_deadline(double deadline, std::function<double()> seconds);
        bool stopped_for_time() const;

        void fill(Trial& trial) const;

    private:
        mutable std::mutex mutex_;
        int sampled_steps_ = 0;
        std::vector<double> first_steps_;
        std::vector<double> later_steps_;
        double gpu_peak_ = 0;
        double ram_peak_ = 0;
        std::function<void()> cancel_;
        std::function<double()> seconds_;
        double deadline_ = std::numeric_limits<double>::infinity();
        bool stopped_    = false;
    };

    // What the plan of a machine depends on, besides the request.
    struct Machine {
        std::string engine;  // version_string()
        std::vector<sd_device_info_t> devices;
        uint64_t ram_total_bytes = 0;
    };
    Machine read_machine();

    // Identifies a plan: the engine, the devices and the RAM (not their free memory), the model files with their
    // size and time, the shape of the request (mode, size, frames, images, LoRAs, guidance) and the context options
    // as given. The number of steps is not in it: the choice is made again from the saved trials for the request of
    // the moment. --memory-guard, which also sets the memory limit, is a context option and is in it.
    nlohmann::json make_key(const Machine& machine, const SDContextParams& ctx, const SDGenerationParams& gen, const std::string& mode);

    // calibration.json in the cache folder of the user (%LOCALAPPDATA%, ~/Library/Caches, $XDG_CACHE_HOME or
    // ~/.cache, under stable-diffusion.cpp); empty when there is none.
    std::string default_plan_path();
    // The trials saved for the key; false when the file, or a plan for the key, cannot be read.
    bool load_plan(const std::string& path, const nlohmann::json& key, std::vector<Trial>& trials, std::string* measured = nullptr);
    // Replaces the plan of the key and keeps the most recent plans of other keys, 32 in all.
    bool save_plan(const std::string& path, const nlohmann::json& key, const std::vector<Trial>& trials);
    bool forget_plan(const std::string& path, const nlohmann::json& key);

    struct Settings {
        std::string plan_path;  // where plans are kept; empty: neither read nor saved
        bool remeasure         = false;
        int steps              = 20;   // of the request
        int limit_percent      = 90;   // of the memory of each GPU and of the RAM
        int sample_interval_ms = 100;  // 0: the memory is read only before and after each trial
        size_t max_trials      = 6;
    };

    struct Hooks {
        // Creates a context with ctx, runs gen with the recorder as its progress callback and frees the context.
        std::function<bool(const SDContextParams& ctx, const SDGenerationParams& gen, Recorder& recorder, sd_error_code_t& error, std::string& message)>
            run;
        std::function<MemoryReading()> read_memory;                          // read_memory() when empty
        std::function<double()> seconds;                                     // a steady clock when empty
        std::function<void(const SDContextParams& ctx)> warm_up;             // warm_up_model_files() when empty
        std::function<sd_profile::Resources(const SDContextParams&)> probe;  // sd_profile::probe() when empty
    };

    // Reads the model files once, so that every trial finds them in the cache of the system; only when they
    // take less than half of the available RAM.
    void warm_up_model_files(const SDContextParams& ctx);

    // The reason of the latest failed library call of this thread.
    void last_failure(sd_error_code_t& error, std::string& message);

    // For a runner: makes the request with generate on ctx while the recorder watches (its progress callback,
    // next to the progress the engine prints, and its way of stopping the run), then frees the result.
    bool run_trial_on(sd_ctx_t* ctx, Recorder& recorder, const std::function<sd_result_t*(sd_ctx_t*)>& generate, sd_error_code_t& error, std::string& message);
    // One image of gen; nullptr on failure.
    sd_result_t* generate_image(sd_ctx_t* ctx, SDGenerationParams gen);

    struct Outcome {
        bool chosen = false;
        Candidate candidate;
        bool within_limit = false;
        bool reused       = false;    // from the plan file, without trials
        std::string measured;         // when the reused trials were measured
        bool request_broken = false;  // a failure that no configuration gets around (a model file, an option...)
        std::string failure;          // why nothing was chosen
        std::vector<Trial> trials;
    };

    // ctx and gen are the request as given, before any profile; key comes from make_key().
    Outcome calibrate(const SDContextParams& ctx, const SDGenerationParams& gen, const nlohmann::json& key, const Settings& settings, const Hooks& hooks);

    // Lines for the log: each trial and the choice.
    std::vector<std::string> describe(const Outcome& outcome, const Settings& settings);

}  // namespace sd_calibration

#endif  // __EXAMPLES_COMMON_CALIBRATION_H__
