#ifndef __SD_RUNTIME_STEP_GUARD_H__
#define __SD_RUNTIME_STEP_GUARD_H__

#include <string>
#include <vector>

#include "core/tensor.hpp"
#include "model.h"

// The step guard watches a sampling run step by step and stops one that can only end badly: invalid values in
// the prediction, or a picture that keeps no contrast. It also warns when a step becomes much slower than the
// others. `--step-guard on|warn|off`; `warn` only reports, `off` leaves the run as upstream does.
namespace sd::guard {

    enum class StepGuardMode {
        On,
        Warn,
        Off,
    };

    // Reads "on", "warn" or "off"; null or empty means on. Any other text is refused and leaves mode as it was.
    bool parse_step_guard_mode(const char* text, StepGuardMode& mode);

    struct StepGuardSettings {
        StepGuardMode mode = StepGuardMode::On;
        // Only text to image: from an init image or under a mask, a flat picture can be the right answer.
        bool watch_flatness = false;
    };

    // Settings of the runs started on this thread. Scopes nest; outside every scope the guard is on and does not
    // judge contrast.
    class StepGuardScope {
        StepGuardSettings previous_;

    public:
        explicit StepGuardScope(StepGuardSettings settings);
        ~StepGuardScope();
        StepGuardScope(const StepGuardScope&)            = delete;
        StepGuardScope& operator=(const StepGuardScope&) = delete;
    };

    StepGuardSettings current_step_guard();

    // The settings of one generation: its step_guard option, already checked when it was set, and whether it
    // starts from noise.
    StepGuardSettings step_guard_settings(const char* mode, bool watch_flatness);

    // Contrast of the quick RGB preview, in levels of 255, under which a predicted picture is flat. Measured on an
    // RTX 3060 with Pony V6 XL: a normal picture keeps 28 or more from 40% of the steps on, white on white 19.9,
    // 3840x2160 generated directly with cfg 1 at most 8.1 (it came out grey).
    constexpr double kFlatContrast = 12.0;

    struct StepReport {
        int step            = 0;  // completed steps, from 1
        int total_steps     = 0;
        bool finite         = true;
        double contrast     = -1;    // < 0: unknown
        double seconds      = -1;    // time of this step; < 0: not measured
        bool completes_step = true;  // false for an extra model evaluation inside a step
    };

    enum class StepVerdict {
        Continue,
        Warn,
        Stop,
    };

    struct StepDecision {
        StepVerdict verdict = StepVerdict::Continue;
        std::string message;
    };

    class StepWatch {
        StepGuardSettings settings_;
        double flat_contrast_;
        int flat_steps_       = 0;
        bool warned_invalid_  = false;
        bool warned_flat_     = false;
        bool warned_slow_     = false;
        bool first_step_seen_ = false;
        std::vector<double> step_seconds_;

        StepDecision judge(const std::string& reason, bool& warned) const;

    public:
        explicit StepWatch(StepGuardSettings settings, double flat_contrast = kFlatContrast);
        StepDecision observe(const StepReport& report);
    };

    bool all_finite(const sd::Tensor<float>& tensor);

    // Mean over R, G and B of the spatial standard deviation of the `proj` preview of a prediction, in levels of
    // 255; -1 for video latents and for families without a preview projection.
    double preview_contrast(const sd::Tensor<float>& prediction, SDVersion version);

}  // namespace sd::guard

#endif  // __SD_RUNTIME_STEP_GUARD_H__
