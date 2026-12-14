#include "runtime/step_guard.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/util.h"
#include "runtime/latent-preview.h"

namespace sd::guard {

    namespace {
        thread_local StepGuardSettings current_settings;

        // From 40% of the steps on the prediction must show the picture; earlier it is still a blur.
        int first_judged_step(int total_steps) {
            return (total_steps * 4 + 9) / 10;
        }

        constexpr int kMinFlatJudgedSteps = 8;
        constexpr int kFlatStepsToStop    = 3;
        constexpr double kSlowFactor      = 3.0;
        constexpr double kSlowMinSeconds  = 2.0;
        constexpr size_t kMinTimedSteps   = 3;

        std::string duration_text(double seconds) {
            return seconds < 90 ? sd_format("%.0f s", seconds) : sd_format("%.0f min", seconds / 60);
        }
    }  // namespace

    bool parse_step_guard_mode(const char* text, StepGuardMode& mode) {
        if (text == nullptr || *text == '\0' || std::strcmp(text, "on") == 0) {
            mode = StepGuardMode::On;
        } else if (std::strcmp(text, "warn") == 0) {
            mode = StepGuardMode::Warn;
        } else if (std::strcmp(text, "off") == 0) {
            mode = StepGuardMode::Off;
        } else {
            return false;
        }
        return true;
    }

    StepGuardScope::StepGuardScope(StepGuardSettings settings)
        : previous_(current_settings) {
        current_settings = settings;
    }

    StepGuardScope::~StepGuardScope() {
        current_settings = previous_;
    }

    StepGuardSettings current_step_guard() {
        return current_settings;
    }

    StepGuardSettings step_guard_settings(const char* mode, bool watch_flatness) {
        StepGuardSettings settings;
        parse_step_guard_mode(mode, settings.mode);
        settings.watch_flatness = watch_flatness;
        return settings;
    }

    StepWatch::StepWatch(StepGuardSettings settings, double flat_contrast)
        : settings_(settings), flat_contrast_(flat_contrast) {}

    StepDecision StepWatch::judge(const std::string& reason, bool& warned) const {
        if (settings_.mode == StepGuardMode::On) {
            return {StepVerdict::Stop, reason + ". The run is stopped; --step-guard warn lets it finish"};
        }
        if (warned) {
            return {};
        }
        warned = true;
        return {StepVerdict::Warn, reason};
    }

    StepDecision StepWatch::observe(const StepReport& report) {
        if (settings_.mode == StepGuardMode::Off) {
            return {};
        }
        if (!report.finite) {
            return judge(sd_format("step guard: the prediction at step %d of %d contains invalid values (NaN or infinity), "
                                   "so the image would come out black. Common causes: a broken model or LoRA, weights "
                                   "that overflow in fp16, a very high --cfg-scale, or a --type that loses too much "
                                   "precision",
                                   report.step, report.total_steps),
                         warned_invalid_);
        }
        if (!report.completes_step) {
            return {};
        }
        if (settings_.watch_flatness && report.total_steps >= kMinFlatJudgedSteps && report.contrast >= 0 &&
            report.step >= first_judged_step(report.total_steps)) {
            flat_steps_ = report.contrast < flat_contrast_ ? flat_steps_ + 1 : 0;
            if (flat_steps_ >= kFlatStepsToStop && !warned_flat_) {
                return judge(sd_format("step guard: the predicted picture has had almost no contrast for %d steps "
                                       "(step %d of %d, contrast %.1f of 255), so it would come out as a flat colour. "
                                       "This happens when the size is far above what the model was trained for, or "
                                       "with --cfg-scale 1 on a model that needs guidance: generate at the model's "
                                       "size and enlarge with --hires, or raise --cfg-scale",
                                       flat_steps_, report.step, report.total_steps, report.contrast),
                             warned_flat_);
            }
        }
        if (report.seconds < 0) {
            return {};
        }
        if (!first_step_seen_) {
            first_step_seen_ = true;
            return {};
        }
        StepDecision decision;
        if (!warned_slow_ && step_seconds_.size() >= kMinTimedSteps) {
            std::vector<double> sorted = step_seconds_;
            std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
            const double median = sorted[sorted.size() / 2];
            if (report.seconds >= kSlowFactor * median && report.seconds - median >= kSlowMinSeconds) {
                warned_slow_   = true;
                const int left = std::max(0, report.total_steps - report.step);
                decision       = {StepVerdict::Warn,
                                  sd_format("step guard: step %d took %.1f s, %.1f times the usual %.1f s: device memory has "
                                                  "probably spilled into shared system memory, or another program is using the "
                                                  "GPU; at this pace the remaining %d steps take about %s",
                                            report.step, report.seconds, report.seconds / median, median, left,
                                            duration_text(left * report.seconds).c_str())};
            }
        }
        step_seconds_.push_back(report.seconds);
        return decision;
    }

    bool all_finite(const sd::Tensor<float>& tensor) {
        for (float value : tensor.values()) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
        return true;
    }

    double preview_contrast(const sd::Tensor<float>& prediction, SDVersion version) {
        if (prediction.dim() != 4 || sd_version_is_sefi_image(version)) {
            return -1;
        }
        const int64_t channels      = prediction.shape()[2];
        const float(*projection)[3] = nullptr;
        const float* bias           = nullptr;
        int patch                   = 1;
        if (channels == 4 && sd_version_is_sdxl(version)) {
            projection = sdxl_latent_rgb_proj;
            bias       = sdxl_latent_rgb_bias;
        } else if (channels == 4 && (sd_version_is_sd1(version) || sd_version_is_sd2(version))) {
            projection = sd_latent_rgb_proj;
            bias       = sd_latent_rgb_bias;
        } else if (channels == 16 && sd_version_is_sd3(version)) {
            projection = sd3_latent_rgb_proj;
            bias       = sd3_latent_rgb_bias;
        } else if (channels == 16 && sd_version_uses_flux_vae(version)) {
            projection = flux_latent_rgb_proj;
            bias       = flux_latent_rgb_bias;
        } else if (channels == 16 && sd_version_uses_wan_vae(version)) {
            projection = wan_21_latent_rgb_proj;
            bias       = wan_21_latent_rgb_bias;
        } else if (channels == 128 && sd_version_uses_flux2_vae(version)) {
            projection = flux2_latent_rgb_proj;
            bias       = flux2_latent_rgb_bias;
            patch      = 2;
        }
        if (projection == nullptr) {
            return -1;
        }
        const size_t pixels = static_cast<size_t>(prediction.shape()[0] * patch) * static_cast<size_t>(prediction.shape()[1] * patch);
        std::vector<uint8_t> rgb(pixels * 3);
        preview_latent_video(rgb.data(), prediction, projection, bias, patch);
        double contrast = 0;
        for (int c = 0; c < 3; ++c) {
            double sum = 0, squares = 0;
            for (size_t i = 0; i < pixels; ++i) {
                const double value = rgb[i * 3 + c];
                sum += value;
                squares += value * value;
            }
            const double mean = sum / pixels;
            contrast += std::sqrt(std::max(0.0, squares / pixels - mean * mean));
        }
        return contrast / 3;
    }

}  // namespace sd::guard
