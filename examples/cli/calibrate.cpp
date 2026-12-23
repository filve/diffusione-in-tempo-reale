#include "calibrate.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "common/calibration.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"

namespace fs = std::filesystem;

namespace {

    // The request the trials make reads the images its prompt names, the way the run does.
    void serve_prompt_images(sd_ctx_t* ctx, SDImageOwner& prompt_image) {
        sd_set_prompt_image_callback(
            ctx, [](const char* source, void* data, const sd_tensor_t** image_out) -> bool {
                auto& image = *static_cast<SDImageOwner*>(data);
                SDImage loaded{};
                if (!load_sd_image_from_file(&loaded, source, 0, 0, 3)) {
                    return false;
                }
                image.reset(loaded);
                *image_out = image.tensor();
                return true;
            },
            &prompt_image);
    }

    sd_result_t* generate_video(sd_ctx_t* ctx, SDGenerationParams gen, const std::vector<VideoInput>& references) {
        VideoInput control;
        if (!gen.control_video_path.empty()) {
            const int frames = sd_ctx_get_video_frame_count(ctx, nullptr, gen.video_frames.value_or(6));
            if (frames <= 0) {
                return nullptr;
            }
            gen.control_frames.clear();
            if (fs::is_directory(fs::u8path(gen.control_video_path))) {
                if (!load_images_from_dir(gen.control_video_path, gen.control_frames, frames)) {
                    return nullptr;
                }
            } else if (!load_video_input(gen.control_video_path, gen.fps.value_or(16), size_t(frames), false, control)) {
                return nullptr;
            }
        }
        SDOptPtr options = gen.to_video_opt();
        if (!options || !set_video_inputs(options.get(), references, control.frames.get())) {
            return nullptr;
        }
        sd_result_t* result = nullptr;
        if (!generate_sd_video(ctx, options, &result)) {
            sd_result_free(result);
            return nullptr;
        }
        return result;
    }

}  // namespace

bool calibrate_cli_request(SDMode mode,
                           SDContextParams& ctx,
                           SDGenerationParams& gen,
                           const std::vector<VideoInput>& references,
                           CliCalibration& calibration) {
    if (ctx.profile != "calibrate" || (mode != IMG_GEN && mode != VID_GEN)) {
        return true;
    }

    sd_calibration::Settings settings;
    settings.plan_path     = ctx.calibration_file.empty() ? sd_calibration::default_plan_path() : ctx.calibration_file;
    settings.remeasure     = ctx.recalibrate;
    settings.steps         = gen.custom_sigmas ? std::max<int>(1, static_cast<int>(gen.custom_sigmas->size()) - 1)
                                               : gen.sample_params.sample_steps.value_or(20);
    settings.limit_percent = ctx.memory_guard > 0 ? ctx.memory_guard : 90;
    const nlohmann::json key =
        sd_calibration::make_key(sd_calibration::read_machine(), ctx, gen, mode == VID_GEN ? "vid_gen" : "img_gen");

    sd_calibration::Hooks hooks;
    hooks.run = [mode, &references](const SDContextParams& params, const SDGenerationParams& request,
                                    sd_calibration::Recorder& recorder, sd_error_code_t& error, std::string& message) {
        // to_context_opt() settles the backend assignments, so it works on a copy.
        SDContextParams settled = params;
        SDCtxPtr trial_ctx(create_sd_context(settled.to_context_opt()));
        if (trial_ctx == nullptr) {
            sd_calibration::last_failure(error, message);
            return false;
        }
        SDImageOwner prompt_image;
        serve_prompt_images(trial_ctx.get(), prompt_image);
        if (mode == VID_GEN) {
            return sd_calibration::run_trial_on(
                trial_ctx.get(), recorder, [&](sd_ctx_t* c) { return generate_video(c, request, references); }, error, message);
        }
        return sd_calibration::run_trial_on(
            trial_ctx.get(), recorder, [&](sd_ctx_t* c) { return sd_calibration::generate_image(c, request); }, error, message);
    };

    const sd_calibration::Outcome outcome = sd_calibration::calibrate(ctx, gen, key, settings, hooks);
    for (const std::string& line : sd_calibration::describe(outcome, settings)) {
        if (outcome.chosen) {
            LOG_INFO("%s", line.c_str());
        } else {
            LOG_ERROR("%s", line.c_str());
        }
    }
    if (!outcome.chosen) {
        return false;
    }
    sd_calibration::apply(outcome.candidate, ctx, gen);
    calibration.used      = true;
    calibration.plan_path = settings.plan_path;
    calibration.key       = key;
    return true;
}

void forget_failed_calibration(const CliCalibration& calibration) {
    const sd_error_code_t error = sd_get_last_error_code(nullptr, 0);
    if (!calibration.used || calibration.plan_path.empty() ||
        (error != SD_ERROR_OUT_OF_MEMORY && error != SD_ERROR_SHARED_MEMORY && error != SD_ERROR_BACKEND)) {
        return;
    }
    if (sd_calibration::forget_plan(calibration.plan_path, calibration.key)) {
        LOG_WARN("calibration: the profile it chose failed on this run; the next run with --profile calibrate measures again");
    }
}
