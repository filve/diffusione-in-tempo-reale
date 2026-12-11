#include "startup_calibration.h"

#include <string>

#include "common/calibration.h"

bool calibrate_server_start(SDContextParams& ctx,
                            SDGenerationParams& default_gen,
                            const std::function<SDCtxPtr(const SDContextParams&, GenerationFailure&)>& create_context,
                            sd_profile::Level& base_level) {
    if (ctx.profile != "calibrate") {
        return true;
    }

    sd_calibration::Settings settings;
    settings.plan_path       = ctx.calibration_file.empty() ? sd_calibration::default_plan_path() : ctx.calibration_file;
    settings.remeasure       = ctx.recalibrate;
    settings.steps           = default_gen.sample_params.sample_steps.value_or(20);
    settings.limit_percent   = ctx.memory_guard > 0 ? ctx.memory_guard : 90;
    const nlohmann::json key = sd_calibration::make_key(sd_calibration::read_machine(), ctx, default_gen, "server");

    sd_calibration::Hooks hooks;
    hooks.run = [&create_context](const SDContextParams& params, const SDGenerationParams& request,
                                  sd_calibration::Recorder& recorder, sd_error_code_t& error, std::string& message) {
        GenerationFailure failure;
        SDCtxPtr trial_ctx = create_context(params, failure);
        if (trial_ctx == nullptr) {
            error   = failure.code == SD_ERROR_NONE ? SD_ERROR_UNKNOWN : failure.code;
            message = failure.message;
            return false;
        }
        return sd_calibration::run_trial_on(
            trial_ctx.get(), recorder, [&](sd_ctx_t* c) { return sd_calibration::generate_image(c, request); }, error, message);
    };

    LOG_INFO(
        "calibration: the profiles are measured on the default request of the server (--steps, -W, -H and the other "
        "generation options given at start); larger requests rely on the server stepping down when memory runs short");
    const sd_calibration::Outcome outcome = sd_calibration::calibrate(ctx, default_gen, key, settings, hooks);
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
    sd_calibration::apply(outcome.candidate, ctx, default_gen);
    base_level = outcome.candidate.level;
    return true;
}
