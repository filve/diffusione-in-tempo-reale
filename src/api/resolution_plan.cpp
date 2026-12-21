#include "api/resolution_plan.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "api/options.h"
#include "core/util.h"
#include "model/vae/geometry.hpp"
#include "runtime/step_guard.h"

namespace sd::api {

    NativeSize native_size(SDVersion version) {
        if (version == VERSION_SDXS_512_DS || version == VERSION_SDXS_09)
            return {512, 1.5, false};
        if (sd_version_is_sd1(version))
            return {512, 1.5, true};
        if (sd_version_is_sd2(version))
            return {768, 1.5, true};
        if (sd_version_is_sdxl(version) || sd_version_is_sd3(version))
            return {1024, 1.5, true};
        if (version == VERSION_FLUX || version == VERSION_CHROMA)
            return {1024, 2.0, false};
        if (version == VERSION_QWEN_IMAGE)
            return {1328, 1.5, false};
        return {};
    }

    ResolutionPlan plan_resolution(int width,
                                   int height,
                                   int steps,
                                   float cfg_scale,
                                   bool text_to_image,
                                   bool hires_enabled,
                                   int multiple,
                                   const NativeSize& native) {
        ResolutionPlan plan;
        if (native.side <= 0)
            return plan;
        if (native.needs_guidance && cfg_scale <= 1.f)
            plan.warnings.push_back(sd_format(
                "step guard: --cfg-scale %.1f turns off the guidance this model needs, so "
                "the picture tends to come out washed out or flat; models made for it "
                "(Turbo, Lightning, LCM, DMD) are fine, otherwise try 5 to 7",
                cfg_scale));
        if (!text_to_image || hires_enabled || width <= 0 || height <= 0 || multiple <= 0)
            return plan;
        const double native_area = double(native.side) * native.side;
        const double area        = double(width) * height;
        if (area <= native.max_ratio * native_area)
            return plan;
        const double base_width  = std::sqrt(native_area * width / height);
        const double base_height = native_area / base_width;
        auto on_multiple         = [multiple](double size) {
            return std::max(multiple, int(std::lround(size / multiple)) * multiple);
        };
        plan.planned       = true;
        plan.base_width    = on_multiple(base_width);
        plan.base_height   = on_multiple(base_height);
        plan.hires_steps   = std::max(1, int(std::lround(0.6 * steps)));
        const double times = std::sqrt(area / (double(plan.base_width) * plan.base_height));
        // Above twice the size, 0.45 lets the second pass redraw what the first one composed: on Pony at 2.8 times
        // a castle came back with other towers. The strength shrinks with the enlargement instead.
        if (times > 2)
            plan.strength = float(std::max(0.25, 0.9 / times));
        if (times > 4)
            plan.warnings.push_back(sd_format(
                "step guard: the second pass enlarges %.1f times; above 4 times an upscaler "
                "model (--hires-upscaler with --hires-upscalers-dir) keeps more detail "
                "than Lanczos",
                times));
        return plan;
    }

    void apply_resolution_plan(const ModelDefinition& definition, const sd_opt_t* options, sd::ImageConfig& image) {
        sd::guard::StepGuardMode mode = sd::guard::StepGuardMode::On;
        sd::guard::parse_step_guard_mode(image.step_guard, mode);
        if (mode == sd::guard::StepGuardMode::Off)
            return;
        const auto native        = native_size(definition.version);
        const int multiple       = sd::vae::spatial_scale(definition.version) * definition.geometry.diffusion_down_factor;
        const int steps          = image.sample_params.custom_sigmas_count ? image.sample_params.custom_sigmas_count - 1
                                                                           : image.sample_params.sample_steps;
        const bool text_to_image = !image.init_image.data && !image.mask_image.data && !image.ref_images_count &&
                                   !image.control_image.data;
        const auto plan = plan_resolution(image.width, image.height, steps, image.sample_params.guidance.txt_cfg,
                                          text_to_image, image.hires.enabled, multiple, native);
        for (const auto& warning : plan.warnings)
            LOG_WARN("%s", warning.c_str());
        if (!plan.planned)
            return;
        const int hires_steps   = is_set(options, "hires.steps") && image.hires.steps > 0 ? image.hires.steps : plan.hires_steps;
        const float strength    = is_set(options, "hires.denoising_strength") ? image.hires.denoising_strength : plan.strength;
        const bool own_upscaler = is_set(options, "hires.upscaler");
        const char* upscaler    = own_upscaler ? image.hires.upscaler : plan.upscaler;
        const double times      = double(image.width) * image.height / (double(native.side) * native.side);
        const auto request      = sd_format(
            "step guard: %dx%d is %.1f times the pixels %s is trained for (%dx%d), and generated directly it tends to "
                 "lose the composition (repeated subjects, a scene that drifts from the prompt) or to come out flat",
            image.width, image.height, times, definition.name, native.side, native.side);
        if (mode == sd::guard::StepGuardMode::Warn) {
            LOG_WARN(
                "%s. Suggested: -W %d -H %d --hires%s --hires-width %d --hires-height %d --hires-steps %d "
                "--hires-denoising-strength %.2f",
                request.c_str(), plan.base_width, plan.base_height, own_upscaler ? "" : " --hires-upscaler Lanczos",
                image.width, image.height, hires_steps, strength);
            return;
        }
        LOG_WARN(
            "%s: generating %dx%d and reaching %dx%d with a second pass (%s, %d step%s, strength %.2f); "
            "--step-guard off keeps the request as asked",
            request.c_str(), plan.base_width, plan.base_height, image.width, image.height, upscaler, hires_steps,
            hires_steps == 1 ? "" : "s", strength);
        image.hires.enabled            = true;
        image.hires.target_width       = image.width;
        image.hires.target_height      = image.height;
        image.hires.upscaler           = upscaler;
        image.hires.steps              = hires_steps;
        image.hires.denoising_strength = strength;
        image.width                    = plan.base_width;
        image.height                   = plan.base_height;
    }

}  // namespace sd::api
