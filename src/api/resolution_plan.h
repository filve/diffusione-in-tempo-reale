#ifndef __SD_API_RESOLUTION_PLAN_H__
#define __SD_API_RESOLUTION_PLAN_H__

#include <string>
#include <vector>

#include "config.h"
#include "model.h"
#include "model_definition.h"
#include "stable-diffusion.h"

// The start of the step guard: a text to image request far above the size its model is trained for loses the
// composition (repeated subjects, a scene that drifts from the prompt) or comes out flat, so it is generated at the
// native size first, where the composition is decided, and brought to the size asked with a second pass.
namespace sd::api {

    struct NativeSize {
        int side            = 0;      // 0: a family the step guard does not know, left alone
        double max_ratio    = 1.5;    // more pixels than this many times side x side get a second pass
        bool needs_guidance = false;  // --cfg-scale 1 would turn off guidance the model needs
    };

    NativeSize native_size(SDVersion version);

    struct ResolutionPlan {
        bool planned         = false;
        int base_width       = 0;
        int base_height      = 0;
        int hires_steps      = 0;
        float strength       = 0.45f;
        const char* upscaler = "lanczos";
        std::vector<std::string> warnings;
    };

    ResolutionPlan plan_resolution(int width,
                                   int height,
                                   int steps,
                                   float cfg_scale,
                                   bool text_to_image,
                                   bool hires_enabled,
                                   int multiple,
                                   const NativeSize& native);

    // Applies the plan to an image request before its program is built: with step_guard on it changes the request,
    // with warn it only suggests the options, with off it does nothing. Second-pass settings the caller gave stay.
    void apply_resolution_plan(const ModelDefinition& definition, const sd_opt_t* options, sd::ImageConfig& image);

}  // namespace sd::api

#endif  // __SD_API_RESOLUTION_PLAN_H__
