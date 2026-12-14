// Test of the start of the step guard (src/api/resolution_plan.*): the size each model family is trained for, and
// the plan for a text to image request far above it: the same proportions at the native size first, then a second
// pass to the size asked. No model or GPU is needed.
// Build (from the repository root, after building the static library into build/):
//   c++ -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include \
//       test/resolution_plan_test.cpp build/libstable-diffusion.a build/ggml/src/libggml.a \
//       build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -ldl -lm -fopenmp -pthread \
//       -o resolution_plan_test
// Run: ./resolution_plan_test ; exit code 0 = all checks passed.
#include <cmath>
#include <cstdio>
#include <string>

#include "api/resolution_plan.h"

using sd::api::apply_resolution_plan;
using sd::api::native_size;
using sd::api::plan_resolution;

static int failures = 0;

static void check(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "ok:  " : "FAIL:", what);
    failures += condition ? 0 : 1;
}

static sd::ImageConfig request(int width, int height, const char* step_guard = nullptr) {
    sd::ImageConfig image;
    image.width                          = width;
    image.height                         = height;
    image.sample_params.sample_steps     = 25;
    image.sample_params.guidance.txt_cfg = 7.f;
    image.step_guard                     = step_guard;
    return image;
}

static void check_apply() {
    const ModelDefinition* sdxl = find_model_definition(VERSION_SDXL);
    if (!sdxl) {
        check(false, "SDXL has a model definition");
        return;
    }
    sd_img_gen_opt_t* options = sd_img_gen_opt_create();
    auto image                = request(3840, 2160);
    apply_resolution_plan(*sdxl, options, image);
    check(image.width == 1344 && image.height == 768 && image.hires.enabled && image.hires.target_width == 3840 &&
              image.hires.target_height == 2160 && std::string(image.hires.upscaler) == "lanczos" &&
              image.hires.steps == 15 && image.hires.denoising_strength > 0.31f && image.hires.denoising_strength < 0.32f,
          "on: 3840x2160 on SDXL becomes 1344x768 with a second pass to 3840x2160");
    auto warned = request(3840, 2160, "warn");
    apply_resolution_plan(*sdxl, options, warned);
    check(warned.width == 3840 && warned.height == 2160 && !warned.hires.enabled, "warn keeps the request as asked");
    auto off = request(3840, 2160, "off");
    apply_resolution_plan(*sdxl, options, off);
    check(off.width == 3840 && off.height == 2160 && !off.hires.enabled, "off keeps the request as asked");
    uint8_t pixel[3] = {};
    auto edit        = request(3840, 2160);
    edit.init_image  = {1, 1, 3, pixel};
    apply_resolution_plan(*sdxl, options, edit);
    check(edit.width == 3840 && !edit.hires.enabled, "image to image keeps the request as asked");
    auto referenced             = request(3840, 2160);
    sd::Image reference         = {1, 1, 3, pixel};
    referenced.ref_images       = &reference;
    referenced.ref_images_count = 1;
    apply_resolution_plan(*sdxl, options, referenced);
    check(referenced.width == 3840 && !referenced.hires.enabled, "an edit with reference images keeps the request as asked");
    auto controlled          = request(3840, 2160);
    controlled.control_image = {1, 1, 3, pixel};
    apply_resolution_plan(*sdxl, options, controlled);
    check(controlled.width == 3840 && !controlled.hires.enabled, "a request with a control image keeps it as asked");

    sd_opt_set_int(options, "hires.steps", 5);
    sd_opt_set_float(options, "hires.denoising_strength", 0.3f);
    sd_opt_set_string(options, "hires.upscaler", "latent");
    auto own                     = request(3840, 2160);
    own.hires.steps              = 5;
    own.hires.denoising_strength = 0.3f;
    own.hires.upscaler           = "latent";
    apply_resolution_plan(*sdxl, options, own);
    check(own.width == 1344 && own.hires.enabled && own.hires.steps == 5 && own.hires.denoising_strength == 0.3f &&
              std::string(own.hires.upscaler) == "latent",
          "second-pass settings the caller gave stay");
    sd_opt_free(options);
}

int main() {
    check(native_size(VERSION_SD1).side == 512 && native_size(VERSION_SD2).side == 768 &&
              native_size(VERSION_SDXL).side == 1024 && native_size(VERSION_QWEN_IMAGE).side == 1328,
          "native sizes of SD 1.x, SD 2.x, SDXL and Qwen Image");
    check(native_size(VERSION_WAN2).side == 0, "a family the guard does not know is left alone");
    check(native_size(VERSION_CHROMA).side == 1024 && native_size(VERSION_FLUX_CONTROLS).side == 0 &&
              native_size(VERSION_CHROMA_RADIANCE).side == 0,
          "Chroma is planned like Flux, Flux control models and pixel models are left alone");

    auto p = plan_resolution(3840, 2160, 25, 7.f, true, false, 64, native_size(VERSION_SDXL));
    check(p.planned && p.base_width == 1344 && p.base_height == 768 && p.hires_steps == 15 &&
              std::fabs(p.strength - 0.9 / std::sqrt(3840.0 * 2160 / (1344.0 * 768))) < 1e-4 &&
              std::string(p.upscaler) == "lanczos",
          "3840x2160 on SDXL: 1344x768 first, then 15 steps of a Lanczos second pass at strength 0.32 "
          "(0.9 over an enlargement of 2.83)");
    check(plan_resolution(1856, 1856, 25, 7.f, true, false, 64, native_size(VERSION_SDXL)).strength == 0.45f &&
              plan_resolution(2048, 2048, 25, 7.f, true, false, 64, native_size(VERSION_SDXL)).strength == 0.45f,
          "up to twice the size the second pass keeps strength 0.45");
    check(plan_resolution(8192, 4608, 25, 7.f, true, false, 64, native_size(VERSION_SDXL)).strength == 0.25f,
          "the strength never goes below 0.25");
    check(plan_resolution(2688, 1536, 25, 7.f, true, false, 64, native_size(VERSION_SDXL)).base_width == 1344,
          "2688x1536 on SDXL starts from 1344 too");
    check(!plan_resolution(1536, 1024, 25, 7.f, true, false, 64, native_size(VERSION_SDXL)).planned,
          "one and a half times the native pixels stay as asked");
    check(plan_resolution(1600, 1024, 25, 7.f, true, false, 64, native_size(VERSION_SDXL)).planned,
          "more than that gets a plan");
    auto s = plan_resolution(1024, 1024, 20, 7.f, true, false, 64, native_size(VERSION_SD1));
    check(s.planned && s.base_width == 512 && s.base_height == 512 && s.hires_steps == 12, "1024x1024 on SD 1.x");
    check(!plan_resolution(1920, 1080, 20, 1.f, true, false, 16, native_size(VERSION_FLUX)).planned,
          "Flux keeps up to twice its pixels");
    auto f = plan_resolution(2560, 1440, 20, 1.f, true, false, 16, native_size(VERSION_FLUX));
    check(f.planned && f.base_width == 1360 && f.base_height == 768 && f.warnings.empty(),
          "2560x1440 on Flux starts from 1360x768, without a cfg warning");
    check(!plan_resolution(3840, 2160, 25, 7.f, false, false, 64, native_size(VERSION_SDXL)).planned,
          "image to image is left as asked");
    check(!plan_resolution(3840, 2160, 25, 7.f, true, true, 64, native_size(VERSION_SDXL)).planned,
          "a second pass the user asked for is left as asked");
    check(!plan_resolution(3840, 2160, 25, 7.f, true, false, 64, native_size(VERSION_WAN2)).planned,
          "an unknown family is left as asked");
    check(plan_resolution(3840, 2160, 4, 7.f, true, false, 64, native_size(VERSION_SDXL)).hires_steps == 2,
          "with few steps the second pass takes a few too");
    check(plan_resolution(3840, 2160, 1, 7.f, true, false, 64, native_size(VERSION_SDXL)).hires_steps == 1,
          "never fewer than one");

    auto cfg = plan_resolution(1024, 1024, 25, 1.f, true, false, 64, native_size(VERSION_SDXL));
    check(!cfg.planned && cfg.warnings.size() == 1 && cfg.warnings[0].find("--cfg-scale") != std::string::npos,
          "cfg 1 on SDXL is only a warning");
    check(plan_resolution(512, 512, 1, 1.f, true, false, 64, native_size(VERSION_SDXS_512_DS)).warnings.empty(),
          "SDXS is made for cfg 1: no warning");
    auto big = plan_resolution(2560, 2560, 20, 7.f, true, false, 64, native_size(VERSION_SD1));
    check(big.planned && big.warnings.size() == 1 && big.warnings[0].find("upscaler") != std::string::npos,
          "more than four times larger suggests an upscaler model");
    auto wide = plan_resolution(4096, 512, 25, 7.f, true, false, 64, native_size(VERSION_SDXL));
    check(wide.planned && wide.base_width % 64 == 0 && wide.base_height % 64 == 0 &&
              double(wide.base_width) * wide.base_height > 0.8 * 1024 * 1024,
          "an extreme aspect keeps the native area, on the model's multiple");
    auto thin = plan_resolution(131072, 64, 25, 7.f, true, false, 64, native_size(VERSION_SDXL));
    check(thin.planned && thin.base_height == 64, "a side never rounds down to nothing");

    check_apply();

    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
