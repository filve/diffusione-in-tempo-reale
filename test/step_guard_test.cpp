// Test of the step guard (src/runtime/step_guard.*): the --step-guard switch and its scope, the option and the error
// code, the decisions taken at every sampling step (invalid values, a picture without contrast, a step much slower
// than the others) and the two measures of a prediction (finite values, contrast of the quick RGB preview).
// No model or GPU is needed.
// Build (from the repository root, after building the static library into build/):
//   c++ -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include \
//       test/step_guard_test.cpp build/libstable-diffusion.a build/ggml/src/libggml.a \
//       build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -ldl -lm -fopenmp -pthread \
//       -o step_guard_test
// Run: ./step_guard_test ; exit code 0 = all checks passed.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "runtime/step_guard.h"
#include "stable-diffusion.h"

using namespace sd::guard;

static int failures = 0;

static void check(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "ok:  " : "FAIL:", what);
    failures += condition ? 0 : 1;
}

static bool has(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

static StepReport step(int index, int total, double contrast = 40, double seconds = -1) {
    StepReport report;
    report.step        = index;
    report.total_steps = total;
    report.contrast    = contrast;
    report.seconds     = seconds;
    return report;
}

static void check_switch() {
    StepGuardMode mode = StepGuardMode::Off;
    check(parse_step_guard_mode(nullptr, mode) && mode == StepGuardMode::On, "no value means on");
    check(parse_step_guard_mode("", mode) && mode == StepGuardMode::On, "an empty value means on");
    check(parse_step_guard_mode("warn", mode) && mode == StepGuardMode::Warn, "warn");
    check(parse_step_guard_mode("off", mode) && mode == StepGuardMode::Off, "off");
    check(parse_step_guard_mode("on", mode) && mode == StepGuardMode::On, "on");
    check(!parse_step_guard_mode("maybe", mode), "an unknown value is refused");

    check(current_step_guard().mode == StepGuardMode::On && !current_step_guard().watch_flatness,
          "outside a generation the guard is on and does not judge contrast");
    {
        StepGuardScope outer({StepGuardMode::Warn, true});
        {
            StepGuardScope inner({StepGuardMode::Off, false});
            check(current_step_guard().mode == StepGuardMode::Off, "the inner scope wins");
        }
        check(current_step_guard().mode == StepGuardMode::Warn && current_step_guard().watch_flatness,
              "the outer scope comes back");
    }
    check(current_step_guard().mode == StepGuardMode::On, "and the default after it");

    check(std::string(sd_error_code_name(SD_ERROR_STEP_GUARD)) == "step_guard", "the error code has a name");
    sd_img_gen_opt_t* options = sd_img_gen_opt_create();
    check(sd_opt_set_string(options, "step_guard", "warn") == SD_STATUS_OK, "step_guard is a generation option");
    check(sd_opt_set_string(options, "step_guard", "maybe") == SD_STATUS_INVALID_ARGUMENT,
          "and its value is checked when it is set");
    sd_opt_free(options);
}

static void check_invalid_values() {
    StepWatch on({StepGuardMode::On, true});
    StepReport nan = step(3, 20);
    nan.finite     = false;
    auto decision  = on.observe(nan);
    check(decision.verdict == StepVerdict::Stop && has(decision.message, "step 3 of 20") && has(decision.message, "NaN"),
          "invalid values stop the run at once, and the message names the step");
    check(has(decision.message, "--step-guard warn"), "and says how to let the run finish");

    StepWatch warn({StepGuardMode::Warn, true});
    check(warn.observe(nan).verdict == StepVerdict::Warn, "with warn, invalid values give a warning");
    check(warn.observe(nan).verdict == StepVerdict::Continue, "only once");

    StepWatch off({StepGuardMode::Off, true});
    check(off.observe(nan).verdict == StepVerdict::Continue, "off watches nothing");

    StepWatch inner({StepGuardMode::On, true});
    StepReport evaluation     = nan;
    evaluation.completes_step = false;
    check(inner.observe(evaluation).verdict == StepVerdict::Stop, "an evaluation inside a step is checked too");
}

static StepDecision feed_flat(StepWatch& watch, int total, const std::vector<double>& contrast) {
    StepDecision last;
    for (size_t i = 0; i < contrast.size(); ++i) {
        last = watch.observe(step(int(i) + 1, total, contrast[i]));
        if (last.verdict != StepVerdict::Continue)
            return last;
    }
    return last;
}

static void check_flat() {
    {
        StepWatch watch({StepGuardMode::On, true});
        int stopped_at = 0;
        for (int i = 1; i <= 20 && !stopped_at; ++i) {
            if (watch.observe(step(i, 20, 1.0)).verdict == StepVerdict::Stop)
                stopped_at = i;
        }
        check(stopped_at == 10, "a flat prediction stops at the third flat step from 40% of the steps on");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        auto decision = feed_flat(watch, 20, std::vector<double>(20, 1.0));
        check(has(decision.message, "contrast") && has(decision.message, "--hires") && has(decision.message, "--cfg-scale"),
              "the message says the picture has no contrast and what to change");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        std::vector<double> values(20, 1.0);
        values[9]    = 30;
        bool stopped = false;
        for (int i = 1; i <= 11; ++i)
            stopped = stopped || watch.observe(step(i, 20, values[i - 1])).verdict == StepVerdict::Stop;
        check(!stopped, "a step with contrast starts the count again");
    }
    {
        StepWatch watch({StepGuardMode::On, false});
        check(feed_flat(watch, 20, std::vector<double>(20, 1.0)).verdict == StepVerdict::Continue,
              "without watch_flatness (image to image) a flat picture is fine");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        check(feed_flat(watch, 7, std::vector<double>(7, 1.0)).verdict == StepVerdict::Continue,
              "runs shorter than 8 steps are not judged on contrast");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        check(feed_flat(watch, 20, std::vector<double>(20, -1.0)).verdict == StepVerdict::Continue,
              "an unknown contrast is never flat");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        check(feed_flat(watch, 20, std::vector<double>(20, kFlatContrast + 1)).verdict == StepVerdict::Continue,
              "a low contrast just above the threshold goes on");
    }
    {
        StepWatch watch({StepGuardMode::Warn, true});
        auto decision = feed_flat(watch, 20, std::vector<double>(20, 1.0));
        check(decision.verdict == StepVerdict::Warn, "with warn, a flat picture gives a warning");
    }
}

static StepDecision feed_times(StepWatch& watch, int total, const std::vector<double>& seconds, int* at = nullptr) {
    StepDecision last;
    for (size_t i = 0; i < seconds.size(); ++i) {
        last = watch.observe(step(int(i) + 1, total, 40, seconds[i]));
        if (last.verdict != StepVerdict::Continue) {
            if (at)
                *at = int(i) + 1;
            return last;
        }
    }
    return last;
}

static void check_slow_steps() {
    {
        StepWatch watch({StepGuardMode::On, true});
        int at        = 0;
        auto decision = feed_times(watch, 20, {9, 1, 1, 1, 1, 4}, &at);
        check(decision.verdict == StepVerdict::Warn && at == 6 && has(decision.message, "14 steps"),
              "a step three times slower than the others warns, with the steps left");
        check(watch.observe(step(7, 20, 40, 4)).verdict == StepVerdict::Continue, "once");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        check(feed_times(watch, 20, {5, 2, 2, 2, 5.5}).verdict == StepVerdict::Continue,
              "a step less than three times slower is fine");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        check(feed_times(watch, 20, {5, 0.3, 0.3, 0.3, 1.0}).verdict == StepVerdict::Continue,
              "a slower step less than 2 s above the others is fine");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        check(feed_times(watch, 20, {5, 1, 1, 9}).verdict == StepVerdict::Continue,
              "two earlier steps are not enough to judge");
    }
    {
        StepWatch watch({StepGuardMode::On, true});
        check(feed_times(watch, 20, {60, 1, 1, 1}).verdict == StepVerdict::Continue,
              "the first step, which loads the model, does not count");
    }
}

static sd::Tensor<float> latent(int width, int height, int channels, float value) {
    sd::Tensor<float> tensor({width, height, channels, 1});
    tensor.fill_(value);
    return tensor;
}

static void check_prediction() {
    auto flat = latent(16, 16, 4, 0.2f);
    check(preview_contrast(flat, VERSION_SDXL) < 0.5, "a constant prediction has no contrast");
    auto board = latent(16, 16, 4, 0.f);
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x)
            board.values()[x + 16 * y] = ((x + y) % 2) ? 1.f : -1.f;
    check(preview_contrast(board, VERSION_SDXL) > 20, "a pattern has contrast");
    check(preview_contrast(board, VERSION_SD1) > 20, "on SD 1.x too");
    check(preview_contrast(board, VERSION_WAN2) < 0, "no preview projection for this family: unknown");
    check(preview_contrast(latent(16, 16, 16, 0.2f), VERSION_FLUX) < 0.5, "16 channels on Flux");

    check(all_finite(flat), "finite values");
    flat.values()[5] = NAN;
    check(!all_finite(flat), "NaN found");
    flat.values()[5] = INFINITY;
    check(!all_finite(flat), "infinity found");
}

int main() {
    check_switch();
    check_invalid_values();
    check_flat();
    check_slow_steps();
    check_prediction();
    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
