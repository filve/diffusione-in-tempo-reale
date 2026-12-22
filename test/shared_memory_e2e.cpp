// Whole generations on a graphics card that is short of memory, through the public C API: a model larger than the card
// runs inside its memory, a run that would need shared system memory stops and says why, and the option shared_memory
// lets it go on. The card is the simulated one of test/fake_gpu.h, which counts what a real driver would hide.
// Build as test/run_unit_tests.sh does with shared_memory_test, then:
//   python3 test/make_sd15_synth.py /tmp/sd15_synth.safetensors
//   ./shared_memory_e2e /tmp/sd15_synth.safetensors ; exit code 0 = all checks passed.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "fake_gpu.h"
#include "stable-diffusion.h"

static constexpr size_t MiB = size_t(1) << 20;

static int failures = 0;
static std::mutex log_mutex;
static std::string log_text;
static std::string log_errors;

static void check(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "ok:  " : "FAIL:", what);
    std::fflush(stdout);
    failures += condition ? 0 : 1;
}

static void keep_log(enum sd_log_level_t level, const char* text, void*) {
    std::lock_guard<std::mutex> lock(log_mutex);
    log_text += text;
    if (level == SD_LOG_ERROR) {
        log_errors += text;
    }
}

struct Outcome {
    sd_status_t status   = SD_STATUS_OK;
    sd_error_code_t code = SD_ERROR_NONE;
    std::string message;
    std::vector<unsigned char> pixels;
    size_t held    = 0;
    size_t spilled = 0;
};

// With batched_cfg the diffusion model is alone on the card and its attention is the plain one, so what decides is the
// computing of the two guidance branches, together or one after the other.
static sd_ctx_t* open_context(const char* model, const char* shared_memory, const char* batched_cfg = nullptr) {
    sd_ctx_opt_t* options = sd_ctx_opt_create();
    bool ok               = sd_opt_set_string(options, "model_path", model) == SD_STATUS_OK;
    if (shared_memory != nullptr) {
        ok = ok && sd_opt_set_string(options, "shared_memory", shared_memory) == SD_STATUS_OK;
    }
    if (batched_cfg != nullptr) {
        ok = ok && sd_opt_set_string(options, "backend", "te=cpu,vae=cpu") == SD_STATUS_OK &&
             sd_opt_set_string(options, "flash_attn_mode", "off") == SD_STATUS_OK &&
             sd_opt_set_bool(options, "batched_cfg", strcmp(batched_cfg, "on") == 0) == SD_STATUS_OK;
    }
    sd_ctx_t* context = nullptr;
    ok                = ok && sd_ctx_create(options, &context) == SD_STATUS_OK;
    sd_opt_free(options);
    if (!ok) {
        std::printf("no context: %s\n", sd_get_last_error());
    }
    return context;
}

static Outcome generate(sd_ctx_t* context, size_t total, size_t others, int side = 64, int steps = 1) {
    fake_gpu::set_memory(total, others);
    sd_img_gen_opt_t* request = sd_img_gen_opt_create();
    sd_opt_set_string(request, "prompt", "a cat");
    sd_opt_set_int(request, "width", side);
    sd_opt_set_int(request, "height", side);
    sd_opt_set_int(request, "seed", 42);
    sd_opt_set_int(request, "sample.steps", steps);
    sd_opt_set_string(request, "step_guard", "off");
    const auto start    = std::chrono::steady_clock::now();
    sd_result_t* result = nullptr;
    Outcome outcome;
    outcome.status = sd_generate_image(context, request, &result);
    char message[4096];
    outcome.code    = sd_get_last_error_code(message, sizeof(message));
    outcome.message = message;
    outcome.held    = fake_gpu::held_peak();
    outcome.spilled = fake_gpu::spilled_peak();
    if (outcome.status == SD_STATUS_OK && sd_result_get_image_count(result) == 1) {
        const sd_tensor_t* image = sd_result_get_image(result, 0);
        const auto* bytes        = static_cast<const unsigned char*>(sd_tensor_data(image));
        outcome.pixels.assign(bytes, bytes + sd_tensor_byte_size(image));
    }
    sd_result_free(result);
    sd_opt_free(request);
    std::printf("      status %d, code %s, %.0f MiB of %.0f on the card at most, %.0f MiB in shared memory, %.1f s\n",
                int(outcome.status), sd_error_code_name(outcome.code), outcome.held / double(MiB), total / double(MiB),
                outcome.spilled / double(MiB), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return outcome;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.safetensors\n", argv[0]);
        return 2;
    }
    fake_gpu::install();
    sd_set_log_callback(keep_log, nullptr, false);
    const char* model = argv[1];

    sd_ctx_t* context = open_context(model, "stop");
    check(context != nullptr, "the context option shared_memory accepts stop");
    if (context == nullptr) {
        return 1;
    }
    const Outcome roomy = generate(context, 8192 * MiB, 0);
    check(roomy.status == SD_STATUS_OK && !roomy.pixels.empty() && roomy.held > 1500 * MiB && roomy.spilled == 0,
          "with room to spare the whole model sits on the card");
    sd_ctx_free(context);

    context             = open_context(model, "stop");
    const Outcome small = generate(context, 1024 * MiB, 0);
    check(small.status == SD_STATUS_OK && small.pixels == roomy.pixels && small.spilled == 0,
          "a model larger than the card runs in pieces inside its memory, with the same picture");

    // 260 MiB free: enough for the largest piece, not for the 512 MiB the capacity check would like to keep on top.
    const Outcome tight = generate(context, 1024 * MiB, 764 * MiB);
    check(tight.status == SD_STATUS_OK && tight.spilled == 0,
          "missing only the margin stops nothing: the run stays in the memory of the card");

    // Other programs leave less than one piece of the model needs.
    const Outcome stopped = generate(context, 1024 * MiB, 984 * MiB);
    check(stopped.status == SD_STATUS_OUT_OF_MEMORY && stopped.code == SD_ERROR_SHARED_MEMORY && stopped.spilled == 0,
          "a run the card has no room for stops before anything goes to shared memory");
    std::printf("---\n%s\n---\n", stopped.message.c_str());
    check(stopped.message.find("FAKE0 (Simulated graphics card)") != std::string::npos &&
              stopped.message.find("asked by:") != std::string::npos && stopped.message.find("missing") != std::string::npos &&
              stopped.message.find("--shared-memory allow") != std::string::npos,
          "the error is the whole explanation, from the card to what to change");

    const Outcome again = generate(context, 1024 * MiB, 0);
    check(again.status == SD_STATUS_OK && again.code == SD_ERROR_NONE && again.pixels == roomy.pixels && again.spilled == 0,
          "once the other programs are gone the same context works again");
    sd_ctx_free(context);

    context               = open_context(model, "allow");
    const Outcome allowed = generate(context, 1024 * MiB, 984 * MiB);
    check(allowed.status == SD_STATUS_OK && !allowed.pixels.empty() && allowed.spilled > 0,
          "with allow the same run goes on in shared memory");
    sd_ctx_free(context);

    context                 = open_context(model, nullptr);
    const Outcome automatic = generate(context, 1024 * MiB, 984 * MiB);
    check(automatic.status == SD_STATUS_OK && automatic.spilled > 0,
          "and so it does by default on a card whose driver is not known to do that by itself");
    sd_ctx_free(context);

    // The least memory one guidance branch at a time runs with, found by trying: together they need more.
    context    = open_context(model, "stop", "off");
    size_t fit = 150 * MiB;
    Outcome alone;
    do {
        fit += 5 * MiB;
        alone = generate(context, 1024 * MiB, 1024 * MiB - fit, 256, 2);
    } while (alone.code == SD_ERROR_SHARED_MEMORY && fit < 512 * MiB);
    sd_ctx_free(context);
    context = open_context(model, "stop", "on");
    log_text.clear();
    log_errors.clear();
    const Outcome together = generate(context, 1024 * MiB, 1024 * MiB - fit, 256, 2);
    check(alone.status == SD_STATUS_OK && together.status == SD_STATUS_OK && together.code == SD_ERROR_NONE &&
              together.pixels == alone.pixels && together.spilled == 0,
          "when the two guidance branches do not fit together they run one after the other, with the same picture");
    const size_t notice = log_text.find("one after the other");
    check(notice != std::string::npos && log_text.find("one after the other", notice + 1) == std::string::npos && log_errors.empty(),
          "and the log says so once for the whole pass, without an error");
    sd_ctx_free(context);

    if (failures != 0) {
        std::printf("\nlog of the library, last part:\n%s\n", log_text.substr(log_text.size() > 6000 ? log_text.size() - 6000 : 0).c_str());
    }
    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
