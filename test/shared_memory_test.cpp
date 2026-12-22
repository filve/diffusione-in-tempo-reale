// Test of the stop before shared memory (src/weights/shared_memory.* and its hook in Residency::reserve_device_capacity):
// an allocation larger than what a graphics card has free fails before it is tried, where the driver would put the rest
// in system RAM; one that fits runs even when it eats into the margin the capacity check keeps free. The residency is
// the real one, on the simulated card of test/fake_gpu.h: no model or GPU is needed.
// Build (from the repository root, after building the static library into build/):
//   c++ -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include -Iggml/src \
//       test/shared_memory_test.cpp build/libstable-diffusion.a build/ggml/src/libggml.a \
//       build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -ldl -lm -fopenmp -pthread \
//       -o shared_memory_test
// Run: ./shared_memory_test ; exit code 0 = all checks passed.
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>

#include "fake_gpu.h"
#include "weights/residency.h"
#include "weights/shared_memory.h"

using sd::AllocStatus;
using sd::weights::Residency;
using sd::weights::SharedMemoryPolicy;
using sd::weights::SharedMemoryStop;

static constexpr size_t MiB = size_t(1) << 20;
static constexpr size_t GiB = size_t(1) << 30;

static int failures = 0;

static void check(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "ok:  " : "FAIL:", what);
    failures += condition ? 0 : 1;
}

static bool has(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

static std::unique_ptr<sd::weights::LoraMerge> no_lora_merge() {
    return nullptr;
}

static DeviceMemoryRequest request_on(ggml_backend_t backend, size_t pending_bytes) {
    DeviceMemoryRequest request;
    request.compute_backend          = backend;
    request.owner_id                 = 1;
    request.pending_allocation_bytes = pending_bytes;
    request.graph                    = "unet";
    return request;
}

static AllocStatus reserve(Residency& residency, const DeviceMemoryRequest& request) {
    return residency.reserve_compute_backend_capacity(request, {}, {}, {}, nullptr);
}

static void test_policy(ggml_backend_t gpu, ggml_backend_t cpu) {
    auto parses = [](const char* text, SharedMemoryPolicy expected) {
        SharedMemoryPolicy policy = expected == SharedMemoryPolicy::Stop ? SharedMemoryPolicy::Allow : SharedMemoryPolicy::Stop;
        return sd::weights::parse_shared_memory_policy(text, policy) && policy == expected;
    };
    check(parses("", SharedMemoryPolicy::Auto) && parses("auto", SharedMemoryPolicy::Auto) &&
              parses("allow", SharedMemoryPolicy::Allow) && parses(" Stop ", SharedMemoryPolicy::Stop),
          "the policy is auto (also when empty), allow or stop");
    SharedMemoryPolicy policy = SharedMemoryPolicy::Stop;
    check(!sd::weights::parse_shared_memory_policy("never", policy) && policy == SharedMemoryPolicy::Stop,
          "any other word is refused and changes nothing");

    using sd::weights::stops_before_shared_memory;
    check(stops_before_shared_memory(SharedMemoryPolicy::Stop, gpu) && !stops_before_shared_memory(SharedMemoryPolicy::Allow, gpu),
          "stop applies to a graphics card, allow to none");
    check(!stops_before_shared_memory(SharedMemoryPolicy::Stop, cpu) && !stops_before_shared_memory(SharedMemoryPolicy::Stop, nullptr),
          "the CPU has no memory of its own to stay in");
    check(!stops_before_shared_memory(SharedMemoryPolicy::Auto, gpu),
          "auto leaves alone a card whose driver is not known to use shared memory");
}

static void test_missing_bytes() {
    DeviceMemoryCapacity capacity;
    capacity.margin_bytes           = 1024 * MiB;
    capacity.required_device_bytes  = 3814 * MiB;
    capacity.available_device_bytes = 3232 * MiB;
    check(sd::weights::missing_device_bytes(capacity) == 0,
          "a request that only eats into the margin lacks nothing: the real 3840x2176 pass of 14 December 2026, 2790 MiB "
          "with 3232 free on a 6 GiB card, stayed in the memory of the card");
    capacity.required_device_bytes = (1024 + 3300) * MiB;
    check(sd::weights::missing_device_bytes(capacity) == 68 * MiB, "past the free memory, what is missing is the difference");
    capacity.available_device_bytes = SIZE_MAX;
    check(sd::weights::missing_device_bytes(capacity) == 0, "a card that does not report its memory lacks nothing");
}

static void test_reservation(ggml_backend_t gpu) {
    // 300 MiB free: far under the margin of 512 MiB the capacity check would like to keep.
    fake_gpu::set_memory(1000 * MiB, 700 * MiB);
    {
        Residency residency(no_lora_merge);
        residency.set_shared_memory_policy(SharedMemoryPolicy::Stop);
        check(reserve(residency, request_on(gpu, 200 * MiB)) == AllocStatus::Success && residency.shared_memory_stop() == nullptr,
              "a request that fits runs, even without the margin");
        check(reserve(residency, request_on(gpu, 400 * MiB)) == AllocStatus::DeviceAllocFailed,
              "a request larger than the free memory fails before the allocation");
        const SharedMemoryStop* stop = residency.shared_memory_stop();
        check(stop != nullptr && stop->missing_bytes == 100 * MiB && stop->runtime_bytes == 400 * MiB && stop->weight_bytes == 0 &&
                  stop->free_bytes == 300 * MiB && stop->total_bytes == 1000 * MiB && stop->engine_bytes == 0 &&
                  stop->graph == "unet" && has(stop->device, "FAKE0") && has(stop->device, "Simulated graphics card"),
              "and leaves the figures of the stop");
        check(reserve(residency, request_on(gpu, 200 * MiB)) == AllocStatus::Success && residency.shared_memory_stop() == nullptr,
              "the next request that fits forgets the stop");
    }
    {
        Residency residency(no_lora_merge);
        residency.set_shared_memory_policy(SharedMemoryPolicy::Stop);
        auto quiet  = request_on(gpu, 400 * MiB);
        quiet.quiet = true;
        check(reserve(residency, quiet) == AllocStatus::DeviceAllocFailed && residency.shared_memory_stop() == nullptr,
              "a request with another way to go fails quietly, without a stop to report");
        auto lighter                     = request_on(gpu, 400 * MiB);
        lighter.recoverable              = true;
        lighter.can_retry_with_less_work = true;
        check(reserve(residency, lighter) == AllocStatus::DeviceAllocFailed && residency.shared_memory_stop() == nullptr,
              "and so does one with a lighter attempt ready, such as smaller VAE tiles");
        auto weights        = request_on(gpu, 400 * MiB);
        weights.recoverable = true;
        weights.graph       = nullptr;
        check(reserve(residency, weights) == AllocStatus::DeviceAllocFailed && residency.shared_memory_stop() != nullptr &&
                  residency.shared_memory_stop()->weight_bytes == 400 * MiB && residency.shared_memory_stop()->runtime_bytes == 0,
              "a weight load, which only asks for no warning, stops too");
    }
    {
        Residency residency(no_lora_merge);
        residency.set_shared_memory_policy(SharedMemoryPolicy::Allow);
        check(reserve(residency, request_on(gpu, 400 * MiB)) == AllocStatus::Success && residency.shared_memory_stop() == nullptr,
              "with allow the driver decides, as in upstream");
    }
    {
        Residency residency(no_lora_merge);
        check(reserve(residency, request_on(gpu, 400 * MiB)) == AllocStatus::Success,
              "and with auto on a card of another kind");
    }
    {
        Residency residency(no_lora_merge);
        residency.set_shared_memory_policy(SharedMemoryPolicy::Stop);
        residency.update_runtime_residency(7, gpu, 64 * MiB);
        auto request                   = request_on(gpu, 400 * MiB);
        request.runtime_resident_bytes = 32 * MiB;
        reserve(residency, request);
        const SharedMemoryStop* stop = residency.shared_memory_stop();
        check(stop != nullptr && stop->engine_bytes == 96 * MiB,
              "what the engine holds counts this run's buffers and those of its other runs");
    }
    {
        Residency residency(no_lora_merge);
        residency.set_shared_memory_policy(SharedMemoryPolicy::Stop);
        std::thread other_program([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            fake_gpu::set_memory(1000 * MiB, 100 * MiB);
        });
        const auto status = reserve(residency, request_on(gpu, 400 * MiB));
        other_program.join();
        check(status == AllocStatus::Success && residency.shared_memory_stop() == nullptr,
              "memory that comes free a moment later is waited for");
    }
}

static SharedMemoryStop example_stop() {
    SharedMemoryStop stop;
    stop.device        = "CUDA0 (NVIDIA GeForce RTX 3060 Laptop GPU)";
    stop.graph         = "unet";
    stop.component     = ModelComponent::Diffusion;
    stop.runtime_bytes = 4 * GiB + 512 * MiB;
    stop.weight_bytes  = 512 * MiB;
    stop.free_bytes    = 3 * GiB;
    stop.total_bytes   = 6 * GiB;
    stop.engine_bytes  = 1 * GiB;
    stop.missing_bytes = 2 * GiB;
    return stop;
}

static void test_message() {
    SharedMemoryStop stop = example_stop();
    std::string text      = describe(stop);
    std::printf("---\n%s\n---\n", text.c_str());
    check(has(text, "CUDA0 (NVIDIA GeForce RTX 3060 Laptop GPU)") && has(text, "unet (diffusion model), 5.00 GiB") &&
              has(text, "4.50 GiB of compute buffers") && has(text, "512 MiB of weights"),
          "the message says which card, what asked for memory and how much of what");
    check(has(text, "3.00 GiB of 6.00 GiB") && has(text, "this engine holds 1.00 GiB") && has(text, "other programs and the driver 2.00 GiB"),
          "what is free and who holds the rest");
    check(has(text, "missing 2.00 GiB") && has(text, "shared system memory") && has(text, "slower") && has(text, "end the process"),
          "and why it stopped");
    check(has(text, "already tried: one guidance branch at a time") && has(text, "every weight this step does not need was moved off the card"),
          "what it has already tried, for a diffusion model also one guidance branch at a time");
    // 2.5 GiB left for the buffers of 4.5: 55% of the area, 74% of the side.
    check(has(text, "74% of this width and height") && has(text, "--shared-memory allow"),
          "it offers the size that should fit, and the way to go on in shared memory");
    check(has(text, "closing the other programs that use the GPU may be enough"), "closing other programs, when they hold what is missing");

    stop.missing_bytes = 2 * GiB + 1 * MiB;
    check(has(describe(stop), "closing other programs would not be enough"), "which it rules out when they do not");

    stop              = example_stop();
    stop.weight_bytes = 3 * GiB;
    text              = describe(stop);
    check(has(text, "smaller weights") && !has(text, "width and height"), "no picture size is offered when the weights alone do not fit");

    stop              = example_stop();
    stop.weight_bytes = 0;
    text              = describe(stop);
    check(has(text, "unet (diffusion model), 4.50 GiB of compute buffers") && !has(text, "of weights"),
          "a request for buffers alone does not speak of weights");

    stop               = example_stop();
    stop.runtime_bytes = MiB / 10;
    stop.engine_bytes  = 0;
    text               = describe(stop);
    check(has(text, "under 1 MiB of compute buffers") && has(text, "this engine holds 0 MiB"), "a few bytes are not called zero");

    stop           = example_stop();
    stop.graph     = "clip";
    stop.component = ModelComponent::Conditioner;
    text           = describe(stop);
    check(has(text, "clip (text encoder)") && has(text, "--clip-on-cpu") && !has(text, "width and height") &&
              has(text, "already tried: every weight"),
          "a text encoder is offered the CPU, not a smaller picture");
    stop.graph     = "vae";
    stop.component = ModelComponent::VAE;
    text           = describe(stop);
    check(has(text, "vae (VAE)") && has(text, "--vae-on-cpu") && !has(text, "width and height") &&
              has(text, "already tried: the smallest tiles"),
          "and so is a VAE, whose tiles are already the smallest");

    stop.graph.clear();
    stop.component     = ModelComponent::Count;
    stop.runtime_bytes = 0;
    stop.weight_bytes  = 700 * MiB;
    text               = describe(stop);
    check(has(text, "asked by: the model weights, 700 MiB") && has(text, "--params-backend cpu"),
          "a load of weights alone is named as such, and offered the RAM");
}

int main() {
    fake_gpu::install();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t gpu = ggml_backend_dev_init(fake_gpu::detail::device(), nullptr);
    if (cpu == nullptr || gpu == nullptr) {
        std::printf("FAIL: no backend\n");
        return 1;
    }
    test_policy(gpu, cpu);
    test_missing_bytes();
    test_reservation(gpu);
    test_message();
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
