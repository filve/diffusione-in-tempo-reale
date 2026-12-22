// Test of the memory guard inside weight residency (src/weights/residency_capacity.cpp and
// src/weights/residency_memory_guard.cpp): a reservation frees weight blocks until the request both fits and keeps
// the usage under the guard threshold, and still runs a request that fits when the threshold cannot be reached. On a
// device that reports frees late (Vulkan), the guard counts the release the device does not show yet, the same way
// the reservation's estimate does. The capacity steps of the reservation are scripted, and so is the guard except in
// the last checks, which run the real one on the CPU: no model or GPU is needed.
// Build (from the repository root, after building the static library into build/):
//   c++ -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include \
//       test/memory_guard_engine_test.cpp build/libstable-diffusion.a build/ggml/src/libggml.a \
//       build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -ldl -lm -fopenmp -pthread \
//       -o memory_guard_engine_test
// Run: ./memory_guard_engine_test ; exit code 0 = all checks passed.
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "ggml-cpu.h"
#include "weights/residency.h"

static int failures = 0;

static void check(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "ok:  " : "FAIL:", what);
    failures += condition ? 0 : 1;
}

static std::unique_ptr<sd::weights::LoraMerge> no_lora_merge() {
    return nullptr;
}

// Every eviction frees one block. The capacity fits once fits_after blocks are gone; until then the request misses
// the device estimate, and the budget too when over_budget is set.
class ScriptedCapacity : public sd::weights::Residency {
public:
    int blocks       = 4;
    int evicted      = 0;
    int fits_after   = 0;
    bool over_budget = false;

    ScriptedCapacity()
        : Residency(no_lora_merge) {}

private:
    DeviceMemoryCapacity inspect_compute_backend_capacity(const DeviceMemoryRequest&,
                                                          const std::vector<ggml_tensor*>&,
                                                          DeviceMemoryCheck,
                                                          bool) const override {
        DeviceMemoryCapacity capacity;
        capacity.required_device_bytes  = 100;
        capacity.available_device_bytes = evicted >= fits_after ? 100 : 50;
        if (over_budget) {
            capacity.required_budget_bytes  = 100;
            capacity.available_budget_bytes = evicted >= fits_after ? 100 : 50;
        }
        return capacity;
    }
    std::vector<WeightResidencyBlock> plan_reclaim(const DeviceMemoryRequest& request,
                                                   const std::vector<ggml_tensor*>&,
                                                   const std::vector<std::vector<ggml_tensor*>>&,
                                                   const std::vector<ggml_tensor*>&) const override {
        std::vector<WeightResidencyBlock> result;
        for (int i = evicted; i < blocks; ++i) {
            WeightResidencyBlock block;
            block.backend = request.compute_backend;
            block.bytes   = 10;
            result.push_back(block);
        }
        return result;
    }
    bool evict_compute_backend_block(const WeightResidencyBlock&, PrefetchBuffer*, const std::vector<ggml_tensor*>*) override {
        ++evicted;
        return true;
    }
};

// The guard is satisfied once guard_after blocks are gone, and never when guard_after is negative.
class ScriptedGuard : public ScriptedCapacity {
public:
    int guard_after       = 0;
    int unreachable_calls = 0;

private:
    bool memory_guard_ok(const DeviceMemoryRequest&, const std::vector<ggml_tensor*>&) const override {
        return guard_after >= 0 && evicted >= guard_after;
    }
    void memory_guard_observe(const DeviceMemoryRequest&, const std::vector<ggml_tensor*>&) override {}
    void memory_guard_unreachable(const DeviceMemoryRequest&, const std::vector<ggml_tensor*>&) override {
        ++unreachable_calls;
    }
};

// A device that reports frees late, as Vulkan's heap usage does: of each block of 60 bytes that goes, its free memory
// shows only shown_per_block bytes, so the request never fits by the device's figures, while the residency's own
// accounting sees each block go. The guard is satisfied once it counts guard_after blocks as freed but not yet
// reported, and never when guard_after is negative.
class LateFrees : public sd::weights::Residency {
public:
    int blocks                          = 4;
    int evicted                         = 0;
    int guard_after                     = 0;
    int unreachable_calls               = 0;
    size_t shown_per_block              = 0;
    mutable size_t guard_counted        = 0;
    size_t unreachable_counted          = 0;
    static constexpr size_t BLOCK_BYTES = 60;

    LateFrees()
        : Residency(no_lora_merge) {}

private:
    DeviceMemoryCapacity inspect_compute_backend_capacity(const DeviceMemoryRequest&,
                                                          const std::vector<ggml_tensor*>&,
                                                          DeviceMemoryCheck,
                                                          bool) const override {
        const size_t shown = size_t(evicted) * shown_per_block;
        DeviceMemoryCapacity capacity;
        capacity.required_device_bytes  = 100;
        capacity.available_device_bytes = 50 + shown;
        BufferPoolState pool;
        pool.device      = reinterpret_cast<ggml_backend_dev_t>(const_cast<LateFrees*>(this));
        pool.accounted   = true;
        pool.total_bytes = 1000;
        pool.free_bytes  = 50 + shown;
        pool.resident    = 400 - size_t(evicted) * BLOCK_BYTES;
        capacity.pools.push_back(pool);
        return capacity;
    }
    bool device_reports_frees_late(const DeviceMemoryRequest&, const DeviceMemoryCapacity&) const override {
        return true;
    }
    std::vector<WeightResidencyBlock> plan_reclaim(const DeviceMemoryRequest& request,
                                                   const std::vector<ggml_tensor*>&,
                                                   const std::vector<std::vector<ggml_tensor*>>&,
                                                   const std::vector<ggml_tensor*>&) const override {
        std::vector<WeightResidencyBlock> result;
        for (int i = evicted; i < blocks; ++i) {
            WeightResidencyBlock block;
            block.backend = request.compute_backend;
            block.bytes   = BLOCK_BYTES;
            result.push_back(block);
        }
        return result;
    }
    bool evict_compute_backend_block(const WeightResidencyBlock&, PrefetchBuffer*, const std::vector<ggml_tensor*>*) override {
        ++evicted;
        return true;
    }
    bool memory_guard_ok(const DeviceMemoryRequest& request, const std::vector<ggml_tensor*>&) const override {
        guard_counted = request.unreported_free_bytes;
        return guard_after >= 0 && request.unreported_free_bytes >= size_t(guard_after) * BLOCK_BYTES;
    }
    void memory_guard_observe(const DeviceMemoryRequest&, const std::vector<ggml_tensor*>&) override {}
    void memory_guard_unreachable(const DeviceMemoryRequest& request, const std::vector<ggml_tensor*>&) override {
        ++unreachable_calls;
        unreachable_counted = request.unreported_free_bytes;
    }
};

static DeviceMemoryRequest request_on(ggml_backend_t backend, size_t pending_bytes = 0) {
    DeviceMemoryRequest request;
    request.compute_backend          = backend;
    request.owner_id                 = 1;
    request.pending_allocation_bytes = pending_bytes;
    return request;
}

static bool run(sd::weights::Residency& residency, ggml_backend_t backend, size_t pending_bytes = 0) {
    return residency.reserve_compute_backend_capacity(request_on(backend, pending_bytes), {}, {}, {}, nullptr) ==
           sd::AllocStatus::Success;
}

// A request whose caller has a lighter attempt ready, such as smaller VAE tiles: the engine marks it both
// recoverable and able to retry with less work.
static bool run_recoverable(sd::weights::Residency& residency, ggml_backend_t backend) {
    auto request                     = request_on(backend);
    request.recoverable              = true;
    request.can_retry_with_less_work = true;
    return residency.reserve_compute_backend_capacity(request, {}, {}, {}, nullptr) == sd::AllocStatus::Success;
}

// A request that only reports a failure quietly, as an ordinary weight load does: it has no lighter attempt.
static bool run_quietly(sd::weights::Residency& residency, ggml_backend_t backend) {
    auto request        = request_on(backend);
    request.recoverable = true;
    return residency.reserve_compute_backend_capacity(request, {}, {}, {}, nullptr) == sd::AllocStatus::Success;
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (backend == nullptr) {
        std::printf("FAIL: no CPU backend\n");
        return 1;
    }
    {
        ScriptedGuard residency;
        const bool ok = run(residency, backend);
        check(ok && residency.evicted == 0 && residency.unreachable_calls == 0,
              "a request that fits under the guard threshold frees nothing");
    }
    {
        ScriptedGuard residency;
        residency.guard_after = 2;
        const bool ok         = run(residency, backend);
        check(ok && residency.evicted == 2 && residency.unreachable_calls == 0,
              "above the guard threshold, blocks are freed until the usage is under it");
    }
    {
        ScriptedGuard residency;
        residency.fits_after  = 1;
        residency.guard_after = 3;
        const bool ok         = run(residency, backend);
        check(ok && residency.evicted == 3 && residency.unreachable_calls == 0,
              "freeing goes on after the request fits, until the guard is satisfied too");
    }
    {
        ScriptedGuard residency;
        residency.guard_after = -1;
        const bool ok         = run(residency, backend);
        check(ok && residency.evicted == residency.blocks && residency.unreachable_calls == 1,
              "when the guard target is out of reach, a request that fits still runs and the guard is told once");
    }
    {
        ScriptedGuard residency;
        residency.fits_after  = 99;
        residency.over_budget = true;
        const bool ok         = run(residency, backend);
        check(!ok && residency.unreachable_calls == 0,
              "a request over the budget fails as before, without a guard warning");
    }
    {
        ScriptedGuard residency;
        residency.fits_after = 99;
        const bool ok        = run(residency, backend);
        check(ok && residency.evicted == residency.blocks && residency.unreachable_calls == 0,
              "a request short only of the device estimate goes on to the allocation, without a guard warning");
    }
    {
        ScriptedGuard residency;
        residency.fits_after = 99;
        const bool ok        = run_recoverable(residency, backend);
        check(!ok && residency.evicted == residency.blocks && residency.unreachable_calls == 0,
              "a recoverable request short of the device estimate fails before the allocation, after freeing what it "
              "can, so its caller retries lighter instead of spilling into shared memory");
    }
    {
        ScriptedGuard residency;
        residency.fits_after = 99;
        const bool ok        = run_quietly(residency, backend);
        check(ok && residency.evicted == residency.blocks && residency.unreachable_calls == 0,
              "a request with no lighter attempt, such as an ordinary weight load, still goes on to the allocation");
    }
    {
        LateFrees residency;
        const bool ok = run(residency, backend);
        check(ok && residency.evicted == 1 && residency.unreachable_calls == 0,
              "on a device that reports frees late, the request runs once the freed blocks cover what it lacks");
    }
    {
        LateFrees residency;
        residency.guard_after = 3;
        const bool ok         = run(residency, backend);
        check(ok && residency.evicted == 3 && residency.unreachable_calls == 0 &&
                  residency.guard_counted == 3 * LateFrees::BLOCK_BYTES,
              "there the guard counts the release the device does not report yet, and freeing goes on until it is "
              "satisfied");
    }
    {
        LateFrees residency;
        residency.guard_after = -1;
        const bool ok         = run(residency, backend);
        check(ok && residency.evicted == residency.blocks && residency.unreachable_calls == 1 &&
                  residency.unreachable_counted == size_t(residency.blocks) * LateFrees::BLOCK_BYTES,
              "and when its target is out of reach, the request still runs once every block is freed, and the guard "
              "is told once, with the whole release");
    }
    {
        LateFrees residency;
        residency.guard_after     = -1;
        residency.shown_per_block = 10;
        const bool ok             = run(residency, backend);
        check(ok && residency.evicted == residency.blocks &&
                  residency.unreachable_counted == size_t(residency.blocks) * (LateFrees::BLOCK_BYTES - 10),
              "what the device already reports of the release is not counted twice");
    }
    {
        LateFrees residency;
        residency.guard_after = -1;
        const bool ok         = run_recoverable(residency, backend);
        check(ok && residency.evicted == residency.blocks,
              "a recoverable request that fits by the estimate still runs, instead of failing for a lighter attempt");
    }
    // The real guard on the CPU, where system RAM stands in for device memory. A pending allocation as large as the
    // address space keeps the usage over any threshold.
    {
        sd::weights::Residency residency(no_lora_merge);
        check(residency.fits_compute_backend_capacity(request_on(backend, SIZE_MAX), {}, DeviceMemoryCheck::Inspect) &&
                  !residency.segmenting_can_save_memory({}, backend),
              "without a guard threshold the CPU runs a graph whole");
        residency.set_memory_guard_percent(90);
        check(!residency.fits_compute_backend_capacity(request_on(backend, SIZE_MAX), {}, DeviceMemoryCheck::Inspect),
              "a CPU request over the guard threshold runs in segments");
    }
    {
        ScriptedCapacity residency;
        residency.set_memory_guard_percent(90);
        const bool ok = run(residency, backend, SIZE_MAX);
        check(ok && residency.evicted == residency.blocks && !residency.prefetch_suspended_by_memory_guard(),
              "over the threshold on the CPU, every block is freed, a request that fits still runs, and RAM pressure "
              "does not suspend prefetch");
    }
    ggml_backend_free(backend);
    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
