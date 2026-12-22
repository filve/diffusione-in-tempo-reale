#include "weights/residency.h"

#include <algorithm>
#include <cstdint>

#include "core/device_health.h"
#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "weights/memory_budget.h"

// The memory guard (--memory-guard): reserve_device_capacity() frees memory until a request both fits and
// keeps its device under the guard threshold, and fits_compute_backend_capacity() runs a graph in segments
// on a device over the threshold. It lives apart from the residency files it hooks into.

namespace sd::weights {
    namespace {
        // On the CPU backend system RAM stands in for device memory. ggml reports no usable
        // free figure for the CPU device outside Windows, so availability comes from the OS probe.
        sd::MemoryWatchdog::Sample system_ram_sample(ggml_backend_t backend, size_t pending_allocation_bytes) {
            sd::MemoryWatchdog::Sample sample;
            size_t free_bytes = 0, total_bytes = 0;
            if (auto device = ggml_backend_get_device(backend)) {
                ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
            }
            const int64_t available = available_host_memory().available_bytes();
            if (total_bytes == 0 || available < 0) {
                return sample;
            }
            const size_t used  = total_bytes - std::min(static_cast<size_t>(available), total_bytes);
            sample.limit_bytes = total_bytes;
            sample.used_bytes  = pending_allocation_bytes > SIZE_MAX - used ? SIZE_MAX : used + pending_allocation_bytes;
            return sample;
        }
    }

    sd::MemoryWatchdog::Sample Residency::memory_guard_sample(const DeviceMemoryRequest& request) const {
        sd::MemoryWatchdog::Sample sample;
        if (!memory_watchdog_.enabled() || request.compute_backend == nullptr) {
            return sample;
        }
        if (sd_backend_is_cpu(request.compute_backend)) {
            return system_ram_sample(request.compute_backend, request.pending_allocation_bytes);
        }
        auto add             = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
        const size_t tracked = add(compute_backend_resident_bytes(request.compute_backend),
                                   add(other_runtime_resident_bytes(request.owner_id, request.compute_backend),
                                       request.runtime_resident_bytes));
        auto usage_ratio     = [](const sd::MemoryWatchdog::Sample& candidate) {
            return candidate.valid() ? static_cast<double>(candidate.used_bytes) / static_cast<double>(candidate.limit_bytes) : -1.0;
        };
        auto device = ggml_backend_get_device(request.compute_backend);
        if (device != nullptr) {
            size_t free_bytes = 0, total_bytes = 0;
            ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
            if (total_bytes > 0) {
                sd::MemoryWatchdog::Sample device_sample;
                device_sample.limit_bytes = total_bytes;
                // A free > total report (Vulkan budget underflow) means the device is exhausted.
                device_sample.used_bytes = free_bytes > total_bytes
                                               ? total_bytes
                                               : add(total_bytes - free_bytes, request.pending_allocation_bytes);
                device_sample.used_bytes -= std::min(device_sample.used_bytes, request.unreported_free_bytes);
                sample = device_sample;
            }
        }
        if (request.max_backend_bytes > 0 && request.max_backend_bytes != SIZE_MAX) {
            sd::MemoryWatchdog::Sample budget_sample;
            budget_sample.limit_bytes = request.max_backend_bytes;
            budget_sample.used_bytes  = add(tracked, request.pending_allocation_bytes);
            if (usage_ratio(budget_sample) > usage_ratio(sample)) {
                sample = budget_sample;
            }
        }
        return sample;
    }

    bool Residency::memory_guard_allows(const DeviceMemoryRequest& request) const {
        return memory_watchdog_.classify(memory_guard_sample(request)) == sd::MemoryWatchdog::Pressure::None;
    }

    // Weights read from disk into host memory become resident in system RAM, but the guard only
    // sees RAM that is already in use. Counting the weights this graph still has to load lets it
    // tell before loading whether the whole graph fits or has to run in segments.
    DeviceMemoryRequest Residency::with_streamed_weights(DeviceMemoryRequest request,
                                                         const std::vector<TensorState*>& states) const {
        std::vector<TensorState*> streamed;
        for (TensorState* state : states) {
            if (state != nullptr && state->residency_mode == ResidencyMode::Disk) {
                streamed.push_back(state);
            }
        }
        const size_t missing             = compute_backend_alloc_size(streamed, true);
        request.pending_allocation_bytes = missing > SIZE_MAX - request.pending_allocation_bytes
                                               ? SIZE_MAX
                                               : request.pending_allocation_bytes + missing;
        return request;
    }

    bool Residency::segmenting_can_save_memory(const std::vector<ggml_tensor*>& params, ggml_backend_t compute_backend) const {
        if (compute_backend == nullptr || !sd_backend_is_cpu(compute_backend)) {
            return true;
        }
        if (!memory_watchdog_.enabled()) {
            return false;
        }
        std::vector<TensorState*> states;
        if (!resolve(params, states, compute_backend)) {
            return false;
        }
        return std::any_of(states.begin(), states.end(), [](const TensorState* state) {
            return state != nullptr && state->residency_mode == ResidencyMode::Disk;
        });
    }

    DeviceMemoryRequest Residency::memory_guard_request(const DeviceMemoryRequest& request,
                                                        const std::vector<ggml_tensor*>& required_params) const {
        if (request.compute_backend == nullptr || !sd_backend_is_cpu(request.compute_backend)) {
            return request;
        }
        std::vector<TensorState*> states;
        if (!resolve(required_params, states, request.compute_backend)) {
            return request;
        }
        return with_streamed_weights(request, states);
    }

    bool Residency::memory_guard_ok(const DeviceMemoryRequest& request, const std::vector<ggml_tensor*>& required_params) const {
        if (!memory_watchdog_.enabled()) {
            return true;
        }
        return memory_guard_allows(memory_guard_request(request, required_params));
    }

    void Residency::memory_guard_observe(const DeviceMemoryRequest& request, const std::vector<ggml_tensor*>& required_params) {
        if (!memory_watchdog_.enabled() || request.compute_backend == nullptr) {
            return;
        }
        memory_watchdog_.observe(request.compute_backend,
                                 memory_guard_sample(memory_guard_request(request, required_params)),
                                 !sd_backend_is_cpu(request.compute_backend));
    }

    void Residency::memory_guard_unreachable(const DeviceMemoryRequest& request, const std::vector<ggml_tensor*>& required_params) {
        if (!memory_watchdog_.enabled() || request.compute_backend == nullptr) {
            return;
        }
        memory_guard_observe(request, required_params);
        if (memory_watchdog_.should_log_unreachable(request.compute_backend)) {
            LOG_WARN("memory guard: cannot reduce %s below %d%% usage, continuing under pressure",
                     ggml_backend_name(request.compute_backend), memory_watchdog_.threshold_percent());
            sd::note_memory_guard_unreachable(request.compute_backend, memory_watchdog_.threshold_percent());
        }
    }
}
