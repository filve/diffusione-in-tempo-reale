#include "weights/residency.h"

#include <algorithm>
#include <chrono>
#include <thread>

#include "core/ggml_extend_backend.h"

// The stop before shared memory (--shared-memory), at the point where reserve_device_capacity() would go on to an
// allocation the device has no room for. It lives apart from the residency files it hooks into.

namespace sd::weights {
    bool Residency::stop_before_shared_memory(const DeviceMemoryRequest& request,
                                              const std::vector<ggml_tensor*>& required_params,
                                              DeviceMemoryCapacity capacity) {
        if (!stops_before_shared_memory(shared_memory_policy_, request.compute_backend) || missing_device_bytes(capacity) == 0) {
            return false;
        }
        // A driver can show late what was just freed, here or by another program: a short wait costs less than
        // giving up the run.
        ggml_backend_synchronize(request.compute_backend);
        sd_backend_clear_buffer_cache(request.compute_backend);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        do {
            capacity = inspect_compute_backend_capacity(request, required_params, DeviceMemoryCheck::Inspect);
            if (!capacity.valid || missing_device_bytes(capacity) == 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        } while (std::chrono::steady_clock::now() < deadline);

        SharedMemoryStop stop;
        auto device             = ggml_backend_get_device(request.compute_backend);
        const char* description = ggml_backend_dev_description(device);
        stop.device             = ggml_backend_dev_name(device);
        if (description != nullptr && *description != '\0') {
            stop.device += " (" + std::string(description) + ")";
        }
        stop.graph = request.graph != nullptr ? request.graph : "";
        std::vector<TensorState*> states;
        if (resolve(required_params, states, request.compute_backend) && !states.empty()) {
            stop.component = states.front()->component;
        }
        stop.missing_bytes = missing_device_bytes(capacity);
        stop.free_bytes    = capacity.available_device_bytes;
        const size_t asked = stop.free_bytes + stop.missing_bytes;
        stop.runtime_bytes = std::min(asked, request.pending_allocation_bytes);
        stop.weight_bytes  = asked - stop.runtime_bytes;
        if (request.graph == nullptr) {
            // A load of weights asks for its buffer directly, with no graph to run yet.
            std::swap(stop.runtime_bytes, stop.weight_bytes);
        }
        if (!capacity.pools.empty()) {
            auto add          = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
            const auto& pool  = capacity.pools.front();
            stop.total_bytes  = pool.total_bytes;
            stop.engine_bytes = add(add(pool.resident, pool.cached_bytes), request.runtime_resident_bytes);
        }
        shared_memory_stop_ = std::move(stop);
        return true;
    }
}
