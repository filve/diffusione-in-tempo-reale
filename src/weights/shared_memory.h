#ifndef __SD_WEIGHTS_SHARED_MEMORY_H__
#define __SD_WEIGHTS_SHARED_MEMORY_H__

#include <cstddef>
#include <string>

#include "ggml-backend.h"
#include "model_component.h"
#include "weights/device_residency_manager.h"

// The stop before shared memory: some drivers never refuse an allocation that a graphics card has no room for, and
// put the rest in system RAM. The engine then computes across the PCIe bus, much slower, and a later allocation there
// can end the process. The stop makes such an allocation fail before it is tried, with the figures that explain why.
namespace sd::weights {
    enum class SharedMemoryPolicy {
        Auto,   // stop where drivers are known to do that: Windows, with CUDA and Vulkan
        Allow,  // let the driver decide
        Stop,   // stop on every graphics card
    };

    // Accepts auto (also the empty text), allow and stop; anything else returns false and changes nothing.
    bool parse_shared_memory_policy(const std::string& text, SharedMemoryPolicy& policy);
    // Never for the CPU or an integrated GPU, whose memory is the system RAM.
    bool stops_before_shared_memory(SharedMemoryPolicy policy, ggml_backend_t backend);

    // What the device lacks for the request itself. The margin a capacity check keeps free on top of it does not
    // count: a request that only eats into the margin stays in the memory of the card.
    size_t missing_device_bytes(const DeviceMemoryCapacity& capacity);

    struct SharedMemoryStop {
        std::string device;
        std::string graph;                                 // the graph that asked, empty for a load of weights alone
        ModelComponent component = ModelComponent::Count;  // the part of the model it runs, Count when unknown
        size_t runtime_bytes     = 0;                      // compute buffers asked for
        size_t weight_bytes      = 0;                      // weights to load with them
        size_t free_bytes        = 0;
        size_t total_bytes       = 0;
        size_t engine_bytes      = 0;  // what this engine holds on the device
        size_t missing_bytes     = 0;
    };

    // The whole explanation, a few lines long: what asked for memory, who holds it, why the engine stopped and what
    // to change.
    std::string describe(const SharedMemoryStop& stop);
}

#endif  // __SD_WEIGHTS_SHARED_MEMORY_H__
