#include "weights/shared_memory.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>

#include "core/ggml_extend_backend.h"
#include "core/util.h"

namespace sd::weights {
    namespace {
        size_t add(size_t a, size_t b) {
            return b > SIZE_MAX - a ? SIZE_MAX : a + b;
        }

        std::string size_text(size_t bytes) {
            constexpr double MiB = 1024.0 * 1024.0;
            if (bytes > 0 && bytes < (size_t(1) << 20)) {
                return "under 1 MiB";
            }
            return bytes >= (size_t(1) << 30) ? sd_format("%.2f GiB", bytes / (1024.0 * MiB)) : sd_format("%.0f MiB", bytes / MiB);
        }

        std::string part_name(ModelComponent component) {
            switch (component) {
                case ModelComponent::Conditioner:
                    return "text encoder";
                case ModelComponent::Diffusion:
                case ModelComponent::HighNoiseDiffusion:
                    return "diffusion model";
                case ModelComponent::Count:
                    return "";
                default:
                    return model_component_name(component);
            }
        }

        std::string asked_by(const SharedMemoryStop& stop) {
            const std::string part  = part_name(stop.component);
            const std::string total = size_text(add(stop.runtime_bytes, stop.weight_bytes));
            if (stop.runtime_bytes == 0) {
                return (part.empty() ? "the model weights, " : "the weights of the " + part + ", ") + total;
            }
            std::string who = stop.graph.empty() ? part : stop.graph + (part.empty() ? "" : " (" + part + ")");
            if (who.empty()) {
                who = "a step of the run";
            }
            if (stop.weight_bytes == 0) {
                return who + ", " + total + " of compute buffers";
            }
            return who + ", " + total + ": " + size_text(stop.runtime_bytes) + " of compute buffers and " +
                   size_text(stop.weight_bytes) + " of weights";
        }

        // The lighter ways the engine takes by itself, and that did not make enough room.
        std::string already_tried(const SharedMemoryStop& stop) {
            const std::string moved = "every weight this step does not need was moved off the card";
            if (stop.runtime_bytes != 0 && (stop.component == ModelComponent::Diffusion || stop.component == ModelComponent::HighNoiseDiffusion)) {
                return "one guidance branch at a time; " + moved;
            }
            if (stop.runtime_bytes != 0 && stop.component == ModelComponent::VAE) {
                return "the smallest tiles; " + moved;
            }
            return moved;
        }

        // What makes this request smaller, without the full stop.
        std::string remedy(const SharedMemoryStop& stop) {
            if (stop.runtime_bytes == 0) {
                return "--params-backend cpu keeps the weights in RAM until they are needed";
            }
            if (stop.component == ModelComponent::Conditioner) {
                return "--clip-on-cpu computes the text encoder on the CPU";
            }
            if (stop.component == ModelComponent::VAE) {
                return "--vae-on-cpu computes the VAE on the CPU";
            }
            if (stop.free_bytes <= stop.weight_bytes) {
                return "a model with smaller weights, because these alone do not fit and a smaller picture would not help";
            }
            // The buffers grow at least as fast as the area of the picture, so this side is on the safe side.
            const double area = double(stop.free_bytes - stop.weight_bytes) / double(stop.runtime_bytes);
            const int side    = static_cast<int>(100.0 * std::sqrt(std::min(area, 1.0)));
            return sd_format("a picture (or an enlargement) with up to about %d%% of this width and height should fit", std::max(side, 1));
        }
    }

    bool parse_shared_memory_policy(const std::string& text, SharedMemoryPolicy& policy) {
        std::string value = trim(text);
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (value.empty() || value == "auto") {
            policy = SharedMemoryPolicy::Auto;
        } else if (value == "allow") {
            policy = SharedMemoryPolicy::Allow;
        } else if (value == "stop") {
            policy = SharedMemoryPolicy::Stop;
        } else {
            return false;
        }
        return true;
    }

    bool stops_before_shared_memory(SharedMemoryPolicy policy, ggml_backend_t backend) {
        auto device = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
        if (policy == SharedMemoryPolicy::Allow || device == nullptr || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return false;
        }
        if (policy == SharedMemoryPolicy::Stop) {
            return true;
        }
#ifdef _WIN32
        return sd_backend_is(backend, "CUDA") || sd_backend_is(backend, "Vulkan");
#else
        return false;
#endif
    }

    size_t missing_device_bytes(const DeviceMemoryCapacity& capacity) {
        const size_t wanted = capacity.required_device_bytes - std::min(capacity.required_device_bytes, capacity.margin_bytes);
        return wanted - std::min(wanted, capacity.available_device_bytes);
    }

    std::string describe(const SharedMemoryStop& stop) {
        const size_t others = stop.total_bytes - std::min(stop.total_bytes, add(stop.free_bytes, stop.engine_bytes));
        return "stopped before using shared system memory: not enough free memory on " + stop.device +
               "\n- asked by: " + asked_by(stop) +
               "\n- free on the card: " + size_text(stop.free_bytes) + " of " + size_text(stop.total_bytes) +
               "; this engine holds " + size_text(stop.engine_bytes) + ", other programs and the driver " + size_text(others) +
               "\n- why it stopped: the driver would put the missing " + size_text(stop.missing_bytes) +
               " in shared system memory, the RAM of the computer; every step would be much slower, and a later "
               "allocation there can end the process" +
               "\n- already tried: " + already_tried(stop) +
               "\n- to go on: " + remedy(stop) +
               (others >= stop.missing_bytes ? "; closing the other programs that use the GPU may be enough"
                                             : "; closing other programs would not be enough") +
               "; --shared-memory allow accepts the slowdown";
    }
}
