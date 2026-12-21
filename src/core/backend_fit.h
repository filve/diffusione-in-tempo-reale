#ifndef __SD_BACKEND_FIT_H__
#define __SD_BACKEND_FIT_H__

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/max_vram.h"
#include "ggml.h"
#include "model_loader.h"
#include "stable-diffusion.h"
#include "weights/memory_budget.h"

namespace sd {
    struct TilingConfig;
}

namespace sd::backend_fit {

    using HostMemory    = sd::weights::HostMemory;
    using AvailableVRAM = sd::weights::AvailableVRAM;
    using DeviceBudget  = sd::weights::DeviceBudget;
    using sd::weights::available_host_memory;

    // The device enumeration behind sd::weights::select_default_backend(), physical_device_key() and
    // gpu_device_budgets(): a device that device health excludes has no budget, one under strain offers
    // less, and a card that two backends list counts once.
    std::string select_default_backend(const sd::MaxVramAssignment& budgets, const AvailableVRAM& available_vram = {});

    // Identifies the physical GPU; backends exposing the same card share it.
    std::string physical_device_key(ggml_backend_dev_t device);

    // Weight and compute budget of each physical GPU after --max-vram and reclaimable weights.
    // A card exposed by several backends is listed once, preferring CUDA when available.
    std::vector<DeviceBudget> gpu_device_budgets(const sd::MaxVramAssignment& budgets, const AvailableVRAM& available_vram = {});

    enum class MultiGpuMode {
        AUTO,
        ON,
        OFF,
    };

    struct Options {
        MultiGpuMode multi_gpu = MultiGpuMode::AUTO;
        std::string split_mode_spec;
        AvailableVRAM available_vram;
        size_t max_ram_bytes = 0;
    };

    // Accepts auto, on and off in any case; an empty string means auto.
    bool parse_multi_gpu_mode(const std::string& text, MultiGpuMode& mode);

    bool derive_backend_specs(ModelLoader& loader,
                              ggml_type override_wtype,
                              sd::MaxVramAssignment& budgets,
                              std::string& runtime_spec,
                              std::string& params_spec);

    // memory_guard_percent is raised from 0 when the plan runs a component on the CPU with its
    // weights read from disk: without the guard nothing would release them between segments.
    bool derive_backend_specs(ModelLoader& loader,
                              ggml_type override_wtype,
                              sd::MaxVramAssignment& budgets,
                              std::string& runtime_spec,
                              std::string& params_spec,
                              int& memory_guard_percent,
                              const Options& options);

    bool derive_backend_specs(ModelLoader& loader,
                              ggml_type override_wtype,
                              sd::MaxVramAssignment& budgets,
                              std::string& runtime_spec,
                              std::string& params_spec,
                              const AvailableVRAM& available_vram,
                              size_t max_ram_bytes = 0);

    bool prepare_vae_decode_retry_tiling(sd::TilingConfig& tiling_params,
                                         bool prefer_temporal_tiling,
                                         ggml_status status,
                                         int latent_tile_size_w,
                                         int latent_tile_size_h,
                                         int scale_factor);

    // Whether a VAE attempt with these latent tiles still has a lighter retry (smaller tiles, or tiling in time),
    // so that the device memory precheck may fail it instead of trying an allocation that does not fit.
    bool vae_tiles_can_shrink(const sd::TilingConfig& tiling_params,
                              bool prefer_temporal_tiling,
                              int latent_tile_size_w,
                              int latent_tile_size_h);

    // The encode counterpart of prepare_vae_decode_retry_tiling(), spatial only.
    bool prepare_vae_encode_retry_tiling(sd::TilingConfig& tiling_params,
                                         ggml_status status,
                                         int latent_tile_size_w,
                                         int latent_tile_size_h,
                                         int scale_factor);

}  // namespace sd::backend_fit

#endif  // __SD_BACKEND_FIT_H__
