#include "dgl/models/vae_tile_retry.h"

#include "core/backend_fit.h"
#include "model/vae/vae.hpp"

namespace sd::dgl::models {

    sd::Tensor<float> encode_with_tile_retry(::VAE& runner,
                                             int n_threads,
                                             const sd::Tensor<float>& input,
                                             const sd::TilingConfig& tiling,
                                             bool circular_x,
                                             bool circular_y) {
        auto tiling_params     = runner.resolve_tiling_params(tiling);
        const int scale_factor = runner.get_scale_factor();
        const int64_t latent_w = input.shape()[0] / scale_factor;
        const int64_t latent_h = input.shape()[1] / scale_factor;
        for (;;) {
            int tile_size_w = static_cast<int>(latent_w);
            int tile_size_h = static_cast<int>(latent_h);
            float tile_overlap;
            if (tiling_params.enabled &&
                !runner.get_tile_sizes(tile_size_w, tile_size_h, tile_overlap, tiling_params, latent_w, latent_h)) {
                return {};
            }
            sd::Tensor<float> latents;
            {
                RecoverableCapacity recoverable(runner, sd::backend_fit::vae_tiles_can_shrink(tiling_params, false, tile_size_w, tile_size_h));
                latents = runner.encode(n_threads, input, tiling_params, circular_x, circular_y);
            }
            if (!latents.empty()) {
                return latents;
            }
            if (!sd::backend_fit::prepare_vae_encode_retry_tiling(tiling_params, runner.last_compute_status(),
                                                                  tile_size_w, tile_size_h, scale_factor)) {
                return {};
            }
        }
    }

}  // namespace sd::dgl::models
