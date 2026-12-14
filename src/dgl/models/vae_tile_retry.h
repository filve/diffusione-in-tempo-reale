#ifndef __SD_DGL_MODELS_VAE_TILE_RETRY_H__
#define __SD_DGL_MODELS_VAE_TILE_RETRY_H__

#include "config.h"
#include "core/ggml_runner.h"
#include "core/tensor.hpp"

struct VAE;

namespace sd::dgl::models {

    // Marks the capacity failures of a runner as recoverable for one attempt: the device memory precheck then fails
    // an allocation that does not fit instead of trying it, and the caller retries with smaller tiles.
    class RecoverableCapacity {
        GGMLRunner& runner_;

    public:
        RecoverableCapacity(GGMLRunner& runner, bool recoverable)
            : runner_(runner) {
            runner_.set_capacity_failure_recoverable(recoverable);
        }
        ~RecoverableCapacity() { runner_.set_capacity_failure_recoverable(false); }
        RecoverableCapacity(const RecoverableCapacity&)            = delete;
        RecoverableCapacity& operator=(const RecoverableCapacity&) = delete;
    };

    // VAE encode that goes on with smaller tiles when the device runs out of memory, as the decode does.
    sd::Tensor<float> encode_with_tile_retry(::VAE& runner,
                                             int n_threads,
                                             const sd::Tensor<float>& input,
                                             const sd::TilingConfig& tiling,
                                             bool circular_x,
                                             bool circular_y);

}  // namespace sd::dgl::models

#endif  // __SD_DGL_MODELS_VAE_TILE_RETRY_H__
