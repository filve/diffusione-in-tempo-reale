// Test of the VAE retries with smaller tiles (src/core/backend_fit.cpp): which attempts can still fall back to
// smaller tiles, so that the device memory precheck fails them before an allocation that cannot fit, which tiles
// an attempt that ran out of memory takes next, and that the two always agree: an attempt marked as able to
// shrink always gets a retry. No model or GPU is needed.
// Build (from the repository root, after building the static library into build/):
//   c++ -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include \
//       test/vae_tile_retry_test.cpp build/libstable-diffusion.a build/ggml/src/libggml.a \
//       build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -ldl -lm -fopenmp -pthread \
//       -o vae_tile_retry_test
// Run: ./vae_tile_retry_test ; exit code 0 = all checks passed.
#include <cstdio>

#include "config.h"
#include "core/backend_fit.h"
#include "stable-diffusion.h"

static int failures = 0;

static void check(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "ok:  " : "FAIL:", what);
    failures += condition ? 0 : 1;
}

int main() {
    using sd::backend_fit::prepare_vae_tiling_retry;
    using sd::backend_fit::vae_tiles_can_shrink;
    // Each retry logs a warning, and the sweep below makes thousands.
    sd_set_log_callback([](enum sd_log_level_t, const char*, void*) {}, nullptr, false);

    const sd::TilingConfig whole{};
    check(vae_tiles_can_shrink(whole, false, 336, 192), "an attempt on the whole image can still go to tiles");
    check(vae_tiles_can_shrink(whole, false, 5, 4), "one axis above the smallest tile is enough");
    check(!vae_tiles_can_shrink(whole, false, 4, 4), "4x4 latent tiles are the smallest");
    check(vae_tiles_can_shrink(whole, true, 4, 4), "a video that can still tile in time can retry");
    sd::TilingConfig in_time{};
    in_time.temporal_tiling = true;
    check(!vae_tiles_can_shrink(in_time, true, 4, 4), "a video already tiled in time, at the smallest tile, cannot");

    sd::TilingConfig tiles{};
    tiles.rel_size_w = 0.5f;
    tiles.rel_size_h = 0.5f;
    check(prepare_vae_tiling_retry(tiles, false, GGML_STATUS_ALLOC_FAILED, 336, 192, 8) && tiles.enabled &&
              tiles.tile_size_w == 1344 && tiles.tile_size_h == 768 && tiles.rel_size_w == 0.f && tiles.rel_size_h == 0.f,
          "an attempt out of memory goes on with tiles of half the size, in image pixels");
    check(prepare_vae_tiling_retry(tiles, false, GGML_STATUS_ALLOC_FAILED, 168, 96, 8) && tiles.tile_size_w == 672 &&
              tiles.tile_size_h == 384,
          "and halves them again when they still do not fit");
    sd::TilingConfig failed{};
    check(!prepare_vae_tiling_retry(failed, false, GGML_STATUS_FAILED, 336, 192, 8) && !failed.enabled,
          "a failure that is not about memory is not retried");
    sd::TilingConfig smallest{};
    check(!prepare_vae_tiling_retry(smallest, false, GGML_STATUS_ALLOC_FAILED, 4, 4, 8) && !smallest.enabled,
          "no retry below the smallest tile");
    sd::TilingConfig video{};
    check(prepare_vae_tiling_retry(video, true, GGML_STATUS_ALLOC_FAILED, 4, 4, 8) && video.temporal_tiling && !video.enabled,
          "a video goes to tiles in time first");

    // A recoverable attempt fails before allocating, so one marked as able to shrink without a retry behind it
    // would fail the whole generation.
    int disagreements = 0;
    for (int temporal = 0; temporal < 2; ++temporal) {
        for (int prefer_temporal = 0; prefer_temporal < 2; ++prefer_temporal) {
            for (int w = 1; w <= 80; ++w) {
                for (int h = 1; h <= 80; ++h) {
                    sd::TilingConfig attempt{};
                    attempt.temporal_tiling = temporal != 0;
                    sd::TilingConfig retry  = attempt;
                    const bool can_shrink   = vae_tiles_can_shrink(attempt, prefer_temporal != 0, w, h);
                    const bool retried      = prepare_vae_tiling_retry(retry, prefer_temporal != 0, GGML_STATUS_ALLOC_FAILED, w, h, 8);
                    disagreements += can_shrink != retried ? 1 : 0;
                }
            }
        }
    }
    check(disagreements == 0, "every attempt marked as able to shrink gets a retry, and no other does");

    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
