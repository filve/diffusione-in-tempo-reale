// Test of the VAE retries with smaller tiles (src/core/backend_fit.cpp): which attempts can still fall back to
// smaller tiles, so that the device memory precheck fails them before an allocation that cannot fit, and which
// tiles an encode that ran out of memory takes next. No model or GPU is needed.
// Build (from the repository root, after building the static library into build/):
//   c++ -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include \
//       test/vae_tile_retry_test.cpp build/libstable-diffusion.a build/ggml/src/libggml.a \
//       build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -ldl -lm -fopenmp -pthread \
//       -o vae_tile_retry_test
// Run: ./vae_tile_retry_test ; exit code 0 = all checks passed.
#include <cstdio>

#include "config.h"
#include "core/backend_fit.h"

static int failures = 0;

static void check(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "ok:  " : "FAIL:", what);
    failures += condition ? 0 : 1;
}

int main() {
    using sd::backend_fit::prepare_vae_encode_retry_tiling;
    using sd::backend_fit::vae_tiles_can_shrink;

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
    check(prepare_vae_encode_retry_tiling(tiles, GGML_STATUS_ALLOC_FAILED, 336, 192, 8) && tiles.enabled &&
              tiles.tile_size_w == 1344 && tiles.tile_size_h == 768 && tiles.rel_size_w == 0.f && tiles.rel_size_h == 0.f,
          "an encode out of memory goes on with tiles of half the size, in image pixels");
    check(prepare_vae_encode_retry_tiling(tiles, GGML_STATUS_ALLOC_FAILED, 168, 96, 8) && tiles.tile_size_w == 672 &&
              tiles.tile_size_h == 384,
          "and halves them again when they still do not fit");
    sd::TilingConfig failed{};
    check(!prepare_vae_encode_retry_tiling(failed, GGML_STATUS_FAILED, 336, 192, 8) && !failed.enabled,
          "a failure that is not about memory is not retried");
    sd::TilingConfig smallest{};
    check(!prepare_vae_encode_retry_tiling(smallest, GGML_STATUS_ALLOC_FAILED, 4, 4, 8) && !smallest.enabled,
          "no retry below the smallest tile");

    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
