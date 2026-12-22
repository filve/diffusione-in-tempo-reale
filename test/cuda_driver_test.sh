#!/usr/bin/env bash
# Checks the code that a CUDA build compiles and a CPU build skips, without a GPU or the CUDA toolkit: only the CUDA
# headers are needed, for example the include directory of the nvidia-cuda-runtime-cu12 wheel.
#
#   bash test/cuda_driver_test.sh /path/to/cuda/include
#
# 1. The sources that CMakeLists.txt compiles with SD_USE_CUDA compile as a CUDA build compiles them.
# 2. test/cuda_driver_test.cpp, built with src/core/cuda_driver.cpp, passes with test/fake_cuda_driver.c as
#    libcuda.so.1 and with no driver at all.
# Exit code 0 = all checks passed.
set -euo pipefail
cd "$(dirname "$0")/.."

include=${1:-${CUDA_INCLUDE:-}}
if [ -z "$include" ] || [ ! -f "$include/cuda.h" ]; then
    echo "usage: $0 <directory with cuda.h> (or set CUDA_INCLUDE)" >&2
    exit 2
fi
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
CXX=${CXX:-c++}
CC=${CC:-cc}
flags=(-std=c++17 -DSD_USE_CUDA -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include -isystem "$include")
failures=0

sources=$(grep -o 'set_property(SOURCE [^)]*COMPILE_DEFINITIONS SD_USE_CUDA)' CMakeLists.txt | grep -o '[^ ]*\.cpp' || true)
if [ -z "$sources" ]; then
    echo "FAIL: CMakeLists.txt names no source compiled with SD_USE_CUDA"
    failures=$((failures + 1))
fi
for source in $sources; do
    if "$CXX" "${flags[@]}" -fsyntax-only "$source" 2> "$out/syntax.log"; then
        echo "ok:   $source compiles with SD_USE_CUDA"
    else
        echo "FAIL: $source does not compile with SD_USE_CUDA"
        head -20 "$out/syntax.log"
        failures=$((failures + 1))
    fi
done

if "$CC" -shared -fPIC -isystem "$include" test/fake_cuda_driver.c -o "$out/libcuda.so.1" 2> "$out/fake.log" &&
   "$CXX" "${flags[@]}" test/cuda_driver_test.cpp src/core/cuda_driver.cpp -ldl -o "$out/cuda_driver_test" 2> "$out/build.log"; then
    echo "--- with a fake driver"
    LD_LIBRARY_PATH="$out${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$out/cuda_driver_test" fake || failures=$((failures + 1))
    echo "--- without a driver"
    "$out/cuda_driver_test" none || failures=$((failures + 1))
else
    echo "FAIL: the driver test does not build"
    cat "$out/fake.log" "$out/build.log" 2> /dev/null | head -30
    failures=$((failures + 1))
fi

if [ "$failures" -eq 0 ]; then
    echo "ALL TESTS PASSED"
else
    echo "TESTS FAILED ($failures)"
    exit 1
fi
