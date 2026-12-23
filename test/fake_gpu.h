// A graphics card for the tests that need one on a machine without it. The work runs on the CPU, and the memory is
// counted the way a driver would: a total, what this process holds and what other programs hold.
//
// Like the drivers of Windows it never refuses an allocation: what does not fit in the free memory counts as shared
// system memory. spilled_peak() says how much ever went there, which no real driver tells a test.
//
// install() registers the card with ggml; call it before anything else of the library.
#ifndef __SD_TEST_FAKE_GPU_H__
#define __SD_TEST_FAKE_GPU_H__

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

namespace fake_gpu {

    struct Card {
        std::mutex mutex;
        size_t total        = size_t(8) << 30;
        size_t others       = 0;  // held by other programs
        size_t held         = 0;  // held by this process
        size_t held_peak    = 0;
        size_t spilled_peak = 0;

        size_t free_bytes() const {
            const size_t used = held + others;
            return used < total ? total - used : 0;
        }
        void take(size_t bytes) {
            std::lock_guard<std::mutex> lock(mutex);
            held += bytes;
            held_peak         = std::max(held_peak, held);
            const size_t used = held + others;
            spilled_peak      = std::max(spilled_peak, used > total ? used - total : 0);
        }
        void give_back(size_t bytes) {
            std::lock_guard<std::mutex> lock(mutex);
            held -= std::min(held, bytes);
        }
    };

    inline Card& card() {
        static Card instance;
        return instance;
    }

    // The memory of the card from now on; the peaks start again.
    inline void set_memory(size_t total, size_t others) {
        std::lock_guard<std::mutex> lock(card().mutex);
        card().total        = total;
        card().others       = others;
        card().held_peak    = card().held;
        card().spilled_peak = 0;
    }

    inline size_t held_peak() {
        std::lock_guard<std::mutex> lock(card().mutex);
        return card().held_peak;
    }

    inline size_t spilled_peak() {
        std::lock_guard<std::mutex> lock(card().mutex);
        return card().spilled_peak;
    }

    namespace detail {

        constexpr size_t kAlignment = 64;

        struct Block {
            void* data   = nullptr;
            size_t bytes = 0;
        };

        ggml_backend_buffer_type_t buffer_type();
        ggml_backend_dev_t device();

        inline void free_buffer(ggml_backend_buffer_t buffer) {
            auto* block = static_cast<Block*>(buffer->context);
            card().give_back(block->bytes);
            std::free(block->data);
            delete block;
        }
        inline void* get_base(ggml_backend_buffer_t buffer) {
            return static_cast<Block*>(buffer->context)->data;
        }
        inline void memset_tensor(ggml_backend_buffer_t, ggml_tensor* tensor, uint8_t value, size_t offset, size_t size) {
            std::memset(static_cast<char*>(tensor->data) + offset, value, size);
        }
        inline void set_tensor(ggml_backend_buffer_t, ggml_tensor* tensor, const void* data, size_t offset, size_t size) {
            std::memcpy(static_cast<char*>(tensor->data) + offset, data, size);
        }
        inline void get_tensor(ggml_backend_buffer_t, const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
            std::memcpy(data, static_cast<const char*>(tensor->data) + offset, size);
        }
        inline bool cpy_tensor(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {
            if (!ggml_backend_buffer_is_host(src->buffer) && src->buffer->buft != buffer_type()) {
                return false;
            }
            std::memcpy(dst->data, src->data, ggml_nbytes(src));
            return true;
        }
        inline void clear(ggml_backend_buffer_t buffer, uint8_t value) {
            auto* block = static_cast<Block*>(buffer->context);
            std::memset(block->data, value, block->bytes);
        }

        inline const char* buffer_type_name(ggml_backend_buffer_type_t) {
            return "FAKE0";
        }
        inline ggml_backend_buffer_t alloc_buffer(ggml_backend_buffer_type_t type, size_t size) {
            const size_t bytes = (std::max<size_t>(size, 1) + kAlignment - 1) / kAlignment * kAlignment;
            void* data         = std::aligned_alloc(kAlignment, bytes);
            if (data == nullptr) {
                return nullptr;
            }
            ggml_backend_buffer_i iface{};
            iface.free_buffer   = free_buffer;
            iface.get_base      = get_base;
            iface.memset_tensor = memset_tensor;
            iface.set_tensor    = set_tensor;
            iface.get_tensor    = get_tensor;
            iface.cpy_tensor    = cpy_tensor;
            iface.clear         = clear;
            card().take(bytes);
            return ggml_backend_buffer_init(type, iface, new Block{data, bytes}, size);
        }
        inline size_t alignment(ggml_backend_buffer_type_t) {
            return kAlignment;
        }
        inline bool is_host(ggml_backend_buffer_type_t) {
            return false;
        }

        inline ggml_backend_buffer_type_t buffer_type() {
            static ggml_backend_buffer_type type = [] {
                ggml_backend_buffer_type made{};
                made.iface.get_name      = buffer_type_name;
                made.iface.alloc_buffer  = alloc_buffer;
                made.iface.get_alignment = alignment;
                made.iface.is_host       = is_host;
                made.device              = device();
                return made;
            }();
            return &type;
        }

        inline const char* backend_name(ggml_backend_t) {
            return "FAKE0";
        }
        inline void backend_free(ggml_backend_t backend) {
            ggml_backend_free(static_cast<ggml_backend_t>(backend->context));
            delete backend;
        }
        inline ggml_status graph_compute(ggml_backend_t backend, ggml_cgraph* graph) {
            return ggml_backend_graph_compute(static_cast<ggml_backend_t>(backend->context), graph);
        }

        inline const char* device_name(ggml_backend_dev_t) {
            return "FAKE0";
        }
        inline const char* device_description(ggml_backend_dev_t) {
            return "Simulated graphics card";
        }
        inline void device_memory(ggml_backend_dev_t, size_t* free, size_t* total) {
            std::lock_guard<std::mutex> lock(card().mutex);
            *free  = card().free_bytes();
            *total = card().total;
        }
        inline enum ggml_backend_dev_type device_type(ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        }
        inline void device_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
            *props             = {};
            props->name        = device_name(dev);
            props->description = device_description(dev);
            props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
            device_memory(dev, &props->memory_free, &props->memory_total);
        }
        inline ggml_backend_t init_backend(ggml_backend_dev_t dev, const char*) {
            static ggml_guid guid = {0xfa, 0x4e, 0x6b, 0x01, 0x5d, 0x11, 0x4c, 0x0e, 0x9a, 0x2f, 0x77, 0x31, 0x08, 0xc4, 0x5b, 0x90};
            ggml_backend_t cpu    = ggml_backend_cpu_init();
            if (cpu == nullptr) {
                return nullptr;
            }
            auto* backend                = new ggml_backend{};
            backend->guid                = &guid;
            backend->iface.get_name      = backend_name;
            backend->iface.free          = backend_free;
            backend->iface.graph_compute = graph_compute;
            backend->device              = dev;
            backend->context             = cpu;
            return backend;
        }
        inline ggml_backend_buffer_type_t device_buffer_type(ggml_backend_dev_t) {
            return buffer_type();
        }
        inline bool supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
            return ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), op);
        }
        inline bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t type) {
            return type == buffer_type();
        }

        inline const char* reg_name(ggml_backend_reg_t) {
            return "FAKE";
        }
        inline size_t device_count(ggml_backend_reg_t) {
            return 1;
        }
        inline ggml_backend_dev_t get_device(ggml_backend_reg_t, size_t) {
            return device();
        }

        inline ggml_backend_reg_t reg() {
            static ggml_backend_reg instance = [] {
                ggml_backend_reg made{};
                made.api_version            = GGML_BACKEND_API_VERSION;
                made.iface.get_name         = reg_name;
                made.iface.get_device_count = device_count;
                made.iface.get_device       = get_device;
                return made;
            }();
            return &instance;
        }

        inline ggml_backend_dev_t device() {
            static ggml_backend_device instance = [] {
                ggml_backend_device made{};
                made.iface.get_name        = device_name;
                made.iface.get_description = device_description;
                made.iface.get_memory      = device_memory;
                made.iface.get_type        = device_type;
                made.iface.get_props       = device_props;
                made.iface.init_backend    = init_backend;
                made.iface.get_buffer_type = device_buffer_type;
                made.iface.supports_op     = supports_op;
                made.iface.supports_buft   = supports_buft;
                made.reg                   = reg();
                return made;
            }();
            return &instance;
        }

    }  // namespace detail

    inline void install() {
        ggml_backend_register(detail::reg());
    }

}  // namespace fake_gpu

#endif  // __SD_TEST_FAKE_GPU_H__
