// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "ggml-moe-exp1.h"
#include "ggml-moe-trace.h"
#include "ggml-moe-history.h"

static int64_t moe_prefetch_decode_step = -1;
static bool moe_prefetch_final_prefill = false;
void ggml_backend_moe_prefetch_step(int64_t decode_step) {
    moe_prefetch_decode_step = decode_step;
    moe_prefetch_final_prefill = false;
}
void ggml_backend_moe_prefetch_final_prefill(bool final_chunk) { moe_prefetch_final_prefill = final_chunk; }

#if defined(__linux__)
#include <errno.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/ioprio.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

struct alignas(64) moe_qos_state {
    std::atomic<int32_t> demand{0}, service{2600}, phase{0};
};
static_assert(sizeof(moe_qos_state)==64,"shared ABI");

class ggml_ssd_worker_pool {
public:
    struct load {
        size_t demand_queued = 0, speculative_queued = 0;
        int demand_active = 0, speculative_active = 0;
        uint64_t demand_bytes = 0, speculative_bytes = 0;
    };

    struct wc_stats {
        uint64_t expired_cancelled = 0;
        uint64_t edf_picks = 0;
    };

    explicit ggml_ssd_worker_pool(uint32_t n_workers, bool protect=false) : defense(protect) {
        n_workers = std::max<uint32_t>(1, n_workers);
        total_limit = int(n_workers);
        if(defense)n_workers=8;
        workers.reserve(n_workers);
        for (uint32_t i = 0; i < n_workers; ++i) {
            workers.emplace_back([this] {
                for (;;) {
                    work task;
                    bool wake_next = false;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        condition.wait(lock, [this] {
                            return (active_demand + active_speculative < total_limit &&
                                    (!tasks.empty() || (!speculative.empty() && active_speculative < effective_spec_limit()))) ||
                                   (stopping && tasks.empty() && speculative.empty());
                        });
                        if (stopping && tasks.empty() && speculative.empty()) {
                            return;
                        }
                        if (!tasks.empty()) {
                            task = std::move(tasks.front()); tasks.pop_front();
                            demand_queued_bytes -= task.bytes; ++active_demand; active_demand_bytes += task.bytes;
                        } else {
                            if (wc_spec_max > 0 && cur_pos_ptr != nullptr) {
                                const int64_t now_pos = cur_pos_ptr->load(std::memory_order_relaxed);
                                for (auto it = speculative.begin(); it != speculative.end(); ) {
                                    if (it->target_pos <= now_pos) {
                                        speculative_queued_bytes -= it->bytes;
                                        if (it->cancel_fn) { it->cancel_fn(); }
                                        it = speculative.erase(it);
                                        ++expired_cancelled;
                                    } else {
                                        ++it;
                                    }
                                }
                                if (speculative.empty()) {
                                    if (draining && tasks.empty() && !active_demand && !active_speculative) {
                                        condition.notify_all();
                                    }
                                    continue;
                                }
                                auto best = std::min_element(speculative.begin(), speculative.end(),
                                    [](const work & a, const work & b) {
                                        return std::tie(a.target_pos, a.rank) < std::tie(b.target_pos, b.rank);
                                    });
                                task = std::move(*best);
                                speculative.erase(best);
                                ++edf_picks;
                            } else {
                                task = std::move(speculative.front()); speculative.pop_front();
                            }
                            speculative_queued_bytes -= task.bytes; ++active_speculative; active_speculative_bytes += task.bytes;
                        }
                        if(qos)qos->demand.store(active_demand,std::memory_order_relaxed);
                        wake_next = (active_demand + active_speculative < total_limit) &&
                                    (!tasks.empty() || (!speculative.empty() && active_speculative < effective_spec_limit()));
                    }
                    if (wake_next) { condition.notify_one(); }
#if defined(__linux__)
                    if(defense){
                        static thread_local int current=-1;
                        int wanted=IOPRIO_PRIO_VALUE(task.speculative?IOPRIO_CLASS_IDLE:IOPRIO_CLASS_BE,0);
                        if(current!=wanted){
                            int rc=syscall(SYS_ioprio_set,IOPRIO_WHO_PROCESS,0,wanted);
                            if(rc && task.speculative)rc=syscall(SYS_ioprio_set,IOPRIO_WHO_PROCESS,0,IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE,7));
                            if(!rc)current=wanted;else ++priority_errors;
                        }
                    }
#endif
                    task.fn();
                    bool has_runnable = false;
                    bool notify_drain = false;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (task.speculative) {
                            --active_speculative; active_speculative_bytes -= task.bytes;
                        } else {
                            --active_demand; active_demand_bytes -= task.bytes;
                        }
                        if(qos)qos->demand.store(active_demand,std::memory_order_relaxed);
                        has_runnable = (active_demand + active_speculative < total_limit) &&
                                       (!tasks.empty() || (!speculative.empty() && active_speculative < effective_spec_limit()));
                        notify_drain = draining && tasks.empty() && speculative.empty() && !active_demand && !active_speculative;
                    }
                    if (notify_drain || wc_spec_max <= 0) {
                        condition.notify_all();
                    } else if (has_runnable) {
                        condition.notify_one();
                    }
                }
            });
        }
    }

    ~ggml_ssd_worker_pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        condition.notify_all();
        for (auto & worker : workers) {
            worker.join();
        }
    }

    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        draining = true;
        condition.wait(lock, [this] {
            return tasks.empty() && speculative.empty() && !active_demand && !active_speculative;
        });
        draining = false;
    }

    bool defense=false;
    std::atomic<int> service{2600};
    std::atomic<int> cur_total_limit{4};
    std::atomic<uint64_t> expansions{0},priority_errors{0};
    moe_qos_state *qos=nullptr;
    void sample(int elapsed,bool prefill) {
        if(!defense && !qos)return;
        const int prev = service.load(std::memory_order_relaxed);
        const int estimate = (15 * prev + elapsed) / 16;
        service.store(estimate, std::memory_order_relaxed);
        if(qos)qos->service.store(estimate, std::memory_order_relaxed);
        if(!defense)return;
        const int lim = cur_total_limit.load(std::memory_order_relaxed);
        if(lim==4 && estimate>4200){
            std::lock_guard<std::mutex> lock(mutex);
            if(total_limit==4 && (prefill || tasks.size()+active_demand>=3)){
                total_limit=8;cur_total_limit.store(8,std::memory_order_relaxed);++expansions;condition.notify_all();
            }
        }else if(lim==8 && estimate<3200){
            std::lock_guard<std::mutex> lock(mutex);
            if(total_limit==8 && tasks.empty()){
                total_limit=4;cur_total_limit.store(4,std::memory_order_relaxed);
            }
        }
    }

    void configure_wc(int wc_max, std::atomic<int64_t> * pos_ptr) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            wc_spec_max = wc_max;
            cur_pos_ptr = pos_ptr;
        }
        condition.notify_all();
    }

    std::shared_future<bool> submit(std::function<bool()> fn, bool low_priority = false, uint64_t tag = 0,
            uint64_t bytes = 0, int64_t target_pos = INT64_MAX, int rank = 0,
            std::function<void()> cancel_fn = {}) {
        auto promise = std::make_shared<std::promise<bool>>();
        std::shared_future<bool> result = promise->get_future().share();
        work w;
        w.fn = [promise, fn = std::move(fn)] {
            try { promise->set_value(fn()); } catch (...) { promise->set_exception(std::current_exception()); }
        };
        w.cancel_fn = [promise, cancel_fn = std::move(cancel_fn)] {
            if (cancel_fn) { cancel_fn(); }
            promise->set_value(false);
        };
        w.tag = tag; w.speculative = low_priority; w.bytes = bytes;
        w.target_pos = target_pos; w.rank = rank;
        bool should_wake = true;
        {
            std::lock_guard<std::mutex> lock(mutex);
            (low_priority ? speculative : tasks).push_back(std::move(w));
            (low_priority ? speculative_queued_bytes : demand_queued_bytes) += bytes;
            if (wc_spec_max > 0) {
                should_wake = (active_demand + active_speculative < total_limit) &&
                              (!low_priority || active_speculative < effective_spec_limit());
            }
        }
        if (should_wake) {
            condition.notify_one();
        }
        return result;
    }

    bool promote(uint64_t tag) {
        bool moved = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto it = speculative.begin(); it != speculative.end(); ++it) {
                if (it->tag == tag) {
                    speculative_queued_bytes -= it->bytes;
                    demand_queued_bytes += it->bytes;
                    it->speculative = false;
                    tasks.push_front(std::move(*it));
                    speculative.erase(it);
                    moved = true;
                    break;
                }
            }
        }
        if (moved) {
            if (wc_spec_max > 0) { condition.notify_one(); } else { condition.notify_all(); }
        }
        return moved;
    }

    bool cancel(uint64_t tag) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = speculative.begin(); it != speculative.end(); ++it) {
            if (it->tag == tag) {
                speculative_queued_bytes -= it->bytes;
                if (it->cancel_fn) { it->cancel_fn(); }
                speculative.erase(it);
                if (wc_spec_max <= 0) { condition.notify_all(); }
                return true;
            }
        }
        return false;
    }

    void set_speculative_limit(int limit) {
        GGML_ASSERT(limit > 0 && size_t(limit) <= workers.size());
        {
            std::lock_guard<std::mutex> lock(mutex);
            speculative_limit = limit;
        }
        condition.notify_all();
    }

    load current_load() {
        std::lock_guard<std::mutex> lock(mutex);
        return {tasks.size(), speculative.size(), active_demand, active_speculative,
                demand_queued_bytes + active_demand_bytes,
                speculative_queued_bytes + active_speculative_bytes};
    }

    wc_stats current_wc_stats() {
        std::lock_guard<std::mutex> lock(mutex);
        return {expired_cancelled, edf_picks};
    }

private:
    int effective_spec_limit() const {
        if (wc_spec_max <= 0) { return speculative_limit; }
        if (!tasks.empty()) { return 0; }
        const int free_workers = std::max(0, total_limit - active_demand);
        return std::min(free_workers, std::max(speculative_limit, wc_spec_max));
    }

    std::vector<std::thread>       workers;
    struct work {
        std::function<void()> fn;
        std::function<void()> cancel_fn;
        uint64_t tag = 0;
        bool speculative = false;
        uint64_t bytes = 0;
        int64_t target_pos = INT64_MAX;
        int rank = 0;
    };
    std::deque<work> tasks, speculative;
    uint64_t demand_queued_bytes = 0, speculative_queued_bytes = 0;
    uint64_t active_demand_bytes = 0, active_speculative_bytes = 0;
    uint64_t expired_cancelled = 0, edf_picks = 0;
    int active_demand = 0;
    int active_speculative = 0;
    int speculative_limit = 1;
    int total_limit = 1;
    int wc_spec_max = 0;
    std::atomic<int64_t> * cur_pos_ptr = nullptr;
    std::mutex                     mutex;
    std::condition_variable        condition;
    bool                           stopping = false;
    bool                           draining = false;
};

struct ggml_ssd_source_file {
    explicit ggml_ssd_source_file(const std::string & path) : path(path) {
#if defined(__linux__)
        fd_buffered = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        fd_direct   = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd_direct >= 0) {
            struct stat st = {};
            if (fstat(fd_direct, &st) == 0 && st.st_blksize > 0) {
                alignment = std::max<size_t>(4096, st.st_blksize);
            }
        }
#endif
    }

    ~ggml_ssd_source_file() {
#if defined(__linux__)
        if (fd_direct >= 0) {
            close(fd_direct);
        }
        if (fd_buffered >= 0) {
            close(fd_buffered);
        }
#endif
    }

    bool read(uint64_t offset, void * dst, size_t size, uint64_t & physical_bytes, bool & direct, uint64_t & bounce_bytes) const {
#if defined(__linux__)
        if (fd_direct >= 0) {
            if (offset % alignment == 0 && size % alignment == 0 && (uintptr_t) dst % alignment == 0 &&
                    read_exact(fd_direct, dst, size, offset)) {
                physical_bytes = size;
                direct = true;
                return true;
            }
            const uint64_t aligned_offset = offset - offset % alignment;
            const size_t prefix = offset - aligned_offset;
            const size_t aligned_size = ((prefix + size + alignment - 1) / alignment) * alignment;
            void * raw = nullptr;
            if (posix_memalign(&raw, alignment, aligned_size) == 0) {
                const bool ok = read_exact(fd_direct, raw, aligned_size, aligned_offset);
                if (ok) {
                    memcpy(dst, (const uint8_t *) raw + prefix, size);
                    free(raw);
                    physical_bytes = aligned_size;
                    bounce_bytes = size;
                    direct = true;
                    return true;
                }
                free(raw);
            }
        }

        if (fd_buffered >= 0 && read_exact(fd_buffered, dst, size, offset)) {
            physical_bytes = size;
            direct = false;
            return true;
        }
#else
        GGML_UNUSED(offset);
        GGML_UNUSED(dst);
        GGML_UNUSED(size);
        GGML_UNUSED(physical_bytes);
        GGML_UNUSED(direct);
        GGML_UNUSED(bounce_bytes);
#endif
        return false;
    }

    bool uses_direct_io() const {
#if defined(__linux__)
        return fd_direct >= 0;
#else
        return false;
#endif
    }

    std::string path;
    size_t alignment = 4096;

private:
#if defined(__linux__)
    static bool read_exact(int fd, void * dst, size_t size, uint64_t offset) {
        size_t done = 0;
        while (done < size) {
            const ssize_t n = pread(fd, (uint8_t *) dst + done, size - done, (off_t) (offset + done));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (n == 0) {
                return false;
            }
            done += n;
        }
        return true;
    }

    int fd_direct   = -1;
    int fd_buffered = -1;
#endif
};

class ggml_ssd_expert_cache {
public:
    struct aligned_buffer {
        std::unique_ptr<uint8_t[]> allocation;
        uint8_t * base = nullptr;
        size_t length = 0;
        size_t charged = 0;

        void resize(size_t size, size_t alignment) {
            if (size > SIZE_MAX - (alignment - 1)) { throw std::bad_alloc(); }
            charged = size + alignment - 1;
            allocation.reset(new uint8_t[charged]);
            const uintptr_t address = (uintptr_t) allocation.get();
            base = allocation.get() + (alignment - address % alignment) % alignment;
            length = size;
        }
        uint8_t * data() { return base; }
        size_t size() const { return length; }
    };

    struct entry {
        aligned_buffer          data;
        std::shared_future<bool> ready;
        uint64_t                 last_use = 0;
        uint64_t                 slot = 0;
        ggml_backend_t           copy_backend = nullptr;
        bool                     prefetched = false;
        bool                     prefill_prefetched = false;
        bool                     demanded = false;
        bool                     ssd_retained = false;
        uint16_t                 reuse_score = 0;
        int                      layer = -1;
        int64_t                  target_step = -1;
        int                      target_layer = -1;
        int                      handoff_layer = -1;
        int64_t                  protect_until_pos = -1;
        std::atomic<bool>        cancelled{false};
    };

    struct slice {
        std::shared_ptr<entry> block;
        size_t offset;
        size_t size;
        uint8_t * data() const { return block->data.data() + offset; }
    };

    ggml_ssd_expert_cache(size_t capacity, uint32_t n_workers, bool stats) :
        capacity(capacity), stats_enabled(stats), workers(n_workers,getenv("GGML_MOE_CONTENTION_DEFENSE") && atoi(getenv("GGML_MOE_CONTENTION_DEFENSE"))) {
        async_demand = getenv("GGML_MOE_ASYNC_DEMAND") && atoi(getenv("GGML_MOE_ASYNC_DEMAND")) == 1;
        verify_weights = getenv("GGML_MOE_VERIFY_WEIGHTS") && atoi(getenv("GGML_MOE_VERIFY_WEIGHTS")) == 1;
        if (const char * mode = getenv("GGML_MOE_PREFETCH")) { prefetch_mode = mode; }
        if (prefetch_mode != "none" && prefetch_mode[0] != 'b' && prefetch_mode != "oracle" && prefetch_mode != "cpu" && prefetch_mode != "cpu_history") {
            const char * filename = getenv("GGML_MOE_HISTORY_BANK");
            if (!filename) { GGML_ABORT("prefetch requires GGML_MOE_HISTORY_BANK"); }
            history_bank = std::make_shared<moe_history::bank>(filename);
            if (history_bank->storage_bytes() > 4 * 1024 * 1024) {
                GGML_ABORT("history bank exceeds experimental allowance");
            }
            moe_history::config options;
            options.mode = prefetch_mode;
            if (const char * v = getenv("GGML_MOE_PREFETCH_DISTANCE")) { options.distance = std::stoi(v); }
            if (const char * v = getenv("GGML_MOE_PREFETCH_COUNT")) { prefetch_count = std::stoi(v); }
            if (prefetch_count < 1 || prefetch_count > 128) { GGML_ABORT("invalid prefetch count"); }
            predictor.reset(new moe_history::predictor(history_bank, options));
        }
        if (prefetch_mode == "oracle") {
            history_bank = std::make_shared<moe_history::bank>(getenv("GGML_MOE_HISTORY_BANK"));
            for (const auto & request : history_bank->requests) {
                if (request.id == getenv("GGML_MOE_REQUEST_ID")) { oracle_request = &request; }
            }
            GGML_ASSERT(oracle_request);
        }
        if (prefetch_mode[0] == 'b') {
            prefetch_count = atoi(getenv("GGML_MOE_PREFETCH_COUNT"));
            prefetch_distance = atoi(getenv("GGML_MOE_PREFETCH_DISTANCE"));
            b_margin = atof(getenv("GGML_MOE_B_MARGIN"));
            if (prefetch_mode == "bguf") {
                prefill_prefetch_count = atoi(getenv("GGML_MOE_PREFILL_PREFETCH_COUNT"));
                prefill_prefetch_slots = atoi(getenv("GGML_MOE_PREFILL_PREFETCH_SLOTS"));
            }
        }
        if (prefetch_mode == "cpu" || prefetch_mode == "cpu_history") {
            prefetch_count = atoi(getenv("GGML_MOE_PREFETCH_COUNT"));
            prefetch_distance = atoi(getenv("GGML_MOE_PREFETCH_DISTANCE"));
            cpu_prefill_distance = prefetch_distance;
            cpu_decode_distance = prefetch_distance;
            prefill_prefetch_count = atoi(getenv("GGML_MOE_PREFILL_PREFETCH_COUNT"));
            prefill_prefetch_slots = atoi(getenv("GGML_MOE_PREFILL_PREFETCH_SLOTS"));
            cpu_decode_prefetch_slots = atoi(getenv("GGML_MOE_CPU_DECODE_PREFETCH_SLOTS"));
            cpu_decode_temporal_weight = atof(getenv("GGML_MOE_CPU_DECODE_TEMPORAL_WEIGHT"));
            b_margin = atof(getenv("GGML_MOE_B_MARGIN"));
        }
        if (prefetch_mode == "cpu") {
            cpu_async = atoi(getenv("GGML_MOE_CPU_ASYNC")) != 0;
            if (const char * v = getenv("GGML_MOE_CPU_PREFILL_DISTANCE")) { cpu_prefill_distance = atoi(v); }
            if (const char * v = getenv("GGML_MOE_CPU_DECODE_DISTANCE")) { cpu_decode_distance = atoi(v); }
            if (const char * v = getenv("GGML_MOE_CPU_PREFILL_IO_WORKERS")) { cpu_prefill_io_workers = atoi(v); }
            if (const char * v = getenv("GGML_MOE_CPU_DECODE_IO_WORKERS")) { cpu_decode_io_workers = atoi(v); }
            if (const char * v = getenv("GGML_MOE_CPU_CYCLIC_CACHE")) { cpu_cyclic_cache = atoi(v) != 0; }
            GGML_ASSERT(cpu_prefill_io_workers > 0 && cpu_prefill_io_workers <= int(n_workers));
            GGML_ASSERT(cpu_decode_io_workers > 0 && cpu_decode_io_workers <= int(n_workers));
            GGML_ASSERT(cpu_prefill_distance > 0 && cpu_prefill_distance < 48);
            GGML_ASSERT(cpu_decode_distance > 0 && cpu_decode_distance < 48);
            if (const char * v = getenv("GGML_MOE_CPU_PREFILL_EARLY_POLL")) { cpu_prefill_early_poll = atoi(v) != 0; }
            if (const char * v = getenv("GGML_MOE_CPU_HANDOFF_LAYERS")) { cpu_handoff_layers = atoi(v); }
            if (const char * v = getenv("GGML_MOE_CPU_SSD_AWARE")) { cpu_ssd_aware = atoi(v) != 0; }
            if (const char * v = getenv("GGML_MOE_CPU_SSD_MAX_SLOTS")) { cpu_ssd_max_slots = atoi(v); }
            if (const char * v = getenv("GGML_MOE_CPU_SSD_DEADLINE_SCALE")) { cpu_ssd_deadline_scale = atof(v); }
            if (const char * v = getenv("GGML_MOE_CPU_SSD_RETAIN")) { cpu_ssd_retain = atoi(v) != 0; }
            if (const char * v = getenv("GGML_MOE_CPU_SSD_REUSE")) { cpu_ssd_reuse = atoi(v) != 0; }
            if (const char * v = getenv("GGML_MOE_CPU_SSD_REUSE_DECAY_STEPS")) {
                cpu_ssd_reuse_decay_steps = atoi(v);
            }
            if (const char * v = getenv("GGML_MOE_CPU_SSD_ADMISSION_RATIO")) {
                cpu_ssd_admission_ratio = atof(v);
            }
            if (const char * v = getenv("GGML_MOE_CPU_DRAFT_MODEL")) {
                if (v[0]) { load_cpu_draft_model(v); }
            }
            GGML_ASSERT(cpu_ssd_max_slots >= cpu_decode_prefetch_slots);
            GGML_ASSERT(cpu_ssd_reuse_decay_steps > 0);
            GGML_ASSERT(cpu_ssd_admission_ratio >= 0 && cpu_ssd_admission_ratio <= 1);
            cpu_predict_workers.reset(new ggml_ssd_worker_pool(1));
        }
        if (prefetch_mode == "cpu_history") {
            cpu_transition.assign(128 * 128, 0);
            cpu_transition_total.assign(128, 1);
            for (int expert = 0; expert < 128; ++expert) { cpu_transition[expert * 128 + expert] = 1; }
        }
        if (const char * path = getenv("GGML_MOE_ROUTE_DUMP")) {
            if (path[0]) { route_dump.open(path, std::ios::binary); }
        }
#if defined(__linux__)
        if(const char *path=getenv("GGML_MOE_COMPRESSED_PACK");path && *path){
            exp_fd=open(path,O_RDONLY|O_DIRECT); GGML_ASSERT(exp_fd>=0);
            exp_dir.reset(new moe_exp1::directory);
            std::ifstream meta(path,std::ios::binary);meta.read((char*)exp_dir.get(),sizeof(*exp_dir));
            struct stat st;GGML_ASSERT(meta && !fstat(exp_fd,&st) && moe_exp1::valid(*exp_dir,st.st_size));
        }
        if(const char *path=getenv("GGML_MOE_QOS_SHM");path && *path){
            int fd=open(path,O_RDWR|O_CREAT,0600);GGML_ASSERT(fd>=0 && ftruncate(fd,64)==0);
            void *ptr=mmap(nullptr,64,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);close(fd);
            GGML_ASSERT(ptr!=MAP_FAILED);workers.qos=new(ptr) moe_qos_state;
        }
#endif
        if (const char * v = getenv("GGML_MOE_SLAB_POOL")) { slab_pool_enabled = atoi(v) != 0; }
        if (const char * v = getenv("GGML_MOE_WC_SPEC")) { wc_spec_max = atoi(v); }
        if (const char * v = getenv("GGML_MOE_BURST_PREFETCH")) { burst_prefetch_enabled = atoi(v) != 0; }
        if (const char * v = getenv("GGML_MOE_EVICT_PROTECT")) { evict_protect_enabled = atoi(v) != 0; }
        if (wc_spec_max > 0) {
            workers.configure_wc(wc_spec_max, &cur_pos);
        }
        GGML_LOG_INFO("ssd_moe_cache: capacity = %.2f MiB, workers = %u\n", capacity/1024.0/1024.0, n_workers);
    }

    ~ggml_ssd_expert_cache() {
        cpu_predict_workers.reset();
        workers.drain();
#if defined(__linux__)
        if(exp_fd>=0)close(exp_fd);
        if(workers.qos){workers.qos->service.store(2600);workers.qos->phase.store(0);munmap(workers.qos,64);workers.qos=nullptr;}
#endif
        GGML_LOG_INFO("moe_opt: comp_reads=%" PRIu64 " decomp_ms=%.3f disk_bytes=%" PRIu64 " logical_bytes=%" PRIu64 " expansions=%" PRIu64 " ioprio_errors=%" PRIu64 "\n",
            comp_reads.load(),decomp_us.load()/1000.,n_disk_bytes.load(),n_logical_bytes.load(),workers.expansions.load(),workers.priority_errors.load());
        if (has_cancelled.load(std::memory_order_acquire)) { reap_cancelled(); }
        for (const auto & value : entries) {
            value.second->ready.wait();
            if (value.second->prefetched && !value.second->demanded) {
                if (value.second->prefill_prefetched) { ++pf_prefill_unused; } else { ++pf_unused; }
            }
            if (value.second->copy_backend) { ggml_backend_synchronize(value.second->copy_backend); }
            moe_trace.emit("evict", value.first.tensor->name, value.first.expert, value.second->slot,
                    value.second->data.charged, "cache_destroy");
        }
        if (stats_enabled) {
            const auto wc = workers.current_wc_stats();
            GGML_LOG_INFO("moe_opt: slab=%d slab_allocs=%" PRIu64 " slab_reuses=%" PRIu64 " lazy_syncs=%" PRIu64
                    " wc_spec=%d wc_expired=%" PRIu64 " wc_reclaimed=%" PRIu64 " wc_edf=%" PRIu64
                    " burst=%d burst3=%" PRIu64 " burst4=%" PRIu64 " evict_protect=%d protect_marks=%" PRIu64 " protect_saved=%" PRIu64 "\n",
                    slab_pool_enabled, slab_allocs, slab_reuses, lazy_syncs,
                    wc_spec_max, wc.expired_cancelled, wc_reclaimed, wc.edf_picks,
                    burst_prefetch_enabled, burst_layers_3, burst_layers_4,
                    evict_protect_enabled, evict_protected_marks, evict_protected_saved);
            if (prefetch_mode == "cpu") {
                GGML_LOG_INFO("moe_prefetch_cpu: async=%d jobs=%" PRIu64 " expired=%" PRIu64
                        " pending=%zu router_bytes=%zu router_load_us=%" PRIu64 " snapshot_us=%" PRIu64
                        " compute_us=%" PRIu64 " draft_bytes=%zu draft_jobs=%" PRIu64 "\n", cpu_async, cpu_jobs, cpu_expired,
                        cpu_pending.size(), cpu_router_bytes, cpu_router_load_us, cpu_snapshot_us, cpu_compute_us.load(),
                        cpu_draft_bytes, cpu_draft_jobs.load());
                GGML_LOG_INFO("moe_prefetch_phase: early_issued=%" PRIu64 " handoff_pinned=%" PRIu64
                        " handoff_hits=%" PRIu64 " handoff_unused=%" PRIu64 " handoff_remaining=%zu\n",
                        cpu_early_issued, handoff_pinned, handoff_hits, handoff_unused, handoff_remaining);
                GGML_LOG_INFO("moe_prefetch_cache: cyclic=%d cyclic_evictions=%" PRIu64
                        " ssd_aware=%d ssd_reads=%" PRIu64 " ssd_service_us=%" PRIu64
                        " ssd_layer_us=%" PRIu64 " ssd_decisions=%" PRIu64 " ssd_slot_sum=%" PRIu64
                        " ssd_expanded=%" PRIu64 " ssd_pressure=%" PRIu64 " ssd_qpeak=%zu"
                        " ssd_qbytes=%" PRIu64 " ssd_retained=%" PRIu64 " ssd_retained_hits=%" PRIu64
                        " ssd_retained_evictions=%" PRIu64 " ssd_cancelled=%" PRIu64
                        " ssd_lfu_evictions=%" PRIu64 " ssd_admission_skipped=%" PRIu64 "\n",
                        cpu_cyclic_cache, cyclic_evictions, cpu_ssd_aware, ssd_decode_reads.load(),
                        ssd_decode_service_ewma_us.load(), cpu_decode_layer_ewma_us, ssd_slot_decisions,
                        ssd_slot_sum, ssd_slot_expanded, ssd_demand_pressure, ssd_queue_peak,
                        ssd_queue_bytes_peak, ssd_retained, ssd_retained_hits, ssd_retained_evictions,
                        ssd_cancelled, ssd_lfu_evictions, ssd_admission_skipped);
            }
            report(true);
            GGML_LOG_INFO("moe_prefetch: mode=%s demand=%" PRIu64 " miss=%" PRIu64 " natural=%" PRIu64
                    " issued=%" PRIu64 " ready=%" PRIu64 " late=%" PRIu64 " unused=%" PRIu64
                    " skipped=%" PRIu64 " bytes=%" PRIu64 " predict_us=%" PRIu64
                    " wait_us=%" PRIu64 " reclaim_us=%" PRIu64 " peak_bytes=%zu score_sync_us=%" PRIu64 " score_events=%" PRIu64 "\n",
                    prefetch_mode.c_str(), pf_demand, pf_miss, pf_natural, pf_issued, pf_ready, pf_late,
                    pf_unused, pf_skipped, pf_bytes, pf_predict_us, pf_wait_us, pf_reclaim_us, peak_bytes, pf_score_sync_us, pf_score_events);
            GGML_LOG_INFO("moe_prefetch_prefill: mode=%s demand=%" PRIu64 " miss=%" PRIu64 " natural=%" PRIu64
                    " issued=%" PRIu64 " ready=%" PRIu64 " late=%" PRIu64 " unused=%" PRIu64
                    " skipped=%" PRIu64 " bytes=%" PRIu64 " predict_us=%" PRIu64
                    " score_sync_us=%" PRIu64 " score_events=%" PRIu64 " wait_us=%" PRIu64 "\n",
                    prefetch_mode.c_str(), pf_prefill_demand, pf_prefill_miss, pf_prefill_natural,
                    pf_prefill_issued, pf_prefill_ready, pf_prefill_late, pf_prefill_unused,
                    pf_prefill_skipped, pf_prefill_bytes, pf_prefill_predict_us,
                    pf_prefill_score_sync_us, pf_prefill_score_events, pf_prefill_wait_us);
        }
    }

    void register_tensor(const ggml_tensor * tensor, const char * path, uint64_t file_offset,
            size_t record_size = 0, size_t slice_offset = 0, const ggml_tensor * group = nullptr) {
        std::shared_ptr<ggml_ssd_source_file> file;
        auto file_it = files.find(path);
        if (file_it == files.end()) {
            file = std::make_shared<ggml_ssd_source_file>(path);
            files.emplace(path, file);
            GGML_LOG_INFO("ssd_moe_cache: source %s (%s)\n", path, file->uses_direct_io() ? "O_DIRECT" : "buffered pread");
        } else {
            file = file_it->second;
        }
        const source value = { std::move(file), file_offset, tensor, group ? group : tensor, record_size, slice_offset };
        sources[tensor] = value;
        sources_by_name[ggml_get_name(tensor)] = value;
        int layer = -1;
        if (record_size && slice_offset == 0 && sscanf(tensor->name, "blk.%d.", &layer) == 1) {
            layer_sources[layer] = tensor;
        }
    }

    bool is_packed(const ggml_tensor * tensor) const {
        const auto it = sources_by_name.find(ggml_get_name(tensor));
        return it != sources_by_name.end() && it->second.record_size != 0;
    }

    void clear_copy_backend(ggml_backend_t b) {
        if (!b || !slab_pool_enabled) { return; }
        for (auto & kv : entries) {
            if (kv.second->copy_backend == b) { kv.second->copy_backend = nullptr; }
        }
    }

    std::vector<slice> acquire(
            const ggml_tensor * tensor,
            const std::vector<int32_t> & expert_ids,
            int64_t n_expert,
            size_t expert_size,
            ggml_backend_t backend, bool speculative = false,
            int64_t target_pos = INT64_MAX, int rank = 0) {
        source tensor_source;
        const auto source_it = sources.find(tensor);
        if (source_it != sources.end()) {
            tensor_source = source_it->second;
        } else {
            const auto name_it = sources_by_name.find(ggml_get_name(tensor));
            if (name_it == sources_by_name.end()) {
                return {};
            }
            tensor_source = name_it->second;
        }
        if (expert_ids.empty()) {
            return {};
        }

        const size_t padding = std::min<size_t>(expert_size, 512);
        const ggml_tensor * cache_tensor = tensor_source.group;
        const size_t alignment = tensor_source.file->alignment;
        const bool packed = tensor_source.record_size != 0;
        int layer = -1;
        sscanf(tensor->name, "blk.%d.", &layer);
        if (has_cancelled.load(std::memory_order_acquire)) { reap_cancelled(); }
        if(!speculative && workers.qos) workers.qos->phase.store(moe_prefetch_decode_step<0?1:2,std::memory_order_relaxed);
        if (!speculative && packed && prefetch_mode == "cpu" && io_prefill != (moe_prefetch_decode_step < 0)) {
            io_prefill = moe_prefetch_decode_step < 0;
            workers.set_speculative_limit(io_prefill ? cpu_prefill_io_workers : cpu_decode_io_workers);
        }
        if (!speculative && packed && prefetch_mode == "cpu") { poll_cpu_predictions(layer, backend); }
        if (!speculative && packed && moe_prefetch_decode_step >= 0 && handoff_remaining) {
            // Release at the first Decode deadline. Current demand is protected by requested below.
            for (auto & value : entries) {
                auto & item = *value.second;
                if (item.handoff_layer < 0 || (moe_prefetch_decode_step == 0 && item.handoff_layer > layer)) { continue; }
                const bool used = moe_prefetch_decode_step == 0 && item.handoff_layer == layer &&
                    std::find(expert_ids.begin(), expert_ids.end(), value.first.expert) != expert_ids.end();
                if (used) { ++handoff_hits; } else { ++handoff_unused; }
                item.handoff_layer = -1;
                --handoff_remaining;
            }
        }
        const bool track_prefill = (prefetch_mode == "bguf" || prefetch_mode == "cpu" || prefetch_mode == "cpu_history") && moe_prefetch_decode_step < 0;
        if (!speculative && packed && (moe_prefetch_decode_step >= 0 || track_prefill) &&
                (last_demand_step != moe_prefetch_decode_step || last_demand_layer != layer)) {
            const auto demand_now = std::chrono::steady_clock::now();
            if (moe_prefetch_decode_step >= 0) {
                const bool sequential = last_demand_step >= 0 &&
                        ((last_demand_step == moe_prefetch_decode_step && last_demand_layer + 1 == layer) ||
                         (last_demand_step + 1 == moe_prefetch_decode_step && last_demand_layer == 47 && layer == 0));
                if (sequential) {
                    const uint64_t elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                            demand_now - cpu_decode_layer_begin).count();
                    const uint64_t compute = elapsed > cpu_decode_interval_wait_us ? elapsed - cpu_decode_interval_wait_us : 0;
                    if (compute) {
                        cpu_decode_layer_ewma_us = cpu_decode_layer_ewma_us ?
                                (7 * cpu_decode_layer_ewma_us + compute) / 8 : compute;
                    }
                }
                cpu_decode_layer_begin = demand_now;
                cpu_decode_interval_wait_us = 0;
            } else {
                cpu_decode_layer_begin = {};
                cpu_decode_interval_wait_us = 0;
            }
            last_demand_step = moe_prefetch_decode_step; last_demand_layer = layer;
            if (cpu_ssd_reuse && moe_prefetch_decode_step >= 0 &&
                    (ssd_reuse_decay_step < 0 ||
                     moe_prefetch_decode_step - ssd_reuse_decay_step >= cpu_ssd_reuse_decay_steps)) {
                for (auto & value : entries) { value.second->reuse_score /= 2; }
                ssd_reuse_decay_step = moe_prefetch_decode_step;
            }
            if (moe_prefetch_decode_step >= 0 && route_dump.is_open()) {
                int32_t record[10] = {int32_t(moe_prefetch_decode_step), layer};
                GGML_ASSERT(expert_ids.size() == 8);
                std::copy(expert_ids.begin(), expert_ids.end(), record + 2);
                route_dump.write((char *) record, sizeof(record));
            }

            for (int32_t id : expert_ids) {
                if (track_prefill) { ++pf_prefill_demand; } else { ++pf_demand; }
                const auto it = entries.find({cache_tensor, id});
                if (it == entries.end()) {
                    if (track_prefill) { ++pf_prefill_miss; } else { ++pf_miss; }
                    continue;
                }
                if (it->second->cancelled.load(std::memory_order_acquire)) {
                    reclaim_cancelled_entry(it);
                    if (track_prefill) { ++pf_prefill_miss; } else { ++pf_miss; }
                    continue;
                }
                auto & item = *it->second;
                item.reuse_score = std::min<uint16_t>(255, item.reuse_score + 1);
                if (item.ssd_retained) {
                    item.ssd_retained = false;
                    ++ssd_retained_hits;
                }
                if (item.prefetched && !item.demanded) {
                    const bool ready = item.ready.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
                    if (!ready) {
                        workers.promote(item.slot);
                        if (item.cancelled.load(std::memory_order_acquire)) {
                            reclaim_cancelled_entry(it);
                            if (track_prefill) { ++pf_prefill_miss; } else { ++pf_miss; }
                            continue;
                        }
                    }
                    if (track_prefill) {
                        if (ready) { ++pf_prefill_ready; } else { ++pf_prefill_late; }
                    } else {
                        if (ready) { ++pf_ready; } else { ++pf_late; }
                    }
                    speculative_bytes -= item.data.charged;
                    item.demanded = true;
                } else {
                    if (track_prefill) { ++pf_prefill_natural; } else { ++pf_natural; }
                }
            }
            cur_pos.store(moe_prefetch_decode_step * 48 + layer, std::memory_order_relaxed);
        }
        if (has_cancelled.load(std::memory_order_acquire)) { reap_cancelled(); }
        if (packed && (tensor_source.slice_offset > tensor_source.record_size ||
                expert_size + padding > tensor_source.record_size - tensor_source.slice_offset)) {
            GGML_LOG_ERROR("ssd_moe_cache: invalid packed slice for %s\n", tensor->name);
            return {};
        }
        size_t missing_bytes = 0;
        std::unordered_set<key, key_hash> requested;
        requested.reserve(expert_ids.size());
        for (int32_t id : expert_ids) {
            const key k = { cache_tensor, id };
            requested.insert(k);
            auto found = entries.find(k);
            if (found != entries.end() && found->second->cancelled.load(std::memory_order_acquire)) {
                reclaim_cancelled_entry(found);
                found = entries.end();
            }
            if (found == entries.end()) {
                const size_t bytes = (packed ? tensor_source.record_size : expert_size + (id < n_expert - 1 ? padding : 0)) + alignment - 1;
                if (bytes > capacity || missing_bytes > capacity - bytes) { return {}; }
                missing_bytes += bytes;
            }
        }

        if (missing_bytes > capacity - resident_bytes) {
            const auto reclaim_start = std::chrono::steady_clock::now();
            if (!speculative && !slab_pool_enabled) {
                ggml_backend_synchronize(backend);
                for (auto & item : entries) {
                    if (item.second->copy_backend == backend) { item.second->copy_backend = nullptr; }
                }
            }
            const int64_t now_pos = moe_prefetch_decode_step * 48 + layer;
            while (missing_bytes > capacity - resident_bytes) {
                auto victim = entries.end();
                for (auto it = entries.begin(); it != entries.end(); ++it) {
                    if (it->second->cancelled.load(std::memory_order_relaxed) ||
                            it->second->handoff_layer >= 0 || requested.count(it->first) != 0 || (speculative && (it->second->copy_backend ||
                            (it->second->prefetched && !it->second->demanded))) ||
                            it->second->ready.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                        continue;
                    }
                    const auto & item = *it->second;
                    if ((prefetch_mode == "bgp" || prefetch_mode == "bgu" || prefetch_mode == "bguf" || prefetch_mode == "cpu" || prefetch_mode == "cpu_history") && item.prefetched && !item.demanded &&
                            (item.target_step > moe_prefetch_decode_step ||
                             (item.target_step == moe_prefetch_decode_step && item.target_layer >= layer))) {
                        continue;
                    }
                    const bool item_protected = evict_protect_enabled && moe_prefetch_decode_step >= 0 && item.protect_until_pos >= now_pos;
                    const bool victim_protected = evict_protect_enabled && moe_prefetch_decode_step >= 0 &&
                            victim != entries.end() && victim->second->protect_until_pos >= now_pos;
                    if (victim != entries.end() && item_protected != victim_protected) {
                        if (!item_protected && victim_protected) {
                            victim = it;
                            ++evict_protected_saved;
                        }
                        continue;
                    }
                    const int next_distance = item.layer >= 0 ? (item.layer - layer + 48) % 48 : 0;
                    const int victim_next_distance = victim != entries.end() && victim->second->layer >= 0 ?
                        (victim->second->layer - layer + 48) % 48 : 0;
                    const bool farther = (next_distance ? next_distance : 48) >
                        (victim_next_distance ? victim_next_distance : 48);
                    const bool ssd_costly = cpu_ssd_reuse && moe_prefetch_decode_step >= 0 &&
                            ssd_decode_over_deadline();
                    const bool lower_reuse = victim != entries.end() &&
                            (it->second->reuse_score < victim->second->reuse_score ||
                             (it->second->reuse_score == victim->second->reuse_score &&
                              it->second->last_use < victim->second->last_use));
                    if (victim == entries.end() || (ssd_costly ? lower_reuse :
                            (cpu_cyclic_cache && moe_prefetch_decode_step < 0 ?
                             (farther || (next_distance == victim_next_distance &&
                                          it->second->last_use < victim->second->last_use)) :
                             it->second->last_use < victim->second->last_use))) {
                        victim = it;
                    }
                }
                if (victim == entries.end()) {
                    if (!speculative) {
                        auto waiting = std::find_if(entries.begin(), entries.end(), [&](const auto & item) {
                            return !requested.count(item.first) && item.second->ready.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
                        });
                        if (waiting != entries.end()) { waiting->second->ready.wait(); continue; }
                    }
                    return {};
                }
                // A source can have been copied by another backend in an earlier split.
                if (victim->second->copy_backend) {
                    ggml_backend_t b = victim->second->copy_backend;
                    ggml_backend_synchronize(b);
                    if (slab_pool_enabled) {
                        clear_copy_backend(b);
                        ++lazy_syncs;
                    }
                }
                moe_trace.emit("evict", ggml_get_name(victim->first.tensor), victim->first.expert,
                        victim->second->slot, victim->second->data.charged);
                if (cpu_cyclic_cache && moe_prefetch_decode_step < 0) { ++cyclic_evictions; }
                resident_bytes -= victim->second->data.charged;
                if (victim->second->prefetched && !victim->second->demanded) {
                    speculative_bytes -= victim->second->data.charged;
                    if (victim->second->prefill_prefetched) { ++pf_prefill_unused; } else { ++pf_unused; }
                }
                if (victim->second->ssd_retained) { ++ssd_retained_evictions; }
                if (cpu_ssd_reuse && moe_prefetch_decode_step >= 0 && ssd_decode_over_deadline()) {
                    ++ssd_lfu_evictions;
                }
                recycle_buffer(victim->second->data);
                entries.erase(victim);
                n_evictions++;
            }
            pf_reclaim_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - reclaim_start).count();
        }

        std::vector<slice> result;
        result.reserve(expert_ids.size());
        const auto source = tensor_source;
        for (int32_t id : expert_ids) {
            const key k = { cache_tensor, id };
            auto it = entries.find(k);
            if (it != entries.end() && it->second->cancelled.load(std::memory_order_acquire)) {
                reclaim_cancelled_entry(it);
                it = entries.end();
            }
            if (it != entries.end()) {
                if (speculative) { return {}; }
                if (!it->second->demanded && it->second->prefetched &&
                        it->second->ready.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                    workers.promote(it->second->slot);
                    if (it->second->cancelled.load(std::memory_order_acquire)) {
                        reclaim_cancelled_entry(it);
                        it = entries.end();
                    }
                }
                if (it != entries.end()) {
                    n_hits++;
                    moe_trace.emit("hit_or_join", ggml_get_name(cache_tensor), id, it->second->slot);
                    it->second->last_use = ++clock;
                    result.push_back({it->second, source.slice_offset, expert_size + (id < n_expert - 1 ? padding : 0)});
                    continue;
                }
            }

            n_misses++;
            const size_t slice_size = expert_size + (id < n_expert - 1 ? padding : 0);
            const size_t read_size = packed ? source.record_size : slice_size;
            auto item = std::make_shared<entry>();
            alloc_buffer(item->data, read_size, alignment, packed);
            item->last_use = speculative ? 0 : ++clock;
            item->reuse_score = speculative ? 0 : 1;
            item->prefetched = speculative;
            item->prefill_prefetched = speculative && moe_prefetch_decode_step < 0;
            item->layer = layer;
            item->slot = ++slot_clock;
            resident_bytes += item->data.charged;
            peak_bytes = std::max(peak_bytes, resident_bytes);
            if (speculative) {
                speculative_bytes += item->data.charged;
                if (item->prefill_prefetched) { ++pf_prefill_issued; pf_prefill_bytes += read_size; }
                else { ++pf_issued; pf_bytes += read_size; }
            }
            const uint8_t * fallback = packed ? nullptr : (const uint8_t *) cache_tensor->data + (size_t) id * expert_size;
            moe_trace.emit("reserve", ggml_get_name(cache_tensor), id, item->slot, item->data.charged, packed ? "packed_record" : "aligned_slice");
            moe_trace.emit("enqueue", ggml_get_name(cache_tensor), id, item->slot, read_size);
            // Avoid a future/entry cycle while keeping a running task's data alive.
            std::weak_ptr<entry> weak_item = item;
            const bool read_prefill = moe_prefetch_decode_step < 0;
            const uint64_t item_slot = item->slot;
            item->ready = workers.submit([this, weak_item, source, fallback, id, expert_size, read_size, packed, read_prefill] {
                const auto target = weak_item.lock();
                if (!target) { return false; }
                const auto begin = std::chrono::steady_clock::now();
                moe_trace.emit("io_submit", ggml_get_name(source.tensor), id, target->slot, read_size);
                uint64_t physical_bytes = 0;
                bool direct = false;
                uint64_t bounce_bytes = 0;
                bool ok;
#if defined(__linux__)
                if(packed && exp_dir){
                    auto idx=exp_dir->entries[target->layer*128+id];
                    struct scratch {
                        void *data=nullptr;
                        ~scratch(){free(data);}
                    };
                    static thread_local scratch buf;
                    if(!buf.data) GGML_ASSERT(!posix_memalign(&buf.data,4096,moe_exp1::align(32+moe_exp1::tags+moe_exp1::raw)));
                    const auto io_start=std::chrono::steady_clock::now();
                    ok=pread(exp_fd,buf.data,idx.aligned,idx.offset)==idx.aligned;
                    const auto unpack=std::chrono::steady_clock::now();
                    workers.sample(std::chrono::duration_cast<std::chrono::microseconds>(unpack-io_start).count(),read_prefill);
                    if(ok)ok=moe_exp1::decode((uint8_t*)buf.data,idx.compressed,(uint16_t*)target->data.data());
                    decomp_us+=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-unpack).count();
                    if(ok){++comp_reads;direct=true;physical_bytes=idx.aligned;}
                }else
#endif
                {
                    const bool measure_io = packed && (workers.defense || workers.qos);
                    const auto io_start = measure_io ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    ok=source.file->read(source.file_offset+(uint64_t)id*(packed?source.record_size:expert_size),
                        target->data.data(),read_size,physical_bytes,direct,bounce_bytes);
                    if (measure_io) {
                        workers.sample((int)std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - io_start).count(), read_prefill);
                    }
                }
                if (!ok && packed) {
                    GGML_LOG_ERROR("ssd_moe_cache: packed read failed for %s expert %d\n", source.tensor->name, id);
                    moe_trace.emit("io_error", source.tensor->name, id, target->slot, read_size, "packed_read_failed");
                    return false;
                }
                if (!ok) {
                    memcpy(target->data.data(), fallback, read_size);
                    n_read_fallbacks++;
                } else {
                    n_disk_bytes += physical_bytes;
                    if (direct) {
                        n_direct_reads++;
                    }
                }
                n_bounce_bytes += bounce_bytes;
                n_logical_bytes += read_size;
                if (packed) { n_packed_reads++; }
                const uint64_t elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - begin).count();
                n_io_us += elapsed_us;
                if (!read_prefill) { update_decode_ssd_service(elapsed_us); }
                moe_trace.emit("io_complete", ggml_get_name(source.tensor), id, target->slot, physical_bytes,
                        !ok ? "mmap_fallback" : direct ? "direct_pread" : "buffered_pread");
                if (verify_weights && !packed) {
                    const bool equal = memcmp(target->data.data(), fallback, read_size) == 0;
                    moe_trace.emit("weight_check", ggml_get_name(source.tensor), id, target->slot, read_size, equal ? "pass" : "fail");
                    if (!equal) { return false; }
                }
                return true;
            }, speculative, item_slot, read_size, target_pos, rank,
            speculative && wc_spec_max > 0 ? std::function<void()>([this, weak_item, k, item_slot] {
                if (auto target = weak_item.lock()) {
                    target->cancelled.store(true, std::memory_order_release);
                }
                {
                    std::lock_guard<std::mutex> lock(cancelled_mutex);
                    cancelled_entries.emplace_back(k, item_slot);
                    has_cancelled.store(true, std::memory_order_release);
                }
            }) : std::function<void()>{});
            entries.emplace(k, item);
            result.push_back({std::move(item), source.slice_offset, slice_size});
        }

        for (const auto & item : result) {
            if (async_demand || speculative) { break; }
            if (!item.block->ready.get()) {
                return result;
            }
        }
        return result;
    }

    void prefetch_after_demand(const ggml_tensor * tensor, const std::vector<int32_t> & ids,
            const std::vector<int32_t> & token_ids, int64_t n_tokens, int64_t top_k, ggml_backend_t backend) {
        if (prefetch_mode == "cpu") {
            if (!is_packed(tensor)) { return; }
            int layer = -1;
            sscanf(tensor->name, "blk.%d.", &layer);
            if (moe_prefetch_final_prefill && layer < cpu_handoff_layers &&
                    (last_predict_step != moe_prefetch_decode_step || last_predict_layer != layer)) {
                // The last prompt token supplies a causal hint for the first Decode token.
                // Keep only these already loaded experts, within the existing cache budget.
                const auto * group = sources_by_name.at(tensor->name).group;
                for (int64_t k = 0; k < top_k; ++k) {
                    auto & item = *entries.at({group, token_ids[(n_tokens - 1) * top_k + k]});
                    item.handoff_layer = layer;
                    ++handoff_pinned;
                    ++handoff_remaining;
                }
                last_predict_step = moe_prefetch_decode_step;
                last_predict_layer = layer;
            }
            if (moe_prefetch_decode_step < 0 && cpu_prefill_early_poll) {
                const auto issued = pf_prefill_issued;
                poll_cpu_predictions(layer, backend);
                cpu_early_issued += pf_prefill_issued - issued;
            }
            return;
        }
        if (prefetch_mode == "cpu_history") {
            if (!is_packed(tensor)) { return; }
            int layer = -1;
            if (sscanf(tensor->name, "blk.%d.", &layer) != 1 ||
                    (last_predict_step == moe_prefetch_decode_step && last_predict_layer == layer)) { return; }
            last_predict_step = moe_prefetch_decode_step; last_predict_layer = layer;
            expire_predictions(layer);
            const auto begin = std::chrono::steady_clock::now();
            if (cpu_route_step != moe_prefetch_decode_step) {
                if (!cpu_routes.empty()) {
                    cpu_previous_route = cpu_routes.back();
                }
                cpu_route_step = moe_prefetch_decode_step;
                cpu_routes.assign(n_tokens, moe_history::path(48));
            }
            for (int64_t token = 0; token < n_tokens; ++token) {
                for (int64_t k = 0; k < top_k; ++k) { cpu_routes[token][layer].add(token_ids[token * top_k + k]); }
            }
            if (layer >= prefetch_distance) {
                for (int64_t token = 0; token < n_tokens; ++token) {
                    const auto & source = cpu_routes[token][layer - prefetch_distance];
                    const auto & target = cpu_routes[token][layer];
                    for (int source_id = 0; source_id < 128; ++source_id) {
                        if (!source.has(source_id)) { continue; }
                        for (int target_id = 0; target_id < 128; ++target_id) {
                            if (target.has(target_id)) {
                                ++cpu_transition[source_id * 128 + target_id];
                                ++cpu_transition_total[source_id];
                            }
                        }
                    }
                }
            }
            if (layer + prefetch_distance >= 48) { return; }
            std::vector<int> support(128, 0);
            std::vector<double> confidence(128, 0);
            std::vector<int> token_rank(128);
            std::vector<double> token_score(128);
            for (int64_t token = 0; token < n_tokens; ++token) {
                std::fill(token_score.begin(), token_score.end(), 0);
                const auto & route = cpu_routes[token][layer];
                for (int source_id = 0; source_id < 128; ++source_id) {
                    if (!route.has(source_id)) { continue; }
                    for (int target_id = 0; target_id < 128; ++target_id) {
                        token_score[target_id] += cpu_transition[source_id * 128 + target_id] /
                            cpu_transition_total[source_id];
                    }
                }
                if (moe_prefetch_decode_step >= 0) {
                    const auto & previous = cpu_previous_route[layer + prefetch_distance];
                    for (int target_id = 0; target_id < 128; ++target_id) {
                        if (previous.has(target_id)) { token_score[target_id] += cpu_decode_temporal_weight; }
                    }
                }
                std::iota(token_rank.begin(), token_rank.end(), 0);
                std::partial_sort(token_rank.begin(), token_rank.begin() + 8, token_rank.end(), [&](int a, int b) {
                    return token_score[a] != token_score[b] ? token_score[a] > token_score[b] : a < b;
                });
                for (int top = 0; top < 8 && token_score[token_rank[top]] > 0; ++top) {
                    const int id = token_rank[top];
                    ++support[id];
                    confidence[id] += token_score[id];
                }
            }
            std::vector<int> ranked(128);
            std::iota(ranked.begin(), ranked.end(), 0);
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                if (support[a] != support[b]) { return support[a] > support[b]; }
                if (confidence[a] != confidence[b]) { return confidence[a] > confidence[b]; }
                return a < b;
            });
            ranked.erase(std::find_if(ranked.begin(), ranked.end(), [&](int id) { return support[id] == 0; }), ranked.end());
            const bool prefill = moe_prefetch_decode_step < 0;
            const uint64_t predict_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - begin).count();
            if (prefill) { pf_prefill_predict_us += predict_us; } else { pf_predict_us += predict_us; }
            submit_predictions(layer + prefetch_distance, moe_prefetch_decode_step, ranked, backend,
                    prefill ? prefill_prefetch_count : prefetch_count,
                    prefill ? prefill_prefetch_slots : cpu_decode_prefetch_slots, prefill);
            return;
        }
        if ((!predictor && !oracle_request) || moe_prefetch_decode_step < 0 || !is_packed(tensor)) { return; }
        int layer = -1;
        if (sscanf(tensor->name, "blk.%d.", &layer) != 1 ||
                (last_predict_step == moe_prefetch_decode_step && last_predict_layer == layer)) { return; }
        last_predict_step = moe_prefetch_decode_step; last_predict_layer = layer;
        expire_predictions(layer);
        const auto begin = std::chrono::steady_clock::now();
        moe_history::route observed;
        for (int id : ids) { observed.add(id); }
        if (oracle_request) {
            const auto & actual = oracle_request->tokens.at(moe_prefetch_decode_step).at(layer);
            GGML_ASSERT(actual.lo == observed.lo && actual.hi == observed.hi);
            const int target = (layer + 4) % 48;
            const int64_t step = moe_prefetch_decode_step + (layer + 4 >= 48);
            if (step >= (int64_t) oracle_request->tokens.size()) { return; }
            const auto & future = oracle_request->tokens[step][target];
            std::vector<int> ids;
            for (int e = 0; e < 128; ++e) { if (future.has(e)) { ids.push_back(e); } }
            submit_predictions(target, step, ids, backend);
            return;
        }
        predictor->observe(layer, observed);
        const auto ranked = moe_history::predictor::rank(predictor->predict());
        pf_predict_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - begin).count();
        submit_predictions(predictor->target_layer(), moe_prefetch_decode_step + predictor->next_token(), ranked, backend);
    }

    void expire_predictions(int layer) {
        if (has_cancelled.load(std::memory_order_acquire)) { reap_cancelled(); }
        for (auto it = entries.begin(); it != entries.end();) {
            auto & item = *it->second;
            if (item.cancelled.load(std::memory_order_acquire)) {
                auto next = std::next(it);
                reclaim_cancelled_entry(it);
                it = next;
                continue;
            }
            const bool expired = item.target_step < moe_prefetch_decode_step ||
                    (item.target_step == moe_prefetch_decode_step && item.target_layer <= layer);
            if (item.prefetched && !item.demanded && !item.copy_backend && expired &&
                    cpu_ssd_aware && ssd_decode_over_deadline() &&
                    item.ready.wait_for(std::chrono::seconds(0)) != std::future_status::ready &&
                    workers.cancel(item.slot)) {
                item.ready.wait();
                resident_bytes -= item.data.charged;
                speculative_bytes -= item.data.charged;
                if (item.prefill_prefetched) { ++pf_prefill_unused; } else { ++pf_unused; }
                ++ssd_cancelled;
                recycle_buffer(item.data);
                it = entries.erase(it);
            } else if (item.prefetched && !item.demanded && !item.copy_backend && expired &&
                    item.ready.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                speculative_bytes -= item.data.charged;
                if (item.prefill_prefetched) { ++pf_prefill_unused; } else { ++pf_unused; }
                if (!item.prefill_prefetched && cpu_ssd_retain && ssd_decode_over_deadline()) {
                    item.prefetched = false;
                    item.ssd_retained = true;
                    item.last_use = 0;
                    ++ssd_retained;
                    ++it;
                } else {
                    resident_bytes -= item.data.charged;
                    moe_trace.emit("evict", it->first.tensor->name, it->first.expert, item.slot, item.data.charged, "prediction_expired");
                    recycle_buffer(item.data);
                    it = entries.erase(it);
                }
            } else { ++it; }
        }
    }

    void update_decode_ssd_service(uint64_t elapsed_us) {
        ++ssd_decode_reads;
        uint64_t value = ssd_decode_service_ewma_us.load();
        while (!ssd_decode_service_ewma_us.compare_exchange_weak(value,
                value ? (7 * value + elapsed_us) / 8 : elapsed_us)) {}
    }

    bool ssd_decode_over_deadline() const {
        const uint64_t service_us = ssd_decode_service_ewma_us.load();
        return cpu_ssd_aware && service_us && cpu_decode_layer_ewma_us &&
            service_us > cpu_ssd_deadline_scale * cpu_decode_layer_ewma_us * cpu_decode_distance;
    }

    int ssd_decode_slots() {
        const auto load = workers.current_load();
        ssd_queue_peak = std::max(ssd_queue_peak,
                load.demand_queued + load.speculative_queued + size_t(load.demand_active + load.speculative_active));
        ssd_queue_bytes_peak = std::max(ssd_queue_bytes_peak, load.demand_bytes + load.speculative_bytes);
        const uint64_t service_us = ssd_decode_service_ewma_us.load();
        int slots = cpu_decode_prefetch_slots;
        const uint64_t deadline_us = uint64_t(cpu_ssd_deadline_scale *
                cpu_decode_layer_ewma_us * cpu_decode_distance);
        if (service_us > deadline_us && cpu_decode_layer_ewma_us) {
            const uint64_t overdue_layers = (service_us - deadline_us + cpu_decode_layer_ewma_us - 1) /
                    cpu_decode_layer_ewma_us;
            slots = std::min(cpu_ssd_max_slots,
                    cpu_decode_prefetch_slots + prefetch_count * int(overdue_layers));
        }
        if (load.demand_queued || load.demand_active) {
            slots = cpu_decode_prefetch_slots;
            ++ssd_demand_pressure;
        }
        ++ssd_slot_decisions;
        ssd_slot_sum += slots;
        ssd_slot_expanded += slots > cpu_decode_prefetch_slots;
        return slots;
    }

    void submit_predictions(int target_layer, int64_t target_step, const std::vector<int> & ranked,
            ggml_backend_t backend, int count = -1, int slot_limit = -1, bool prefill = false,
            const std::vector<int> & top8 = {}) {
        if (has_cancelled.load(std::memory_order_acquire)) { reap_cancelled(); }
        const auto target = layer_sources.find(target_layer);
        if (target == layer_sources.end()) { return; }
        const auto & source = sources.at(target->second);
        const int64_t target_pos = target_step * 48 + target_layer;
        if (evict_protect_enabled && !prefill && !top8.empty()) {
            for (int id : top8) {
                auto it = entries.find({source.group, id});
                if (it != entries.end() && !it->second->cancelled.load(std::memory_order_relaxed)) {
                    it->second->protect_until_pos = std::max(it->second->protect_until_pos, target_pos);
                    ++evict_protected_marks;
                }
            }
        }
        const size_t charged = source.record_size + source.file->alignment - 1;
        const size_t reserve = 16 * charged;
        int max_count = count >= 0 ? count : prefetch_count;
        if (burst_prefetch_enabled && !prefill && !top8.empty() && !(workers.defense && workers.service.load(std::memory_order_relaxed)>4500)) {
            int pred_miss = 0;
            for (int id : top8) {
                auto it = entries.find({source.group, id});
                if (it == entries.end() || it->second->cancelled.load(std::memory_order_relaxed)) {
                    ++pred_miss;
                }
            }
            if (pred_miss >= 4) {
                max_count = std::max(max_count, 4);
                ++burst_layers_4;
            } else if (pred_miss == 3) {
                max_count = std::max(max_count, 3);
                ++burst_layers_3;
            }
        }
        const int configured_slots = slot_limit >= 0 ? slot_limit : 4;
        const int max_slots = cpu_ssd_aware && !prefill && prefetch_mode == "cpu" ?
                ssd_decode_slots() : configured_slots;
        const size_t mode_limit = prefetch_mode == "cpu" || prefetch_mode == "cpu_history" || prefetch_mode.compare(0, 2, "bg") == 0 ? max_slots * charged : 128 * 1024 * 1024;
        const size_t limit = std::min<size_t>(mode_limit, capacity > reserve ? capacity - reserve : 0);
        int submitted = 0;
        int rank = -1;
        for (int id : ranked) {
            ++rank;
            auto existing = entries.find({source.group, id});
            if (existing != entries.end()) {
                if (existing->second->cancelled.load(std::memory_order_acquire)) {
                    reclaim_cancelled_entry(existing);
                } else {
                    continue;
                }
            }
            if (submitted >= max_count) { break; }
            if (charged > limit || speculative_bytes > limit - charged) {
                if (prefill) { ++pf_prefill_skipped; } else { ++pf_skipped; }
                break;
            }
            const size_t expert_size = ggml_nbytes(source.tensor) / source.tensor->ne[2];
            const auto fetched = acquire(source.tensor, {id}, source.tensor->ne[2], expert_size, backend, true, target_pos, rank);
            if (fetched.empty()) {
                if (prefill) { ++pf_prefill_skipped; } else { ++pf_skipped; }
                break;
            }
            fetched[0].block->target_step = target_step;
            fetched[0].block->target_layer = target_layer;
            ++submitted;
            moe_trace.emit("prefetch_submit", source.tensor->name, id, fetched[0].block->slot, source.record_size, prefetch_mode.c_str());
        }
    }

    bool needs_prediction_callback() const { return prefetch_mode[0] == 'b' || prefetch_mode == "cpu"; }

    void prepare_cpu_routers(const ggml_cgraph & graph) {
        if (prefetch_mode != "cpu" || !cpu_routers.empty()) { return; }
        const auto begin = std::chrono::steady_clock::now();
        const int first_target = std::min(cpu_prefill_distance, cpu_decode_distance);
        for (int i = 0; i < graph.n_leafs; ++i) {
            const auto * tensor = graph.leafs[i];
            int layer = -1, end = 0;
            sscanf(tensor->name, "blk.%d.ffn_gate_inp.weight%n", &layer, &end);
            if (!end || tensor->name[end] || layer < first_target) { continue; }
            auto & weights = cpu_routers[layer];
            weights.resize(ggml_nelements(tensor));
            GGML_ASSERT(ggml_is_contiguous(tensor));
            if (tensor->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(tensor, weights.data(), 0, ggml_nbytes(tensor));
            } else {
                std::vector<uint8_t> raw(ggml_nbytes(tensor));
                ggml_backend_tensor_get(tensor, raw.data(), 0, raw.size());
                ggml_get_type_traits(tensor->type)->to_float(raw.data(), weights.data(), weights.size());
            }
            cpu_router_bytes += weights.size() * sizeof(float);
        }
        GGML_ASSERT(cpu_routers.size() == size_t(48 - first_target));
        cpu_router_load_us += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - begin).count();
    }

    static float cpu_router_dot(const float * w, const float * h, int64_t n) {
        float sum = 0;
        int64_t i = 0;
#if defined(__aarch64__)
        float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
        for (; i + 15 < n; i += 16) {
            a = vfmaq_f32(a, vld1q_f32(w+i), vld1q_f32(h+i));
            b = vfmaq_f32(b, vld1q_f32(w+i+4), vld1q_f32(h+i+4));
            c = vfmaq_f32(c, vld1q_f32(w+i+8), vld1q_f32(h+i+8));
            d = vfmaq_f32(d, vld1q_f32(w+i+12), vld1q_f32(h+i+12));
        }
        sum = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
#endif
        for (; i < n; ++i) { sum += w[i] * h[i]; }
        return sum;
    }

    void load_cpu_draft_model(const char * path) {
        std::ifstream input(path, std::ios::binary);
        char magic[8];
        uint32_t version, layers, experts, width, distance, rank, models;
        input.read(magic, sizeof(magic));
        input.read((char *) &version, sizeof(version));
        input.read((char *) &layers, sizeof(layers));
        input.read((char *) &experts, sizeof(experts));
        input.read((char *) &width, sizeof(width));
        input.read((char *) &distance, sizeof(distance));
        input.read((char *) &rank, sizeof(rank));
        input.read((char *) &models, sizeof(models));
        GGML_ASSERT(input && memcmp(magic, "MOEDRFT1", 8) == 0 && version == 1);
        GGML_ASSERT(layers == 48 && experts == 128 && distance == uint32_t(cpu_decode_distance));
        GGML_ASSERT(models == layers - distance && width > 0 && rank > 0);
        cpu_draft_width = width;
        cpu_draft_rank = rank;
        cpu_draft_layers.resize(models);
        for (auto & model : cpu_draft_layers) {
            model.mean.resize(width);
            model.inv_std.resize(width);
            model.w1.resize(size_t(rank) * width);
            model.b1.resize(rank);
            model.w2.resize(size_t(experts) * rank);
            model.b2.resize(experts);
            for (auto * values : {&model.mean, &model.inv_std, &model.w1, &model.b1, &model.w2, &model.b2}) {
                input.read((char *) values->data(), values->size() * sizeof(float));
                cpu_draft_bytes += values->size() * sizeof(float);
            }
        }
        GGML_ASSERT(input.peek() == std::ifstream::traits_type::eof());
    }

    void poll_cpu_predictions(int current_layer, ggml_backend_t backend) {
        while (!cpu_pending.empty()) {
            auto job = cpu_pending.front();
            if (job->done.wait_for(std::chrono::seconds(0)) != std::future_status::ready) { break; }
            job->done.get();
            cpu_pending.pop_front();
            if (job->step != moe_prefetch_decode_step || job->target_layer <= current_layer) {
                ++cpu_expired;
                continue;
            }
            consume_values(job->layer, job->tokens, 128, job->values, backend, job->distance);
        }
    }

    void consume_hidden(ggml_tensor * tensor, ggml_backend_t backend, uint64_t sync_us) {
        int layer = -1;
        sscanf(tensor->name, "ffn_norm-%d", &layer);
        poll_cpu_predictions(layer, backend);
        expire_predictions(layer - 1);
        const bool prefill = moe_prefetch_decode_step < 0;
        const int distance = prefill ? cpu_prefill_distance : cpu_decode_distance;
        if (prefill) { pf_prefill_score_sync_us += sync_us; ++pf_prefill_score_events; }
        else { pf_score_sync_us += sync_us; ++pf_score_events; }
        // At most one lookahead window can occupy snapshots and CPU queue entries.
        if (cpu_pending.size() >= size_t(distance)) { ++cpu_expired; return; }
        GGML_ASSERT(tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor));
        const auto begin = std::chrono::steady_clock::now();
        auto job = std::make_shared<cpu_prediction>();
        job->layer = layer; job->target_layer = layer + distance; job->distance = distance;
        job->step = moe_prefetch_decode_step; job->tokens = tensor->ne[1];
        job->use_draft = !prefill && !cpu_draft_layers.empty();
        job->hidden.resize(ggml_nelements(tensor));
        job->values.resize(128 * job->tokens);
        ggml_backend_tensor_get(tensor, job->hidden.data(), 0, ggml_nbytes(tensor));
        cpu_snapshot_us += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - begin).count();
        const auto * weights = job->use_draft ? nullptr : &cpu_routers.at(job->target_layer);
        const int64_t width = tensor->ne[0];
        GGML_ASSERT(!job->use_draft || (width == cpu_draft_width && job->layer < int(cpu_draft_layers.size())));
        auto * result = job.get();
        ++cpu_jobs;
        job->done = cpu_predict_workers->submit([this, result, weights, width] {
            const auto start = std::chrono::steady_clock::now();
            if (result->use_draft) {
                const auto & model = cpu_draft_layers[result->layer];
                std::vector<float> normalized(width), activation(cpu_draft_rank);
                for (int64_t t = 0; t < result->tokens; ++t) {
                    const float * hidden = result->hidden.data() + t * width;
                    for (int64_t i = 0; i < width; ++i) {
                        normalized[i] = (hidden[i] - model.mean[i]) * model.inv_std[i];
                    }
                    for (int r = 0; r < cpu_draft_rank; ++r) {
                        activation[r] = model.b1[r] + cpu_router_dot(
                                model.w1.data() + size_t(r) * width, normalized.data(), width);
                    }
                    for (int e = 0; e < 128; ++e) {
                        result->values[t * 128 + e] = model.b2[e] + cpu_router_dot(
                                model.w2.data() + size_t(e) * cpu_draft_rank, activation.data(), cpu_draft_rank);
                    }
                }
                ++cpu_draft_jobs;
            } else {
                for (int64_t t = 0; t < result->tokens; ++t) {
                    for (int e = 0; e < 128; ++e) {
                        result->values[t * 128 + e] = cpu_router_dot(weights->data() + e * width,
                                result->hidden.data() + t * width, width);
                    }
                }
            }
            cpu_compute_us += std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count();
            return true;
        });
        if (cpu_async) { cpu_pending.push_back(job); }
        else {
            job->done.get();
            consume_values(layer, job->tokens, 128, job->values, backend, job->distance);
        }
    }

    bool needs_score(const ggml_tensor * tensor) const {
        if (prefetch_mode == "cpu") {
            int layer = -1, end = 0;
            const int distance = moe_prefetch_decode_step < 0 ? cpu_prefill_distance : cpu_decode_distance;
            return (moe_prefetch_decode_step < 0 ? prefill_prefetch_count : prefetch_count) > 0 &&
                sscanf(tensor->name, "ffn_norm-%d%n", &layer, &end) == 1 && !tensor->name[end] &&
                layer + distance < 48;
        }
        const bool active_step = moe_prefetch_decode_step >= 0 ||
            (prefetch_mode == "bguf" && moe_prefetch_decode_step < 0);
        return prefetch_mode[0] == 'b' && active_step &&
            strncmp(tensor->name, "moe_prefetch_score-", 19) == 0;
    }

    void consume_score(ggml_tensor * tensor, ggml_backend_t backend, uint64_t sync_us) {
        if (prefetch_mode == "cpu") { consume_hidden(tensor, backend, sync_us); return; }
        int layer = -1;
        sscanf(tensor->name, "moe_prefetch_score-%d", &layer);
        const bool prefill = moe_prefetch_decode_step < 0;
        std::vector<float> values(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, values.data(), 0, values.size()*sizeof(float));
        if (prefill) { pf_prefill_score_sync_us += sync_us; ++pf_prefill_score_events; }
        else { pf_score_sync_us += sync_us; ++pf_score_events; }
        consume_values(layer, tensor->ne[1], tensor->ne[0], values, backend);
    }

    void consume_values(int layer, int64_t tokens, int64_t experts, const std::vector<float> & values,
            ggml_backend_t backend, int distance = -1) {
        const bool prefill = moe_prefetch_decode_step < 0;
        if (distance < 0) { distance = prefetch_distance; }
        const auto begin = std::chrono::steady_clock::now();
        expire_predictions(layer - 1);
        std::vector<int> ranked(experts);
        std::vector<int> top8;
        if (prefill) {
            std::vector<int> support(experts, 0);
            std::vector<double> margin(experts, 0);
            std::vector<int> token_rank(experts);
            for (int64_t token = 0; token < tokens; ++token) {
                std::iota(token_rank.begin(), token_rank.end(), 0);
                const float * scores = values.data() + token * experts;
                std::partial_sort(token_rank.begin(), token_rank.begin() + 8, token_rank.end(),
                        [&](int a, int b) { return scores[a] != scores[b] ? scores[a] > scores[b] : a < b; });
                const float boundary = scores[token_rank[7]];
                for (int top = 0; top < 8; ++top) {
                    const int id = token_rank[top];
                    if (scores[id] - boundary >= b_margin) {
                        ++support[id];
                        margin[id] += scores[id] - boundary;
                    }
                }
            }
            std::iota(ranked.begin(), ranked.end(), 0);
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                if (support[a] != support[b]) { return support[a] > support[b]; }
                if (margin[a] != margin[b]) { return margin[a] > margin[b]; }
                return a < b;
            });
            ranked.erase(std::find_if(ranked.begin(), ranked.end(), [&](int id) { return support[id] == 0; }), ranked.end());
        } else {
            std::iota(ranked.begin(), ranked.end(), 0);
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) { return values[a] != values[b] ? values[a] > values[b] : a < b; });
            if (prefetch_mode.compare(0, 2, "bg") == 0 || prefetch_mode == "cpu") {
                const float boundary = values[ranked[7]];
                ranked.resize(8);
                top8 = ranked;
                ranked.erase(std::remove_if(ranked.begin(), ranked.end(), [&](int id) { return values[id] - boundary < b_margin; }), ranked.end());
                if (cpu_ssd_aware && !prefill && cpu_ssd_admission_ratio > 0 &&
                        ssd_decode_over_deadline() && ranked.size() > 1 &&
                        values[ranked[1]] - boundary < cpu_ssd_admission_ratio * (values[ranked[0]] - boundary)) {
                    ranked.resize(1);
                    ++ssd_admission_skipped;
                }
            }
        }
        const uint64_t predict_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - begin).count();
        if (prefill) { pf_prefill_predict_us += predict_us; } else { pf_predict_us += predict_us; }
        submit_predictions((layer + distance) % 48,
                moe_prefetch_decode_step + (layer + distance >= 48), ranked, backend,
                prefill ? prefill_prefetch_count : prefetch_count,
                prefill ? prefill_prefetch_slots : (prefetch_mode == "cpu" ? cpu_decode_prefetch_slots : 4), prefill, top8);
    }

    bool wait_ready(const std::shared_ptr<entry> & item) {
        const auto begin = std::chrono::steady_clock::now();
        const bool ok = item->ready.get();
        const uint64_t elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - begin).count();
        if (moe_prefetch_decode_step >= 0) {
            pf_wait_us += elapsed_us;
            cpu_decode_interval_wait_us += elapsed_us;
        } else {
            pf_prefill_wait_us += elapsed_us;
        }
        return ok;
    }

    void add_backend_copy(size_t bytes) {
        n_backend_bytes += bytes;
    }

    void add_zero_copy(size_t saved_bytes, size_t control_bytes) {
        n_backend_saved_bytes += saved_bytes;
        n_zero_copy_control_bytes += control_bytes;
        n_zero_copy_binds++;
    }

    void add_zero_copy_fallback() {
        n_zero_copy_fallbacks++;
    }

    void report(bool final = false) {
        if (!stats_enabled) {
            return;
        }
        const uint64_t hits = n_hits.load();
        const uint64_t misses = n_misses.load();
        const uint64_t accesses = hits + misses;
        const double hit_rate = accesses ? 100.0 * hits / accesses : 0.0;
        GGML_LOG_INFO("ssd_moe_cache: %s=%" PRIu64 " hit_rate=%.2f%% hits=%" PRIu64 " misses=%" PRIu64
                " resident=%.2f MiB disk=%.2f MiB logical=%.2f MiB backend_copy=%.2f MiB io=%.3f ms evictions=%" PRIu64
                " direct_reads=%" PRIu64 " fallbacks=%" PRIu64 " packed_reads=%" PRIu64 " host_bounce_bytes=%" PRIu64
                " backend_copy_saved=%.2f MiB zero_copy_binds=%" PRIu64 " zero_copy_control_bytes=%" PRIu64
                " zero_copy_fallbacks=%" PRIu64 "\n",
                final ? "final_evals" : "eval", final ? n_evals.load() : ++n_evals,
                hit_rate, hits, misses, resident_bytes/1024.0/1024.0,
                n_disk_bytes.load()/1024.0/1024.0, n_logical_bytes.load()/1024.0/1024.0,
                n_backend_bytes.load()/1024.0/1024.0, n_io_us.load()/1000.0, n_evictions.load(),
                n_direct_reads.load(), n_read_fallbacks.load(), n_packed_reads.load(), n_bounce_bytes.load(),
                n_backend_saved_bytes.load()/1024.0/1024.0, n_zero_copy_binds.load(), n_zero_copy_control_bytes.load(),
                n_zero_copy_fallbacks.load());
    }

private:
    struct source {
        std::shared_ptr<ggml_ssd_source_file> file;
        uint64_t                              file_offset;
        const ggml_tensor *                   tensor;
        const ggml_tensor *                   group;
        size_t                               record_size;
        size_t                               slice_offset;
    };

    struct key {
        const ggml_tensor * tensor;
        int32_t             expert;

        bool operator==(const key & other) const {
            return tensor == other.tensor && expert == other.expert;
        }
    };

    struct key_hash {
        size_t operator()(const key & value) const {
            return std::hash<const void *>()(value.tensor) ^ (std::hash<int32_t>()(value.expert) << 1);
        }
    };

    size_t capacity;
    size_t resident_bytes = 0;
    bool stats_enabled;
    uint64_t clock = 0;
    // Slot identities remain unique across scheduler recreation.
    static std::atomic<uint64_t> slot_clock;
    bool async_demand = false;
    bool verify_weights = false;
    std::string prefetch_mode = "none";
    std::ofstream route_dump;
    int prefetch_count = 4, prefetch_distance = 4;
    int prefill_prefetch_count = 16, prefill_prefetch_slots = 64;
    int cpu_decode_prefetch_slots = 4;
    double cpu_decode_temporal_weight = 1;
    double b_margin = 0;
    uint64_t pf_score_sync_us = 0, pf_score_events = 0;
    std::shared_ptr<const moe_history::bank> history_bank;
    std::unique_ptr<moe_history::predictor> predictor;
    const moe_history::request * oracle_request = nullptr;
    std::unordered_map<int, const ggml_tensor *> layer_sources;
    size_t speculative_bytes = 0, peak_bytes = 0;
    int64_t last_demand_step = -2, last_predict_step = -2;
    int last_demand_layer = -1, last_predict_layer = -1;
    int64_t cpu_route_step = -2;
    std::vector<moe_history::path> cpu_routes;
    moe_history::path cpu_previous_route = moe_history::path(48);
    std::vector<double> cpu_transition, cpu_transition_total;
    struct cpu_prediction {
        int layer, target_layer, distance;
        int64_t step, tokens;
        bool use_draft;
        std::vector<float> hidden, values;
        std::shared_future<bool> done;
    };
    struct cpu_draft_layer {
        std::vector<float> mean, inv_std, w1, b1, w2, b2;
    };
    bool cpu_async = true;
    bool cpu_prefill_early_poll = false;
    bool cpu_cyclic_cache = false, io_prefill = false;
    bool cpu_ssd_aware = false, cpu_ssd_retain = true, cpu_ssd_reuse = false;
    int cpu_prefill_io_workers = 1, cpu_decode_io_workers = 1;
    int cpu_prefill_distance = 4, cpu_decode_distance = 4;
    int cpu_ssd_max_slots = 8;
    int cpu_ssd_reuse_decay_steps = 4;
    double cpu_ssd_deadline_scale = 1.0;
    double cpu_ssd_admission_ratio = 0;
    int cpu_handoff_layers = 0;
    uint64_t cpu_early_issued = 0, handoff_pinned = 0, handoff_hits = 0, handoff_unused = 0;
    uint64_t cyclic_evictions = 0;
    size_t handoff_remaining = 0;
    std::unordered_map<int, std::vector<float>> cpu_routers;
    std::vector<cpu_draft_layer> cpu_draft_layers;
    std::deque<std::shared_ptr<cpu_prediction>> cpu_pending;
    size_t cpu_router_bytes = 0;
    size_t cpu_draft_bytes = 0;
    int cpu_draft_width = 0, cpu_draft_rank = 0;
    std::atomic<uint64_t> cpu_draft_jobs{0};
    uint64_t cpu_router_load_us = 0, cpu_snapshot_us = 0, cpu_jobs = 0, cpu_expired = 0;
    std::atomic<uint64_t> cpu_compute_us{0};
    std::chrono::steady_clock::time_point cpu_decode_layer_begin;
    uint64_t cpu_decode_layer_ewma_us = 0, cpu_decode_interval_wait_us = 0;
    std::atomic<uint64_t> ssd_decode_reads{0}, ssd_decode_service_ewma_us{0};
    uint64_t ssd_slot_decisions = 0, ssd_slot_sum = 0, ssd_slot_expanded = 0, ssd_demand_pressure = 0;
    uint64_t ssd_retained = 0, ssd_retained_hits = 0, ssd_retained_evictions = 0, ssd_cancelled = 0;
    uint64_t ssd_lfu_evictions = 0;
    uint64_t ssd_admission_skipped = 0;
    int64_t ssd_reuse_decay_step = -1;
    size_t ssd_queue_peak = 0;
    uint64_t ssd_queue_bytes_peak = 0;
    std::unique_ptr<ggml_ssd_worker_pool> cpu_predict_workers;
    uint64_t pf_demand = 0, pf_miss = 0, pf_natural = 0, pf_issued = 0, pf_ready = 0, pf_late = 0;
    uint64_t pf_unused = 0, pf_skipped = 0, pf_bytes = 0, pf_predict_us = 0, pf_wait_us = 0, pf_reclaim_us = 0;
    uint64_t pf_prefill_demand = 0, pf_prefill_miss = 0, pf_prefill_natural = 0;
    uint64_t pf_prefill_issued = 0, pf_prefill_ready = 0, pf_prefill_late = 0, pf_prefill_unused = 0;
    uint64_t pf_prefill_skipped = 0, pf_prefill_bytes = 0, pf_prefill_predict_us = 0;
    uint64_t pf_prefill_score_sync_us = 0, pf_prefill_score_events = 0, pf_prefill_wait_us = 0;
    std::unordered_map<std::string, std::shared_ptr<ggml_ssd_source_file>> files;
    std::unordered_map<const ggml_tensor *, source> sources;
    std::unordered_map<std::string, source> sources_by_name;
    std::unordered_map<key, std::shared_ptr<entry>, key_hash> entries;

    void alloc_buffer(aligned_buffer & dst, size_t size, size_t alignment, bool packed) {
        if (slab_pool_enabled && packed) {
            while (!free_pool.empty()) {
                aligned_buffer buf = std::move(free_pool.back());
                free_pool.pop_back();
                if (buf.length == size && buf.charged == size + alignment - 1 &&
                        ((uintptr_t) buf.base % alignment) == 0) {
                    dst = std::move(buf);
                    ++slab_reuses;
                    return;
                }
            }
            ++slab_allocs;
        }
        dst.resize(size, alignment);
    }

    void recycle_buffer(aligned_buffer & src) {
        if (slab_pool_enabled && src.allocation && src.charged > 0) {
            const size_t max_pool = capacity / src.charged + 4;
            if (free_pool.size() < max_pool) {
                free_pool.push_back(std::move(src));
                return;
            }
        }
        src.allocation.reset();
        src.base = nullptr;
        src.length = 0;
        src.charged = 0;
    }

    void reclaim_cancelled_entry(typename std::unordered_map<key, std::shared_ptr<entry>, key_hash>::iterator it) {
        it->second->ready.wait();
        GGML_ASSERT(!it->second->copy_backend);
        resident_bytes -= it->second->data.charged;
        if (it->second->prefetched && !it->second->demanded) {
            speculative_bytes -= it->second->data.charged;
            if (it->second->prefill_prefetched) { ++pf_prefill_unused; } else { ++pf_unused; }
        }
        recycle_buffer(it->second->data);
        entries.erase(it);
        ++wc_reclaimed;
    }

    void reap_cancelled() {
        std::vector<std::pair<key, uint64_t>> batch;
        {
            std::lock_guard<std::mutex> lock(cancelled_mutex);
            batch.swap(cancelled_entries);
            has_cancelled.store(false, std::memory_order_release);
        }
        for (const auto & item : batch) {
            auto it = entries.find(item.first);
            if (it == entries.end() || it->second->slot != item.second) { continue; }
            if (it->second->demanded || it->second->copy_backend) { continue; }
            reclaim_cancelled_entry(it);
        }
    }

    int exp_fd=-1;
    std::unique_ptr<moe_exp1::directory> exp_dir;
    std::atomic<uint64_t> comp_reads{0},decomp_us{0};
    bool slab_pool_enabled = false;
    int wc_spec_max = 0;
    bool burst_prefetch_enabled = false;
    bool evict_protect_enabled = false;
    std::vector<aligned_buffer> free_pool;
    std::atomic<int64_t> cur_pos{INT64_MIN / 2};
    std::atomic<bool> has_cancelled{false};
    std::mutex cancelled_mutex;
    std::vector<std::pair<key, uint64_t>> cancelled_entries;
    uint64_t slab_allocs = 0, slab_reuses = 0, lazy_syncs = 0, wc_reclaimed = 0;
    uint64_t burst_layers_3 = 0, burst_layers_4 = 0, evict_protected_marks = 0, evict_protected_saved = 0;
    std::atomic<uint64_t> n_packed_reads{0};
    std::atomic<uint64_t> n_bounce_bytes{0};
    std::atomic<uint64_t> n_hits{0};
    std::atomic<uint64_t> n_misses{0};
    std::atomic<uint64_t> n_evictions{0};
    std::atomic<uint64_t> n_disk_bytes{0};
    std::atomic<uint64_t> n_logical_bytes{0};
    std::atomic<uint64_t> n_backend_bytes{0};
    std::atomic<uint64_t> n_backend_saved_bytes{0};
    std::atomic<uint64_t> n_zero_copy_control_bytes{0};
    std::atomic<uint64_t> n_zero_copy_binds{0};
    std::atomic<uint64_t> n_zero_copy_fallbacks{0};
    std::atomic<uint64_t> n_io_us{0};
    std::atomic<uint64_t> n_direct_reads{0};
    std::atomic<uint64_t> n_read_fallbacks{0};
    std::atomic<uint64_t> n_evals{0};
    ggml_ssd_worker_pool workers;
};

std::atomic<uint64_t> ggml_ssd_expert_cache::slot_clock{0};

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
};

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids; // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    int debug;

    // used for debugging graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int debug_realloc;
    int debug_graph_size;
    int debug_prev_graph_size;

    ggml_ssd_expert_cache * ssd_cache;
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        const auto device_type = ggml_backend_dev_type(ggml_backend_get_device(sched->backends[b]));
                        const bool m0_gpu = tensor->op == GGML_OP_MUL_MAT_ID &&
                            getenv("GGML_MOE_FORCE_GPU") && atoi(getenv("GGML_MOE_FORCE_GPU")) == 1 &&
                            (device_type == GGML_BACKEND_DEVICE_TYPE_GPU || device_type == GGML_BACKEND_DEVICE_TYPE_IGPU);
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && (m0_gpu || ggml_backend_offload_op(sched->backends[b], tensor))) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split->n_inputs > 0) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src->flags & GGML_TENSOR_FLAG_INPUT && sched->n_copies > 1) {
                    if (tensor_id_copy(src_id, src_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[src_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy;
                            if (c == sched->cur_copy) {
                                tensor_copy = src; // use the original tensor as the current copy
                            } else {
                                tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
                            ggml_set_input(tensor_copy);
                            ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            tensor_id_copy(src_id, src_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_graph_inputs = sched->n_graph_inputs++;
                        if (n_graph_inputs >= sched->graph_inputs_capacity) {
                            ggml_backend_sched_graph_inputs_grow(sched);
                        }
                        sched->graph_inputs[n_graph_inputs] = src;
                    }
                }

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & deps = *(std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> *) user_data;
            std::vector<ggml_tensor *> & keep = deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .user_data     = */ &alloc_deps,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes;

    // remember the actual graph_size for performing reallocation checks later [GGML_SCHED_DEBUG_REALLOC]
    sched->debug_prev_graph_size = sched->debug_graph_size;
    sched->debug_graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && sched->debug_prev_graph_size == sched->debug_graph_size;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->debug_graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }

        ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;
    if (sched->ssd_cache) { sched->ssd_cache->prepare_cpu_routers(sched->graph); }

    ggml_tensor * prev_ids_tensor = nullptr;
    std::vector<int32_t> ids;
    std::vector<int32_t> token_ids;
    std::vector<ggml_bitset_t> used_ids;
    int64_t route_tokens = 0, route_top_k = 0;

    int prev_backend_id = -1;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }

        // copy the input tensors to the split backend
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
            struct ggml_tensor * input = split->inputs[input_id];
            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

            if (input->flags & GGML_TENSOR_FLAG_INPUT) {
                // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }
                ggml_backend_tensor_copy(input, input_cpy);
            } else {
                // wait for the split backend to finish using the input before overwriting it
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }

                // when offloading MoE weights, we can reduce the amount of data copied by copying only the experts that are used
                ggml_tensor * node = split->graph.nodes[0];
                if (split->graph.n_nodes > 0 &&
                    ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    ggml_backend_buffer_is_host(input->buffer) && (
                    (node->src[0] == input_cpy && node->op == GGML_OP_MUL_MAT_ID)
                    //|| (node->src[1] == input_cpy && node->op == GGML_OP_ADD_ID) /* GGML_OP_ADD_ID weights are small and not worth splitting */
                    )) {

                    const int64_t n_expert   = node->op == GGML_OP_MUL_MAT_ID ? input->ne[2] : input->ne[1];
                    const size_t expert_size = node->op == GGML_OP_MUL_MAT_ID ? input->nb[2] : input->nb[1];

                    ggml_backend_synchronize(input_backend);

                    // get the ids
                    ggml_tensor * ids_tensor = node->src[2];
                    ggml_backend_t ids_backend = split_backend;

                    // if the ids tensor is also an input of the split, it may not have been copied yet to the split backend
                    // in that case, we use the original ids tensor
                    for (int i = input_id + 1; i < split->n_inputs; i++) {
                        if (ids_tensor == tensor_copy(split->inputs[i], split_backend_id, sched->cur_copy)) {
                            ids_tensor = split->inputs[i];
                            ids_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[i]);
                            break;
                        }
                    }

                    if (ids_tensor != prev_ids_tensor) {
                        ids.resize(ggml_nbytes(ids_tensor) / sizeof(int32_t));
                        ggml_backend_tensor_get_async(ids_backend, ids_tensor, ids.data(), 0, ggml_nbytes(ids_tensor));
                        ggml_backend_synchronize(ids_backend);
                        if (sched->ssd_cache != nullptr) {
                            sched->ssd_cache->clear_copy_backend(ids_backend);
                        }

                        // find the used experts
                        used_ids.clear();
                        used_ids.resize(ggml_bitset_size(n_expert));
                        token_ids.clear();
                        token_ids.reserve(ids_tensor->ne[0] * ids_tensor->ne[1]);
                        route_tokens = ids_tensor->ne[1];
                        route_top_k = ids_tensor->ne[0];
                        for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
                            for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
                                int32_t id = ids[i1 * ids_tensor->nb[1]/sizeof(int32_t) + i0 * ids_tensor->nb[0]/sizeof(int32_t)];
                                GGML_ASSERT(id >= 0 && id < n_expert);
                                ggml_bitset_set(used_ids.data(), id);
                                token_ids.push_back(id);
                            }
                        }

                        prev_ids_tensor = ids_tensor;
                    }

                    std::vector<int32_t> selected_ids;
                    selected_ids.reserve(n_expert);
                    for (int32_t id = 0; id < n_expert; ++id) {
                        if (ggml_bitset_get(used_ids.data(), id)) {
                            selected_ids.push_back(id);
                        }
                    }

                    if (sched->ssd_cache != nullptr) {
                        auto cached = sched->ssd_cache->acquire(input, selected_ids, n_expert, expert_size, split_backend);
                        if (cached.size() == selected_ids.size()) {
                            const bool zero_copy_requested = sched->ssd_cache->is_packed(input) &&
                                getenv("GGML_MOE_ZERO_COPY") && atoi(getenv("GGML_MOE_ZERO_COPY")) == 1;
                            if (zero_copy_requested) {
                                std::vector<const void *> pointers(n_expert, cached.front().data());
                                size_t saved_bytes = 0;
                                bool ready = true;
                                for (size_t i = 0; i < selected_ids.size(); ++i) {
                                    if (!sched->ssd_cache->wait_ready(cached[i].block)) {
                                        ready = false;
                                        break;
                                    }
                                    if (cached[i].block->copy_backend && cached[i].block->copy_backend != split_backend) {
                                        ggml_backend_synchronize(cached[i].block->copy_backend);
                                    }
                                    if (getenv("GGML_MOE_VERIFY_WEIGHTS") && atoi(getenv("GGML_MOE_VERIFY_WEIGHTS")) == 1) {
                                        const size_t expert_offset = (size_t) selected_ids[i] * expert_size;
                                        const bool equal = memcmp(cached[i].data(), (const uint8_t *) input->data + expert_offset, cached[i].size) == 0;
                                        moe_trace.emit("weight_check", input->name, selected_ids[i], cached[i].block->slot, cached[i].size, equal ? "pass" : "fail");
                                        if (!equal) { return GGML_STATUS_FAILED; }
                                    }
                                    pointers[selected_ids[i]] = cached[i].data();
                                    saved_bytes += cached[i].size;
                                }
                                using set_expert_ptrs_t = bool (*)(ggml_backend_t, const ggml_tensor *, const ggml_tensor *, const void * const *, size_t);
                                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(split_backend));
                                auto set_expert_ptrs = (set_expert_ptrs_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_set_expert_ptrs");
                                if (ready && set_expert_ptrs && set_expert_ptrs(split_backend, node, input_cpy, pointers.data(), pointers.size())) {
                                    for (size_t i = 0; i < selected_ids.size(); ++i) {
                                        cached[i].block->copy_backend = split_backend;
                                        moe_trace.emit("zero_copy_bind", input->name, selected_ids[i], cached[i].block->slot,
                                                cached[i].size, ggml_backend_name(split_backend));
                                    }
                                    sched->ssd_cache->add_zero_copy(saved_bytes, pointers.size() * sizeof(void *));
                                    sched->ssd_cache->prefetch_after_demand(input, selected_ids,
                                            token_ids, route_tokens, route_top_k, split_backend);
                                    continue;
                                }
                                sched->ssd_cache->add_zero_copy_fallback();
                            }
                            for (size_t i = 0; i < selected_ids.size(); ++i) {
                                if (!sched->ssd_cache->wait_ready(cached[i].block)) { return GGML_STATUS_FAILED; }
                                if (cached[i].block->copy_backend && cached[i].block->copy_backend != split_backend) {
                                    ggml_backend_synchronize(cached[i].block->copy_backend);
                                }
                                const size_t expert_offset = (size_t) selected_ids[i] * expert_size;
                                if (sched->ssd_cache->is_packed(input) && getenv("GGML_MOE_VERIFY_WEIGHTS") && atoi(getenv("GGML_MOE_VERIFY_WEIGHTS")) == 1) {
                                    const bool equal = memcmp(cached[i].data(), (const uint8_t *) input->data + expert_offset, cached[i].size) == 0;
                                    moe_trace.emit("weight_check", input->name, selected_ids[i], cached[i].block->slot, cached[i].size, equal ? "pass" : "fail");
                                    if (!equal) { return GGML_STATUS_FAILED; }
                                }
                                moe_trace.emit("copy_submit", input->name, selected_ids[i], cached[i].block->slot,
                                        cached[i].size, ggml_backend_name(split_backend));
                                ggml_backend_tensor_set_async(split_backend, input_cpy,
                                        cached[i].data(), expert_offset, cached[i].size);
                                cached[i].block->copy_backend = split_backend;
                                if (moe_trace.file) {
                                    ggml_backend_synchronize(split_backend);
                                    moe_trace.emit("copy_complete", input->name, selected_ids[i], cached[i].block->slot,
                                            cached[i].size, "host_observed_backend_sync");
                                    if (getenv("GGML_MOE_VERIFY_WEIGHTS") && atoi(getenv("GGML_MOE_VERIFY_WEIGHTS")) == 1) {
                                        std::vector<uint8_t> check(cached[i].size);
                                        ggml_backend_tensor_get(input_cpy, check.data(), expert_offset, check.size());
                                        const bool equal = memcmp(check.data(), cached[i].data(), check.size()) == 0;
                                        moe_trace.emit("copy_check", input->name, selected_ids[i], cached[i].block->slot,
                                                check.size(), equal ? "pass" : "fail");
                                        if (!equal) { return GGML_STATUS_FAILED; }
                                    }
                                }
                                sched->ssd_cache->add_backend_copy(cached[i].size);
                            }
                            sched->ssd_cache->prefetch_after_demand(input, selected_ids,
                                    token_ids, route_tokens, route_top_k, split_backend);
                            continue;
                        }
                        if (sched->ssd_cache->is_packed(input)) {
                            GGML_LOG_ERROR("ssd_moe_cache: insufficient packed cache capacity for %s (%zu experts); increase cache or reduce batch size\n",
                                    input->name, selected_ids.size());
                            return GGML_STATUS_ALLOC_FAILED;
                        }
                        moe_trace.emit("cache_fallback", input->name);
                    }

                    // group consecutive experts and copy them together
                    auto copy_experts = [&](int32_t first_id, int32_t last_id) {
                        const size_t expert_offset = first_id * expert_size;
                        const size_t expert_size_copy =  (last_id - first_id + 1) * expert_size;
                        const size_t padding = std::min<size_t>(expert_size, 512);
                        const size_t padding_end = last_id < n_expert - 1 ? padding : 0;

                        moe_trace.emit("mmap_copy_submit", input->name, first_id, 0,
                                expert_size_copy + padding_end, ggml_backend_name(split_backend));

                        ggml_backend_tensor_set_async(split_backend,
                            input_cpy,
                            (const uint8_t *)input->data + expert_offset, expert_offset,
                            // copy a bit extra at the to ensure there are no NaNs in the padding of the last expert
                            // this is necessary for MMQ in the CUDA backend
                            expert_size_copy + padding_end);
                        if (moe_trace.file) {
                            ggml_backend_synchronize(split_backend);
                            moe_trace.emit("mmap_copy_complete", input->name, first_id, 0,
                                    expert_size_copy + padding_end, "host_observed_backend_sync");
                        }
                        if (sched->ssd_cache != nullptr) {
                            sched->ssd_cache->add_backend_copy(expert_size_copy + padding_end);
                        }
                    };

                    int id = 0;
                    while (!ggml_bitset_get(used_ids.data(), id)) {
                        id++;
                    }
                    int32_t first_id = id;
                    int32_t last_id = first_id;

                    for (++id; id < n_expert; ++id) {
                        if (!ggml_bitset_get(used_ids.data(), id)) {
                            continue;
                        }

                        if (id == last_id + 1) {
                            last_id = id;
                            continue;
                        }

                        copy_experts(first_id, last_id);

                        first_id = id;
                        last_id = id;
                    }
                    copy_experts(first_id, last_id);
                } else {
                    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
                    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
                    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                        ggml_backend_synchronize(input_backend);
                        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                        } else {
                            ggml_backend_synchronize(split_backend);
                        }
                        ggml_backend_tensor_copy(input, input_cpy);
                    }
                }
            }
        }

        if (moe_trace.file) {
            // Diagnostic only: node boundaries disable fusion and add synchronization.
            for (int j = 0; j < split->graph.n_nodes; ++j) {
                ggml_tensor * node = split->graph.nodes[j];
                if (node->op == GGML_OP_MUL_MAT_ID) {
                    ggml_backend_synchronize(split_backend);
                    ggml_tensor * selected = node->src[2];
                    std::vector<int32_t> values(ggml_nbytes(selected) / sizeof(int32_t));
                    ggml_backend_tensor_get(selected, values.data(), 0, ggml_nbytes(selected));
                    std::string extra = ",\"n_experts\":" + std::to_string(node->src[0]->ne[2]) +
                        ",\"top_k\":" + std::to_string(selected->ne[0]) + ",\"ids\":[";
                    for (int64_t t = 0; t < selected->ne[1]; ++t) {
                        if (t) { extra += ','; }
                        extra += '[';
                        for (int64_t k = 0; k < selected->ne[0]; ++k) {
                            if (k) { extra += ','; }
                            extra += std::to_string(values[t * selected->nb[1]/sizeof(int32_t) + k * selected->nb[0]/sizeof(int32_t)]);
                        }
                        extra += ']';
                    }
                    extra += ']';
                    moe_trace.emit("consumer_begin", node->src[0]->name, -1, 0, ggml_nbytes(node->src[0]),
                            ggml_backend_name(split_backend), extra.c_str());
                }
                struct ggml_cgraph view = ggml_graph_view(&split->graph, j, j + 1);
                const auto status = ggml_backend_graph_compute_async(split_backend, &view);
                if (status != GGML_STATUS_SUCCESS) { return status; }
                ggml_backend_synchronize(split_backend);
                if (sched->ssd_cache && sched->ssd_cache->needs_score(node)) {
                    sched->ssd_cache->consume_score(node, split_backend, 0);
                }
                if (node->op == GGML_OP_MUL_MAT_ID) {
                    moe_trace.emit("consumer_end", node->src[0]->name, -1, 0, 0, ggml_backend_name(split_backend));
                }
            }
        } else if (!sched->callback_eval && !(sched->ssd_cache && sched->ssd_cache->needs_prediction_callback())) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = (sched->callback_eval && sched->callback_eval(t, true, sched->callback_eval_user_data)) ||
                    (sched->ssd_cache && sched->ssd_cache->needs_score(t));

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = (sched->callback_eval && sched->callback_eval(t, true, sched->callback_eval_user_data)) ||
                        (sched->ssd_cache && sched->ssd_cache->needs_score(t));
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                const auto sync_begin = std::chrono::steady_clock::now();
                if (need || sched->callback_eval) { ggml_backend_synchronize(split_backend); }
                if (sched->ssd_cache && sched->ssd_cache->needs_score(t)) {
                    sched->ssd_cache->consume_score(t, split_backend,
                        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - sync_begin).count());
                }
                if (need && sched->callback_eval && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        prev_backend_id = split_backend_id;
    }

    return GGML_STATUS_SUCCESS;
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies      = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->debug_graph_size = 0;
    sched->debug_prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_configure_ssd_cache(
        ggml_backend_sched_t sched,
        const struct ggml_backend_sched_ssd_config * config) {
    GGML_ASSERT(sched);
    GGML_ASSERT(config);
    GGML_ASSERT(config->cache_size > 0);
    GGML_ASSERT(config->n_workers > 0);
    delete sched->ssd_cache;
    sched->ssd_cache = new ggml_ssd_expert_cache(config->cache_size, config->n_workers, config->stats);
}

void ggml_backend_sched_register_ssd_tensor(
        ggml_backend_sched_t sched,
        const struct ggml_tensor * tensor,
        const char * path,
        uint64_t file_offset) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sched->ssd_cache);
    GGML_ASSERT(tensor);
    GGML_ASSERT(path);
    sched->ssd_cache->register_tensor(tensor, path, file_offset);
}

void ggml_backend_sched_register_ssd_packed_tensor(
        ggml_backend_sched_t sched, const ggml_tensor * tensor, const char * path,
        uint64_t file_offset, size_t record_size, size_t slice_offset, const ggml_tensor * group) {
    GGML_ASSERT(sched && sched->ssd_cache && tensor && path && group && record_size);
    sched->ssd_cache->register_tensor(tensor, path, file_offset, record_size, slice_offset, group);
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    if (sched->ssd_cache != nullptr) {
        for (int b = 0; b < sched->n_backends; ++b) {
            ggml_backend_synchronize(sched->backends[b]);
        }
    }
    delete sched->ssd_cache;
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,       0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    const enum ggml_status result = ggml_backend_sched_compute_splits(sched);
    if (sched->ssd_cache != nullptr) {
        sched->ssd_cache->report(false);
    }
    return result;
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
