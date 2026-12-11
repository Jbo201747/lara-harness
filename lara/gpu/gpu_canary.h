#ifndef GPU_CANARY_H
#define GPU_CANARY_H

#include <stdint.h>
#include <stdatomic.h>
#include <stddef.h>

#include "gpu_canary_api.h"

#define GPU_CANARY_MAGIC   0x4750554154455354ULL /* "GPUATEST" */
#define GPU_CANARY_VERSION 2

/*
 * Layout is shared verbatim with gpuworker.metal.
 *
 * Indices 0..7 are the only fields the GPU touches. Keep them first and
 * 32-bit so the Metal side can treat the buffer as `device atomic_uint *`.
 *
 *   0 started      1 go          2 marker      3 done
 *   4 timeout      5 submitted   6 helper_ready 7 helper_exit
 */
typedef struct {
    _Atomic uint32_t started;
    _Atomic uint32_t go;
    _Atomic uint32_t marker;
    _Atomic uint32_t done;
    _Atomic uint32_t timeout;
    _Atomic uint32_t submitted;
    _Atomic uint32_t helper_ready;
    _Atomic uint32_t helper_exit;

    _Atomic uint32_t pid;
    _Atomic uint32_t reserved2;

    uint64_t submit_ts;
    uint64_t death_ts;
    uint64_t go_ts;
    uint64_t marker_ts;
    uint64_t observe_ts;

    uint64_t magic;
    uint32_t version;
    uint32_t reserved;

    uint64_t spin_limit;
    char note[128];
} gpu_canary_t;

_Static_assert(offsetof(gpu_canary_t, started) == 0, "gpu_canary layout");
_Static_assert(offsetof(gpu_canary_t, go) == 4, "gpu_canary layout");
_Static_assert(offsetof(gpu_canary_t, marker) == 8, "gpu_canary layout");
_Static_assert(offsetof(gpu_canary_t, done) == 12, "gpu_canary layout");
_Static_assert(offsetof(gpu_canary_t, timeout) == 16, "gpu_canary layout");
_Static_assert(offsetof(gpu_canary_t, submitted) == 20, "gpu_canary layout");

static inline uint32_t gpu_canary_load(const gpu_canary_t *c, int idx) {
    return atomic_load_explicit((const _Atomic uint32_t *)c + idx, memory_order_acquire);
}

static inline void gpu_canary_store(gpu_canary_t *c, int idx, uint32_t v) {
    atomic_store_explicit((_Atomic uint32_t *)c + idx, v, memory_order_release);
}

#endif
