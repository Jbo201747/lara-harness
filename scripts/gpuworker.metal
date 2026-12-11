#include <metal_stdlib>
using namespace metal;

/*
 * The buffer is the gpu_canary_t header, viewed as eight atomics.
 * 0 started, 1 go, 2 marker, 3 done, 4 timeout.
 *
 * The kernel can only publish `marker` after the observer writes `go`.
 * The observer writes `go` only after the client task is gone, so a
 * post-`go` marker proves the GPU was still translating through a context
 * whose owner had already been torn down.
 */
kernel void canary(device atomic_uint *h [[buffer(0)]],
                   constant uint &limit [[buffer(1)]],
                   uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;

    atomic_store_explicit(&h[0], 0x11111111u, memory_order_relaxed);

    uint i = 0u;
    uint g = 0u;
    do {
        g = atomic_load_explicit(&h[1], memory_order_relaxed);
        i++;
    } while (g == 0u && i < limit);

    if (g != 0u) {
        atomic_store_explicit(&h[2], 0xdeadbeefu, memory_order_relaxed);
    } else {
        atomic_store_explicit(&h[4], 1u, memory_order_relaxed);
    }
    atomic_store_explicit(&h[3], 1u, memory_order_relaxed);
}
