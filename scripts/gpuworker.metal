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

    h[0].store(0x11111111u, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);

    uint i = 0u;
    uint g = 0u;
    do {
        g = h[1].load(memory_order_acquire);
        i++;
    } while (g == 0u && i < limit);

    if (g != 0u) {
        h[2].store(0xdeadbeefu, memory_order_relaxed);
    } else {
        h[4].store(1u, memory_order_relaxed);
    }
    h[3].store(1u, memory_order_relaxed);
}
