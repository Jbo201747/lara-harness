#ifndef GPU_CANARY_API_H
#define GPU_CANARY_API_H

#include <stdint.h>

#define GPU_CANARY_BYTES 16384

/* Swift-facing, layout-agnostic API. */
void     *gpu_canary_map(const char *path);
void      gpu_canary_unmap(void *base);
void      gpu_canary_reset(void *base);
uint32_t  gpu_canary_get(void *base, int idx);
void      gpu_canary_set(void *base, int idx, uint32_t v);
uint64_t  gpu_canary_magic(void *base);
void      gpu_canary_note(void *base, const char *note);

#endif
