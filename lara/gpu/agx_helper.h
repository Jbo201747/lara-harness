#ifndef AGX_HELPER_H
#define AGX_HELPER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AGX transport, transplanted from murk-sus/F1OOB-PoC:
 *   - IOSurfaceRoot selector 0 with an in-band XML property list
 *   - AGXAccelerator IOServiceOpen(type 1)
 *   - AGXAccelerator selector 8, type 0x82, to build a GPU resource
 *
 * Returns 1 on success; gpuVA/span/objVA/ac are filled in. objVA is the
 * user-mapped AGX resource object (selector-8 out+0x10).
 */
int agx_open_map(uint64_t *gpuVA, uint64_t *span, uint64_t *objVA, uint32_t *ac);

/* mach_vm_read_overwrite(mach_task_self(), va, len, buf, &copied). */
int agx_read_obj(uint64_t va, void *buf, size_t len);

/* Close the AGX user client and the IOSurfaceRoot connection. */
void agx_close(uint32_t ac);

#ifdef __cplusplus
}
#endif
#endif
