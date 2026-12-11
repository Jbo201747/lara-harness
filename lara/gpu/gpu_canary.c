#include "gpu_canary.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <string.h>
#include <stdlib.h>

void *gpu_canary_map(const char *path) {
    if (!path) return NULL;
    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return NULL;
    if (ftruncate(fd, GPU_CANARY_BYTES) != 0) {
        close(fd);
        return NULL;
    }
    void *p = mmap(NULL, GPU_CANARY_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    return p;
}

void gpu_canary_unmap(void *base) {
    if (base) munmap(base, GPU_CANARY_BYTES);
}

void gpu_canary_reset(void *base) {
    if (!base) return;
    memset(base, 0, GPU_CANARY_BYTES);
    gpu_canary_t *c = (gpu_canary_t *)base;
    c->magic = GPU_CANARY_MAGIC;
    c->version = GPU_CANARY_VERSION;
}

uint32_t gpu_canary_get(void *base, int idx) {
    if (!base || idx < 0 || idx > 7) return 0;
    return gpu_canary_load((const gpu_canary_t *)base, idx);
}

void gpu_canary_set(void *base, int idx, uint32_t v) {
    if (!base || idx < 0 || idx > 7) return;
    gpu_canary_store((gpu_canary_t *)base, idx, v);
}

uint64_t gpu_canary_magic(void *base) {
    if (!base) return 0;
    return ((gpu_canary_t *)base)->magic;
}

void gpu_canary_note(void *base, const char *note) {
    if (!base || !note) return;
    gpu_canary_t *c = (gpu_canary_t *)base;
    strlcpy(c->note, note, sizeof(c->note));
}
