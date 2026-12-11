/*
 * gpuworker — the client half of the SPTM UAT context-removal canary.
 *
 * It maps the shared page, submits one long-running compute kernel through
 * its own Metal device/queue, and exits without waiting for the GPU. The
 * parent process keeps the same page mapped and, once this task is gone,
 * sets `go`. If the kernel can still see `go` and write `marker`, the
 * GPU kept a translation belonging to a dead task.
 *
 * Built by scripts/build_ipa.sh and placed in lara.app/Frameworks/.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>

#include "gpu_canary.h"

static uint32_t clamp_limit(uint64_t v) {
    if (v == 0) v = 1000000000ULL;
    if (v > 0xffffffffULL) v = 0xffffffffULL;
    return (uint32_t)v;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: gpuworker <shared-file> [spin-limit] [metallib]\n");
            return 2;
        }

        const char *shared_path = argv[1];
        uint32_t limit = clamp_limit(argc > 2 ? strtoull(argv[2], NULL, 0) : 0);

        NSString *metallib = nil;
        if (argc > 3) {
            metallib = [NSString stringWithUTF8String:argv[3]];
        } else {
            NSString *self = [NSString stringWithUTF8String:argv[0]];
            metallib = [[self stringByDeletingLastPathComponent]
                        stringByAppendingPathComponent:@"gpuworker.metallib"];
        }

        int fd = open(shared_path, O_RDWR);
        if (fd < 0) {
            perror("gpuworker: open");
            return 3;
        }
        void *base = mmap(NULL, GPU_CANARY_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (base == MAP_FAILED) {
            perror("gpuworker: mmap");
            return 4;
        }

        gpu_canary_t *c = (gpu_canary_t *)base;
        gpu_canary_store(c, 6, 1); /* helper_ready */

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            gpu_canary_store(c, 7, 0xE1);
            return 5;
        }

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:metallib] error:&err];
        if (!lib) {
            fprintf(stderr, "gpuworker: library %s: %s\n",
                    metallib.UTF8String, err.description.UTF8String);
            gpu_canary_store(c, 7, 0xE2);
            return 6;
        }

        id<MTLFunction> fn = [lib newFunctionWithName:@"canary"];
        if (!fn) {
            gpu_canary_store(c, 7, 0xE3);
            return 7;
        }

        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "gpuworker: pipeline: %s\n", err.description.UTF8String);
            gpu_canary_store(c, 7, 0xE4);
            return 8;
        }

        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:base
                                                   length:GPU_CANARY_BYTES
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (!buf) {
            fprintf(stderr, "gpuworker: newBufferWithBytesNoCopy failed\n");
            gpu_canary_store(c, 7, 0xE5);
            return 9;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc setBytes:&limit length:sizeof(limit) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];

        gpu_canary_store(c, 5, 1); /* submitted */

        /* Give the command processor a moment to actually start the kernel. */
        for (int i = 0; i < 1000; i++) {
            if (gpu_canary_load(c, 0) != 0) break;
            usleep(100);
        }

        _exit(0);
    }
}
