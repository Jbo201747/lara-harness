/*
 * GPUCanary — the client half of the SPTM UAT canary, running as a Share
 * Extension so iOS launches it as a real second task (posix_spawn is denied
 * to a sandboxed host app).
 *
 * The host app creates the app-group file, presents the share sheet, and
 * waits. This extension maps the same file, submits one long-running Metal
 * kernel through its own device/queue, records `submitted`, and _exit()s
 * without waiting for the GPU. The host then writes `go`; a `marker` after
 * that means the GPU kept translating through a context whose task is gone.
 */

#import <UIKit/UIKit.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>

#include "gpu_canary.h"

static NSString *const kAppGroup = @"group.com.roooot.lara.AMZ9N7PASY";

@interface GPUCanaryViewController : UIViewController
@end

@implementation GPUCanaryViewController

- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = [UIColor clearColor];
    [self runCanary];
}

- (void)fail:(uint32_t)code {
    _exit((int)code);
}

- (void)runCanary {
    NSURL *dir = [[NSFileManager defaultManager]
                  containerURLForSecurityApplicationGroupIdentifier:kAppGroup];
    if (!dir) [self fail:0xE0];

    NSString *path = [[dir URLByAppendingPathComponent:@"gpu_canary.bin"] path];
    int fd = open(path.UTF8String, O_RDWR);
    if (fd < 0) [self fail:0xE1];

    void *base = mmap(NULL, GPU_CANARY_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) [self fail:0xE2];

    gpu_canary_t *c = (gpu_canary_t *)base;

    /*
     * Death proof: hold an exclusive flock for the life of this process.
     * The host cannot take the lock until the kernel closes our fds at exit,
     * so "host acquired the lock" means this extension task is gone.
     */
    NSString *lockPath = [[dir URLByAppendingPathComponent:@"gpu_canary.lock"] path];
    int lockFd = open(lockPath.UTF8String, O_CREAT | O_RDWR, 0644);
    if (lockFd < 0) {
        gpu_canary_store(c, 7, 0xD1);
        [self fail:0xD1];
    }
    if (flock(lockFd, LOCK_EX) != 0) {
        gpu_canary_store(c, 7, 0xD2);
        [self fail:0xD2];
    }

    gpu_canary_store(c, 8, (uint32_t)getpid());
    gpu_canary_store(c, 6, 1); /* helper_ready */

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { gpu_canary_store(c, 7, 0xC1); [self fail:0xC1]; }

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (!queue) { gpu_canary_store(c, 7, 0xC2); [self fail:0xC2]; }

    NSString *libPath = [[NSBundle mainBundle] pathForResource:@"gpuworker" ofType:@"metallib"];
    if (!libPath) { gpu_canary_store(c, 7, 0xC3); [self fail:0xC3]; }

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:libPath] error:&err];
    if (!lib) { gpu_canary_store(c, 7, 0xC4); [self fail:0xC4]; }

    id<MTLFunction> fn = [lib newFunctionWithName:@"canary"];
    if (!fn) { gpu_canary_store(c, 7, 0xC5); [self fail:0xC5]; }

    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { gpu_canary_store(c, 7, 0xC6); [self fail:0xC6]; }

    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:base
                                               length:GPU_CANARY_BYTES
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
    if (!buf) { gpu_canary_store(c, 7, 0xC7); [self fail:0xC7]; }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!cb || !enc) { gpu_canary_store(c, 7, 0xC8); [self fail:0xC8]; }

    uint32_t limit = 1500000000u;
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&limit length:sizeof(limit) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    [cb commit];

    gpu_canary_store(c, 5, 1); /* submitted */

    /* Let the command processor start the kernel before the task dies. */
    for (int i = 0; i < 100; i++) {
        if (gpu_canary_load(c, 0) != 0) break;
        usleep(100);
    }

    _exit(0);
}

@end
