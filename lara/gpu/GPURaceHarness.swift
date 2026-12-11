import Foundation
import Combine
import Darwin
import Metal

final class GPURaceHarness: ObservableObject {
    @Published var lines: [String] = []
    @Published var running = false

    private let work = DispatchQueue(label: "lara.gpu.race", qos: .userInitiated)

    // Tuned so the kernel is still spinning when the task is reaped and the
    // observer releases `go` ~250 ms later. If the kernel times out first the
    // result says so instead of silently looking like a negative.
    private let spinLimit: UInt32 = 1_500_000_000

    func run() {
        guard !running else { return }
        running = true
        lines.removeAll()
        work.async { [weak self] in
            guard let self else { return }
            self.runSpawned()
            DispatchQueue.main.async { self.running = false }
        }
    }

    func sanity() {
        guard !running else { return }
        running = true
        lines.removeAll()
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.runSanity()
            self.running = false
        }
    }

    private func emit(_ s: String) {
        NSLog("[gpu-race] %@", s)
        DispatchQueue.main.async { self.lines.append(s) }
    }

    private func nowNs() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

    private func ms(_ ns: UInt64) -> String {
        String(format: "%.1f", Double(ns) / 1_000_000.0)
    }

    private func metallibPath() -> String {
        let dir = Bundle.main.privateFrameworksPath
            ?? (Bundle.main.bundlePath + "/Frameworks")
        return dir + "/gpuworker.metallib"
    }

    private func runSanity() {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            emit("SANITY: no Metal device")
            return
        }
        guard let queue = dev.makeCommandQueue() else {
            emit("SANITY: no command queue")
            return
        }
        let libPath = metallibPath()
        guard let lib = try? dev.makeLibrary(URL: URL(fileURLWithPath: libPath)) else {
            emit("SANITY: cannot load \(libPath)")
            return
        }
        guard let fn = lib.makeFunction(name: "canary") else {
            emit("SANITY: no canary function")
            return
        }
        guard let pso = try? dev.makeComputePipelineState(function: fn) else {
            emit("SANITY: no pipeline state")
            return
        }

        let path = NSTemporaryDirectory() + "gpu_sanity.bin"
        unlink(path)
        guard let base = gpu_canary_map(path) else {
            emit("SANITY: mmap failed")
            return
        }
        defer { gpu_canary_unmap(base) }

        gpu_canary_reset(base)
        gpu_canary_set(base, 1, 1) // go immediately

        guard let buf = dev.makeBuffer(bytesNoCopy: base,
                                       length: Int(GPU_CANARY_BYTES),
                                       options: .storageModeShared,
                                       deallocator: nil) else {
            emit("SANITY: newBufferWithBytesNoCopy failed (file-backed pages rejected)")
            return
        }
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            emit("SANITY: no command buffer")
            return
        }

        enc.setComputePipelineState(pso)
        enc.setBuffer(buf, offset: 0, index: 0)
        var lim: UInt32 = 1_000_000
        withUnsafeBytes(of: &lim) { enc.setBytes($0.baseAddress!, length: 4, index: 1) }
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        emit("SANITY started=\(gpu_canary_get(base, 0)) marker=\(gpu_canary_get(base, 2)) done=\(gpu_canary_get(base, 3)) timeout=\(gpu_canary_get(base, 4))")
    }

    private func runSpawned() {
        let helper = (Bundle.main.privateFrameworksPath
                      ?? (Bundle.main.bundlePath + "/Frameworks")) + "/gpuworker"
        let lib = metallibPath()

        guard FileManager.default.isExecutableFile(atPath: helper) else {
            emit("ERROR: helper missing or not executable: \(helper)")
            return
        }

        let path = NSTemporaryDirectory() + "gpu_canary.bin"
        unlink(path)
        guard let base = gpu_canary_map(path) else {
            emit("ERROR: mmap failed for \(path)")
            return
        }
        defer { gpu_canary_unmap(base) }

        gpu_canary_reset(base)
        emit("helper \(helper)")
        emit("metallib \(lib)")
        emit("shared \(path)")

        var pid: pid_t = 0
        var argv: [UnsafeMutablePointer<CChar>?] = [
            strdup(helper),
            strdup(path),
            strdup(String(spinLimit)),
            strdup(lib),
            nil
        ]
        defer { for p in argv { if let p { free(p) } } }

        let fa = UnsafeMutablePointer<posix_spawn_file_actions_t>.allocate(capacity: 1)
        let attr = UnsafeMutablePointer<posix_spawnattr_t>.allocate(capacity: 1)
        memset(fa, 0, MemoryLayout<posix_spawn_file_actions_t>.size)
        memset(attr, 0, MemoryLayout<posix_spawnattr_t>.size)
        posix_spawn_file_actions_init(fa)
        posix_spawnattr_init(attr)
        defer {
            posix_spawn_file_actions_destroy(fa)
            posix_spawnattr_destroy(attr)
            fa.deallocate()
            attr.deallocate()
        }

        let spawnNs = nowNs()
        let rc = helper.withCString { helperC in
            argv.withUnsafeMutableBufferPointer { buf in
                posix_spawn(&pid, helperC, fa, attr, buf.baseAddress, environ)
            }
        }
        if rc != 0 {
            emit("ERROR: posix_spawn rc=\(rc) errno=\(errno) (\(String(cString: strerror(errno))))")
            return
        }
        emit("spawned pid \(pid)")

        var sawStarted = false
        var status: Int32 = 0
        var reaped = false

        while nowNs() - spawnNs < 5_000_000_000 {
            if gpu_canary_get(base, 0) != 0 { sawStarted = true }
            let r = waitpid(pid, &status, WNOHANG)
            if r == pid { reaped = true; break }
            if r < 0 { break }
            usleep(1_000)
        }
        if !reaped {
            kill(pid, SIGKILL)
            status = 0
            _ = waitpid(pid, &status, 0)
            emit("helper did not exit; killed")
        }

        let deathNs = nowNs()
        if !sawStarted && gpu_canary_get(base, 0) != 0 { sawStarted = true }
        emit("helper gone +\(ms(deathNs - spawnNs)) ms status=\(status) started=\(sawStarted ? 1 : 0)")
        emit("helper_ready=\(gpu_canary_get(base, 6)) submitted=\(gpu_canary_get(base, 5)) helper_exit=\(gpu_canary_get(base, 7))")

        // Let the task teardown (and therefore the UAT context removal) land.
        usleep(250_000)

        let goNs = nowNs()
        gpu_canary_set(base, 1, 1)
        emit("go set +\(ms(goNs - deathNs)) ms after death")

        var marker = false
        while nowNs() - goNs < 10_000_000_000 {
            if gpu_canary_get(base, 2) != 0 { marker = true; break }
            if gpu_canary_get(base, 3) != 0 { break }
            usleep(2_000)
        }

        let started = gpu_canary_get(base, 0)
        let done = gpu_canary_get(base, 3)
        let timeout = gpu_canary_get(base, 4)

        emit("RESULT started=\(started) marker=\(marker ? 1 : 0) done=\(done) timeout=\(timeout)")
        if marker {
            emit("VERDICT: RACE FIRED — GPU wrote through the dead task's context after go")
        } else if started == 0 {
            emit("VERDICT: INVALID — kernel never started; submit or Metal setup failed")
        } else if timeout != 0 {
            emit("VERDICT: INCONCLUSIVE — kernel timed out before go (raise spinLimit)")
        } else {
            emit("VERDICT: NO LATE WRITE — translation was gone or the driver quiesced the context")
        }
    }
}
