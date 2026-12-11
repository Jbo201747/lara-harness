import Foundation
import Combine
import Darwin
import Metal
import UIKit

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

    private func spawnHelper(_ helper: String, shared: String, lib: String, pid: inout pid_t) -> Int32 {
        var argv: [UnsafeMutablePointer<CChar>?] = [
            strdup(helper),
            strdup(shared),
            strdup(String(spinLimit)),
            strdup(lib),
            nil
        ]
        defer { for p in argv { if let p { free(p) } } }

        var fa: posix_spawn_file_actions_t?
        var attr: posix_spawnattr_t?
        posix_spawn_file_actions_init(&fa)
        posix_spawnattr_init(&attr)
        defer {
            posix_spawn_file_actions_destroy(&fa)
            posix_spawnattr_destroy(&attr)
        }

        return helper.withCString { helperC in
            argv.withUnsafeMutableBufferPointer { buf in
                posix_spawn(&pid, helperC, &fa, &attr, buf.baseAddress, environ)
            }
        }
    }

    // Runs in a forked child. Keep this free of logging, dispatch and ARC-heavy
    // work: the child inherits a snapshot of a multithreaded process, so a
    // driver lock held by another thread would deadlock it. alarm() bounds that.
    private func runChild(base: UnsafeMutableRawPointer, lib: String) {
        _ = alarm(6)
        guard let dev = MTLCreateSystemDefaultDevice() else {
            gpu_canary_set(base, 7, 0xC1); _exit(0xC1)
        }
        guard let queue = dev.makeCommandQueue() else {
            gpu_canary_set(base, 7, 0xC2); _exit(0xC2)
        }
        guard let library = try? dev.makeLibrary(URL: URL(fileURLWithPath: lib)) else {
            gpu_canary_set(base, 7, 0xC3); _exit(0xC3)
        }
        guard let fn = library.makeFunction(name: "canary") else {
            gpu_canary_set(base, 7, 0xC4); _exit(0xC4)
        }
        guard let pso = try? dev.makeComputePipelineState(function: fn) else {
            gpu_canary_set(base, 7, 0xC5); _exit(0xC5)
        }
        guard let buf = dev.makeBuffer(bytesNoCopy: base,
                                       length: Int(GPU_CANARY_BYTES),
                                       options: .storageModeShared,
                                       deallocator: nil) else {
            gpu_canary_set(base, 7, 0xC6); _exit(0xC6)
        }
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            gpu_canary_set(base, 7, 0xC7); _exit(0xC7)
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(buf, offset: 0, index: 0)
        var lim = spinLimit
        withUnsafeBytes(of: &lim) { enc.setBytes($0.baseAddress!, length: 4, index: 1) }
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        gpu_canary_set(base, 5, 1)
        for _ in 0..<100 {
            if gpu_canary_get(base, 0) != 0 { break }
            usleep(100)
        }
        _exit(0)
    }

    private func runSpawned() {
        let helper = (Bundle.main.privateFrameworksPath
                      ?? (Bundle.main.bundlePath + "/Frameworks")) + "/gpuworker"
        let lib = metallibPath()

        guard FileManager.default.fileExists(atPath: helper) else {
            emit("ERROR: helper missing: \(helper)")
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

        // iLoader re-signs the bundle and can drop the executable bit on a
        // nested helper. Try chmod in place, then fall back to a writable
        // copy in the app's tmp directory (the Mach-O signature travels with
        // the file; only the path changes).
        if !FileManager.default.isExecutableFile(atPath: helper) {
            let r = chmod(helper, 0o755)
            emit("helper not executable; chmod rc=\(r) errno=\(errno)")
        }

        let spawnNs = nowNs()
        var pid: pid_t = 0
        var usedHelper = helper
        var usedLib = lib
        var rc = spawnHelper(usedHelper, shared: path, lib: usedLib, pid: &pid)

        if rc != 0 {
            emit("spawn in place rc=\(rc) errno=\(errno); trying tmp copy")
            let tmpDir = NSTemporaryDirectory()
            let tmpHelper = tmpDir + "gpuworker"
            let tmpLib = tmpDir + "gpuworker.metallib"
            try? FileManager.default.removeItem(atPath: tmpHelper)
            try? FileManager.default.removeItem(atPath: tmpLib)
            do {
                try FileManager.default.copyItem(atPath: helper, toPath: tmpHelper)
                try FileManager.default.copyItem(atPath: lib, toPath: tmpLib)
                _ = chmod(tmpHelper, 0o755)
                usedHelper = tmpHelper
                usedLib = tmpLib
                emit("using tmp helper \(tmpHelper)")
                rc = spawnHelper(usedHelper, shared: path, lib: usedLib, pid: &pid)
            } catch {
                emit("tmp copy failed: \(error)")
            }
        }

        if rc != 0 {
            emit("posix_spawn failed rc=\(rc); use the share-extension path")
        }

        if rc != 0 {
            emit("ERROR: posix_spawn rc=\(rc) errno=\(errno) (\(String(cString: strerror(errno))))")
            return
        }
        emit("spawned pid \(pid) using \(usedHelper)")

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

    // The only second-process path iOS allows a sandboxed host: a system
    // extension. The share sheet is the trigger; the user taps "GPU Canary".
    func runViaExtension() {
        guard !running else { return }
        running = true
        lines.removeAll()

        guard let path = appGroupFile() else {
            emit("ERROR: app group container unavailable (group entitlement not granted)")
            running = false
            return
        }
        unlink(path)
        guard let base = gpu_canary_map(path) else {
            emit("ERROR: mmap failed \(path)")
            running = false
            return
        }
        gpu_canary_reset(base)
        emit("shared \(path)")

        let lockPath = appGroupLockFile()
        let lockFd: Int32
        if let lp = lockPath {
            lockFd = lp.withCString { open($0, O_CREAT | O_RDWR, 0o644) }
        } else {
            lockFd = -1
        }
        emit("lock \(lockPath ?? "unavailable") fd=\(lockFd)")

        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            guard let scene = UIApplication.shared.connectedScenes
                    .compactMap({ $0 as? UIWindowScene }).first,
                  let root = scene.keyWindow?.rootViewController else {
                self.emit("ERROR: no presenter for share sheet")
                gpu_canary_unmap(base)
                self.running = false
                return
            }
            let vc = UIActivityViewController(activityItems: ["gpu"], applicationActivities: nil)
            vc.completionWithItemsHandler = { _, _, _, _ in
                self.emit("share sheet dismissed")
            }
            root.present(vc, animated: true)
        }

        work.async { [weak self] in
            guard let self else { return }
            let start = self.nowNs()
            var submitted = false
            while self.nowNs() - start < 30_000_000_000 {
                if gpu_canary_get(base, 5) != 0 { submitted = true; break }
                usleep(10_000)
            }
            self.emit("submitted=\(submitted ? 1 : 0) helper_ready=\(gpu_canary_get(base, 6)) pid=\(gpu_canary_get(base, 8))")
            if !submitted {
                self.emit("VERDICT: INVALID — extension never submitted (was GPU Canary tapped?)")
                if lockFd >= 0 { close(lockFd) }
                gpu_canary_unmap(base)
                DispatchQueue.main.async { self.running = false }
                return
            }

            // The extension holds an exclusive flock for its whole life. The
            // kernel drops it when the task exits, so taking the lock here is
            // proof the extension process is gone before `go` is written.
            var dead = false
            if lockFd >= 0 {
                let lockStart = self.nowNs()
                while self.nowNs() - lockStart < 10_000_000_000 {
                    if flock(lockFd, LOCK_EX | LOCK_NB) == 0 { dead = true; break }
                    usleep(5_000)
                }
                self.emit("lock released=\(dead ? 1 : 0) +\(self.ms(self.nowNs() - lockStart)) ms after submitted")
            }
            if dead {
                usleep(400_000) // task teardown / UAT context removal grace
            } else {
                self.emit("WARN: lock not observed; falling back to 0.8s")
                usleep(800_000)
            }

            let goNs = self.nowNs()
            gpu_canary_set(base, 1, 1)
            self.emit("go set")

            var marker = false
            while self.nowNs() - goNs < 10_000_000_000 {
                if gpu_canary_get(base, 2) != 0 { marker = true; break }
                if gpu_canary_get(base, 3) != 0 { break }
                usleep(2_000)
            }

            let started = gpu_canary_get(base, 0)
            let done = gpu_canary_get(base, 3)
            let timeout = gpu_canary_get(base, 4)
            let exitCode = gpu_canary_get(base, 7)

            self.emit("RESULT started=\(started) marker=\(marker ? 1 : 0) done=\(done) timeout=\(timeout) helper_exit=\(exitCode)")
            if marker {
                self.emit("VERDICT: RACE FIRED — GPU wrote through the dead extension task's context after go")
            } else if started == 0 {
                self.emit("VERDICT: INVALID — kernel never started (helper_exit=\(exitCode))")
            } else if timeout != 0 {
                self.emit("VERDICT: INCONCLUSIVE — kernel timed out before go")
            } else {
                self.emit("VERDICT: NO LATE WRITE — translation was gone or the driver quiesced the context")
            }
            if lockFd >= 0 { close(lockFd) }
            gpu_canary_unmap(base)
            DispatchQueue.main.async { self.running = false }
        }
    }

    private func appGroupLockFile() -> String? {
        guard let dir = FileManager.default.containerURL(
            forSecurityApplicationGroupIdentifier: "group.com.roooot.lara.AMZ9N7PASY") else {
            return nil
        }
        return dir.appendingPathComponent("gpu_canary.lock").path
    }

    private func appGroupFile() -> String? {
        guard let dir = FileManager.default.containerURL(
            forSecurityApplicationGroupIdentifier: "group.com.roooot.lara.AMZ9N7PASY") else {
            return nil
        }
        return dir.appendingPathComponent("gpu_canary.bin").path
    }
}
