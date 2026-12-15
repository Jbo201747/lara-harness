import SwiftUI

struct GPURaceView: View {
    @StateObject private var harness = GPURaceHarness()

    var body: some View {
        List {
            Section {
                Button(harness.running ? "Running…" : "Run via share extension") {
                    harness.runViaExtension()
                }
                .disabled(harness.running)

                Button("Run spawned helper (usually exec-denied)") {
                    harness.run()
                }
                .disabled(harness.running)

                Button(harness.running ? "Running…" : "Probe (read-only)") {
                    harness.runAGXUATProbe(step: 5)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running…" : "Probe FW (focused)") {
                    harness.runAGXUATProbe(step: 6)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running…" : "DART PTE test (focused)") {
                    harness.runAGXUATProbe(step: 7)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running…" : "DART map walk (focused)") {
                    harness.runAGXUATProbe(step: 8)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running…" : "DART AP buffers (focused)") {
                    harness.runAGXUATProbe(step: 9)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running…" : "DMA retarget (Metal)") {
                    harness.runAGXUATProbe(step: 10)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running…" : "SmartIO user client") {
                    harness.runAGXUATProbe(step: 11)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running…" : "SIO DMA controller") {
                    harness.runAGXUATProbe(step: 12)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running." : "SPTM globals (G/ctx)") {
                    harness.runAGXUATProbe(step: 13)
                }
                .disabled(harness.running)

                Button(harness.running ? "Running." : "SPTM write test (RW)") {
                    harness.runAGXUATProbe(step: 14)
                }
                .disabled(harness.running)

                DisclosureGroup("Deprecated UAF tests") {
                    Button(harness.running ? "Running…" : "UAF B0: shared target") {
                        harness.runUAFShared()
                    }
                    .disabled(harness.running)

                    Button(harness.running ? "Running…" : "UAF B1: freed target") {
                        harness.runUAFFreed()
                    }
                    .disabled(harness.running)

                    Button(harness.running ? "Running…" : "UAF B1.1: file + chunks") {
                        harness.runUAFB11()
                    }
                    .disabled(harness.running)

                    Button(harness.running ? "Running…" : "UAF B1.2: anon + chunks") {
                        harness.runUAFB12()
                    }
                    .disabled(harness.running)

                    Button(harness.running ? "Running…" : "UAF B1.3: target read-back") {
                        harness.runUAFB13()
                    }
                    .disabled(harness.running)

                    Button(harness.running ? "Running…" : "UAF B4: unretained + munmap") {
                        harness.runUAFB4()
                    }
                    .disabled(harness.running)

                    Button(harness.running ? "Running…" : "UAF B5: arg-buffer target") {
                        harness.runUAFB5()
                    }
                    .disabled(harness.running)
                }

                Button("GPU sanity (in-process)") {
                    harness.sanity()
                }
                .disabled(harness.running)
            } footer: {
                Text("B0: split shared pages. B1: anon target, 64 MB pool. B1.1: file target + 16 KB chunks. B1.2: anon + 16 KB chunks. B1.3: target read-back. B4: unretained command buffer. B5: retained gate, target via argument buffer; the client waits for started, then frees the target. A marker in a post-death chunk is the write-after-free result. AGXUAT probe: one read-only pass (IPC, S2a ports, S2b objects, S2c ASC/DART, S3 follows) that also anchors RTBuddy+0x21e0; it never writes a PTE. Each run logs to a fresh /lara_probe_<ms>_s<N>.log.")
                    .font(.footnote)
            }

            Section {
                Button("Copy log") {
                    UIPasteboard.general.string = harness.lines.joined(separator: "\n")
                }
                .disabled(harness.lines.isEmpty)

                if harness.lines.isEmpty {
                    Text("No run yet.")
                        .foregroundColor(.secondary)
                } else {
                    ForEach(Array(harness.lines.enumerated()), id: \.offset) { _, line in
                        Text(line)
                            .font(.system(size: 11, design: .monospaced))
                            .textSelection(.enabled)
                    }
                }
            } header: {
                HeaderLabel(text: "Log", icon: "terminal")
            }
        }
        .navigationTitle("SPTM UAT race")
        .navigationBarTitleDisplayMode(.inline)
    }
}
