import SwiftUI

struct GPURaceView: View {
    @StateObject private var harness = GPURaceHarness()
    private let probeSteps: [(Int, String)] = [
        (1, "Probe S1: IPC"),
        (2, "Probe S2a: service ports"),
        (3, "Probe S2b: C2 objects"),
        (4, "Probe S2c: ASC/DART"),
        (5, "Probe S3: object follows"),
    ]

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

                ForEach(probeSteps, id: \.0) { step, title in
                    Button(harness.running ? "Running…" : title) {
                        harness.runAGXUATProbe(step: step)
                    }
                    .disabled(harness.running)
                }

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
                Text("B0: split shared pages. B1: anon target, 64 MB pool. B1.1: file target + 16 KB chunks. B1.2: anon + 16 KB chunks. B1.3: target read-back. B4: unretained command buffer. B5: retained gate, target via argument buffer; the client waits for started, then frees the target. A marker in a post-death chunk is the write-after-free result. AGXUAT probe: read-only SPTM/SmartIO steps — S1 IPC, S2a ports, S2b objects, S2c ASC/DART, S3 object follows; it never writes a PTE. Each run logs to a fresh /lara_probe_<ms>_s<N>.log.")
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
