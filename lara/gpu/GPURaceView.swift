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

                Button("GPU sanity (in-process)") {
                    harness.sanity()
                }
                .disabled(harness.running)
            } footer: {
                Text("Run via share extension: the proving canary. UAF B0: separate shared pages, validates the split. UAF B1: anon target, 64 MB pool. B1.1: host-controlled file target, unlinked, 16 KB chunks. B1.2: anonymous target + 16 KB chunks (no file cache); a miss here points at in-flight page retention. A marker in a post-death chunk is the write-after-free result.")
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
