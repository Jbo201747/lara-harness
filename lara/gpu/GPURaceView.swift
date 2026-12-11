import SwiftUI

struct GPURaceView: View {
    @StateObject private var harness = GPURaceHarness()

    var body: some View {
        List {
            Section {
                Button(harness.running ? "Running…" : "Run spawned canary") {
                    harness.run()
                }
                .disabled(harness.running)

                Button("GPU sanity (in-process)") {
                    harness.sanity()
                }
                .disabled(harness.running)
            } footer: {
                Text("The spawned canary kills its helper task while a Metal kernel is running, then writes `go` and looks for a late write. A `marker=1` after `go` is a surviving UAT translation.")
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
