import Foundation
import Metal

/// Names the pass the GPU is stuck in. `VIZ_GPU_BREADCRUMBS=1`: every timed encoder signals a shared event before it
/// starts, and a watcher prints the last pass to have started when nothing has moved for 3 s. Off (the default)
/// it is one test of a constant per pass. A hung command buffer otherwise says only "Impacting Interactivity", ten
/// minutes later, for the whole frame.
final class IlluminatoramaGPUBreadcrumbs: @unchecked Sendable {
    static let on = getenv("VIZ_GPU_BREADCRUMBS") != nil
    private static let lock = NSLock()
    nonisolated(unsafe) private static var shared: IlluminatoramaGPUBreadcrumbs?

    private let event: MTLSharedEvent
    private var names: [String] = []

    /// Marks the start of `label` in `cb`. Passes encoded without the helpers fall under the label before them.
    static func mark(_ cb: MTLCommandBuffer, _ label: String) {
        guard on else { return }
        lock.lock(); defer { lock.unlock() }
        if shared == nil, let e = cb.device.makeSharedEvent() { shared = .init(event: e); shared?.watch() }
        guard let s = shared else { return }
        s.names.append(label)
        cb.encodeSignalEvent(s.event, value: UInt64(s.names.count))
    }

    private init(event: MTLSharedEvent) { self.event = event }

    private func watch() {
        Thread.detachNewThread { [self] in
            var last: UInt64 = 0, still = 0
            while true {
                Thread.sleep(forTimeInterval: 1)
                let v = event.signaledValue
                Self.lock.lock(); let n = names.count, name = v > 0 && v <= UInt64(n) ? names[Int(v) - 1] : "-"
                let next = Int(v) < n ? names[Int(v)] : "-"; Self.lock.unlock()
                still = v == last ? still + 1 : 0
                last = v
                if still > 0, still % 3 == 0 {
                    print("gpu-breadcrumbs: \(still) s without progress in '\(name)' (pass \(v) of \(n); next '\(next)')")
                    fflush(stdout)
                }
            }
        }
    }
}
