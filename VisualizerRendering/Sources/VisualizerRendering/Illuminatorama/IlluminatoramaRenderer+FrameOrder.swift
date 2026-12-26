import Metal

// QUEUED FRAMES TAKE TURNS ON THE GPU (Daydream DH-2034)
// ======================================================
//
// Two frames are kept in flight so the GPU never waits for the main thread. Metal also lets the second START while
// the first is still running, and that costs more than it hides: on 4000 Sunset's street at 4K, a frame takes 18.4 ms
// of GPU time alone (18.4 as well on a GPU kept busy between frames, so it is not the clock) and 22 ms per picture
// when two overlap. They share every target, so the second cannot get far; what it does run competes with the first.
//
// So the next frame is still encoded and queued early, and its first pass waits for the last frame's final one.
extension IlluminatoramaRenderer {

    /// On, a frame's GPU work begins only when the previous frame's has ended. Off (the default): Metal's own order.
    nonisolated(unsafe) public static var framesTakeTurns = false

    /// The last value a committed frame promised to signal, and the event it signals on.
    struct FrameOrder { var event: MTLSharedEvent?; var promised: UInt64 = 0 }

    /// First thing in a frame's command buffer.
    func awaitPreviousFrame(_ cb: MTLCommandBuffer) {
        guard Self.framesTakeTurns, let event = gbs.frameOrder.event, gbs.frameOrder.promised > 0 else { return }
        cb.encodeWaitForEvent(event, value: gbs.frameOrder.promised)
    }

    /// Last thing before a frame commits. The completion handler signals too: a frame the GPU aborted must not hold up
    /// every frame after it.
    func promiseFrameEnd(_ cb: MTLCommandBuffer) {
        guard Self.framesTakeTurns else { return }
        if gbs.frameOrder.event == nil { gbs.frameOrder.event = device.makeSharedEvent() }
        guard let event = gbs.frameOrder.event else { return }
        gbs.frameOrder.promised += 1
        let value = gbs.frameOrder.promised
        cb.encodeSignalEvent(event, value: value)
        cb.addCompletedHandler { _ in if event.signaledValue < value { event.signaledValue = value } }
    }
}
