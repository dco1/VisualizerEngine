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

// A FRAME IN SEVERAL COMMAND BUFFERS (Daydream DH-2125)
// =====================================================
extension IlluminatoramaRenderer {
    /// End the frame's command buffer here and carry on in a new one. Nothing is committed yet: `commitFrame` sends all
    /// the pieces in order once the whole frame is encoded, because passes further on still write buffers the GPU reads.
    /// No encoder may be open.
    func splitFrame(_ cb: inout MTLCommandBuffer) {
        guard let next = commandQueue.makeFaultNamedCommandBuffer() else { return }
        next.label = cb.label
        // One at a time: a later piece may hold a pass that needs nothing from this one, would start beside it and then
        // count as running until the whole frame is done. The handler signals too, for a piece the GPU aborted.
        if gbs.framePartOrder.event == nil { gbs.framePartOrder.event = device.makeSharedEvent() }
        if let event = gbs.framePartOrder.event {
            gbs.framePartOrder.promised += 1
            let value = gbs.framePartOrder.promised
            cb.encodeSignalEvent(event, value: value)
            cb.addCompletedHandler { _ in if event.signaledValue < value { event.signaledValue = value } }
            next.encodeWaitForEvent(event, value: value)
        }
        gbs.frameParts.append(cb)
        cb = next
    }

    /// GPU milliseconds of each command buffer of the last committed frame, in order (0 for one still running).
    public var lastFrameJobMilliseconds: [Double] {
        (gbs.lastFrameParts + [gbs.lastCommittedFrameCB].compactMap { $0 }).map { max(0, $0.gpuEndTime - $0.gpuStartTime) * 1000 }
    }

    /// Whether the GPU gave up on any piece of a finished frame. Pieces run in order, so they are done when `last` is.
    nonisolated static func frameFailed(_ last: MTLCommandBuffer, parts: [MTLCommandBuffer]) -> Bool {
        ([last] + parts).contains { $0.status == .error || $0.error != nil }
    }
}
