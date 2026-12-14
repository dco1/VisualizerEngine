import Metal

extension IlluminatoramaRenderer {
    /// Give up on the frame already committed: the ray-traced kernels return at once from here on, so
    /// `awaitCommittedFrame()` comes back without finishing them. The frame's picture is garbage — a
    /// host calls this only when it is about to discard it. The next render clears it.
    public func abortCommittedFrame() {
        guard let buffer = rts.rtInstUniformBuffer,
              let offset = MemoryLayout<RTInstUniforms>.offset(of: \RTInstUniforms.abortRequested) else { return }
        buffer.contents().storeBytes(of: 1, toByteOffset: offset, as: UInt32.self)
    }
}
