#pragma once

#include <cstdint>
#include <cstddef>

//
// UploadRingWindow.h - the arithmetic of one frame's slice of the upload ring,
// with no D3D12 and no state in it.
//
// Why this is a separate, testable thing: the previous ring handed out memory
// from a monotonically advancing head and reclaimed space by moving a tail - but
// the only place that ever consulted free space was a wrap check that required
// *zero* live segments, which never happens in a triple-buffered loop. The ring
// therefore filled up after capacity / bytes-per-frame frames (25 frames of a
// 10 000-object scene in an 8 MiB ring, i.e. about a second at 60 fps), every
// later Allocate() failed, and the scene vanished while the window kept running.
//
// The model here has no such failure mode: the ring is split into kFramesInFlight
// equal windows, one per back buffer, and each frame allocates inside its own
// window only. Recycling is implicit and exact - a window is reused only when its
// own frame comes around again, which is the same guarantee the swap chain already
// gives for its back buffers. The window can never "run out of tail": it either
// holds the frame or the frame is bigger than capacity / kFramesInFlight, which is
// a configuration error worth reporting once, not a slow death after N frames.
//
// Everything below is constexpr and side-effect free, so Tools/UploadRingTest can
// run tens of thousands of frames through it on a machine without a GPU.
//

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration is fine, so this
    // header stays self-contained).
    using u32 = std::uint32_t;
    using u64 = std::uint64_t;

    namespace Rhi
    {
        struct UploadRingWindow
        {
            // Returned by Reserve() when the window cannot hold the request.
            static constexpr u64 kInvalidOffset = ~0ull;

            static constexpr u64 AlignUp(u64 value, u64 alignment) noexcept
            {
                return ((alignment <= 1ull) || ((value & (alignment - 1ull)) == 0ull))
                           ? value
                           : ((value + alignment - 1ull) & ~(alignment - 1ull));
            }

            // Bytes available to one frame, aligned down so every window starts on
            // an `alignment` boundary.
            static constexpr u64 WindowBytes(u64 capacityBytes, u32 frameCount, u64 alignment) noexcept
            {
                if ((frameCount == 0u) || (alignment == 0ull)) return 0ull;
                const u64 raw = capacityBytes / static_cast<u64>(frameCount);
                return (raw / alignment) * alignment;
            }

            // May this window be written now? `windowFenceValue` is the fence the frame
            // that last used it signalled (0 when nothing was ever tagged), and
            // `completedFenceValue` is what the GPU has retired. A window whose frame
            // is still in flight is the one thing this ring must never hand out: the
            // CPU would overwrite constants and instance arrays that a recorded command
            // list is about to read, and the GPU would then execute a frame built from
            // someone else's numbers.
            static constexpr bool NeedsWait(u64 windowFenceValue, u64 completedFenceValue) noexcept
            {
                return (windowFenceValue != 0ull) && (completedFenceValue < windowFenceValue);
            }

            // Offset inside the window for a new allocation of `sizeBytes`, or
            // kInvalidOffset when this frame no longer fits.
            static constexpr u64 Reserve(u64 windowBytes,
                                        u64 usedBytes,
                                        u64 sizeBytes,
                                        u64 alignment) noexcept
            {
                if ((windowBytes == 0ull) || (sizeBytes == 0ull)) return kInvalidOffset;
                if ((alignment == 0ull) || (alignment > windowBytes)) return kInvalidOffset;
                if (usedBytes > windowBytes) return kInvalidOffset;

                const u64 start = AlignUp(usedBytes, alignment);
                if ((start > windowBytes) || (sizeBytes > (windowBytes - start))) return kInvalidOffset;
                return start;
            }
        };
    }
}
