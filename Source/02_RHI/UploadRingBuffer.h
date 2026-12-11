#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

#include "02_RHI/UploadRingWindow.h"

//
// UploadRingBuffer.h - one persistently mapped upload-heap ring for per-frame
// CPU -> GPU traffic (root constant blocks, dynamic vertices, staging copies).
//
// Lifetime model (kFramesInFlight windows, matching the swap chain's triple
// buffering):
//   * the ring is split into kFramesInFlight equal windows, one per frame context.
//     The window index *is* the frame context index the caller is recording into -
//     RhiSwapChain::CurrentFrameIndex(), the same index that selects the command
//     allocator, the back buffer and the fence value the GPU signals for that frame.
//     It is not a counter of the ring's own: a ring that rotates on its own can drift
//     from the swap chain (one refused present is enough) and then hands out a window
//     whose frame is still in flight, and every frame after that writes over memory a
//     live command list is reading. That drift is invisible at 60 Hz with vsync and
//     immediate at 500 fps without it;
//   * BeginFrame(frameSlot, completedFenceValue, waiter) selects that window, and if
//     its own fence has not been retired yet it *blocks* on the waiter until it is -
//     or refuses the frame when the wait fails. A flag that says "this was in flight"
//     is a log line, not a guarantee;
//   * Allocate() bumps inside the current window only, returning a CPU pointer and
//     the matching GPU virtual address;
//   * EndFrame(fenceValue) tags the window with the value this frame signalled.
//
// A frame that does not fit its window fails Allocate() immediately and sets
// FrameOverflowed(): the frame is bigger than capacity / kFramesInFlight, which is
// a configuration error to report, not a slow leak. Nothing is ever overwritten
// while the GPU may still be reading it - see UploadRingWindow.h for why the old
// head/tail model was replaced.
//

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration is fine, so this
    // header stays self-contained).
    using i8  = std::int8_t;
    using u8  = std::uint8_t;
    using i16 = std::int16_t;
    using u16 = std::uint16_t;
    using i32 = std::int32_t;
    using u32 = std::uint32_t;
    using i64 = std::int64_t;
    using u64 = std::uint64_t;
    using f32 = float;
    using f64 = double;
    using usize = std::size_t;

    namespace Rhi
    {
        class UploadRingBuffer
        {
        public:
            static constexpr u32 kFramesInFlight = 3;
            static constexpr u64 kDefaultCapacity = 8ull * 1024ull * 1024ull;   // 8 MiB => ~2.6 MiB per frame
            static constexpr u64 kDefaultAlignment = 256;                       // D3D12 CB alignment

            // CPU pointer + GPU address of one allocation.
            struct Allocation
            {
                void*                  Cpu = nullptr;
                D3D12_GPU_VIRTUAL_ADDRESS Gpu = 0;
                u64                    Size = 0;
                // Offset of the allocation inside the ring resource. A shader
                // resource view cannot carry a GPU address, so a descriptor that
                // points at this segment is built from (Resource(), Offset, Size).
                u64                    Offset = 0;

                bool IsValid() const noexcept { return Cpu != nullptr; }
            };

            UploadRingBuffer() noexcept = default;
            ~UploadRingBuffer() noexcept { Shutdown(); }

            UploadRingBuffer(const UploadRingBuffer&) = delete;
            UploadRingBuffer& operator=(const UploadRingBuffer&) = delete;

            bool Initialize(ID3D12Device* device, u64 capacityBytes = kDefaultCapacity, const wchar_t* debugName = nullptr) noexcept;
            void Shutdown() noexcept;

            bool IsValid() const noexcept { return m_Mapped != nullptr; }
            u64  Capacity() const noexcept { return m_Capacity; }

            // The upload resource itself, so a caller can create a descriptor for a
            // segment of it (see Allocation::Offset).
            ID3D12Resource* Resource() const noexcept { return m_Resource; }
            // Bytes the current frame has bumped inside its window.
            u64  UsedBytes() const noexcept { return m_SlotUsed; }

            // Blocks until `fenceValue` is complete. Returns false when it cannot be
            // proven complete (timeout, dead device, no fence at all).
            using FenceWaiter = bool (*)(void* context, u64 fenceValue);

            // Points the ring at the window belonging to `frameSlot` and guarantees it
            // is free before returning true. `completedFenceValue` is a fast path
            // (already retired -> no waiter call); the waiter is what makes the
            // guarantee, and it is called at most once.
            //
            // False means "do not write this frame": either the wait failed or the
            // window is in flight and no waiter was supplied. The caller must then bail
            // out with a diagnostic instead of recording traffic into it.
            bool BeginFrame(u32 frameSlot,
                            u64 completedFenceValue,
                            FenceWaiter waiter = nullptr,
                            void* waiterContext = nullptr) noexcept;
            Allocation Allocate(u64 sizeBytes, u64 alignment = kDefaultAlignment) noexcept;
            void EndFrame(u64 fenceValueForCurrentFrame) noexcept;

            // ---- diagnostics ---------------------------------------------------
            // Bytes one frame may use. A frame that needs more than this can never
            // be recorded, so the renderer checks the number at startup instead of
            // discovering it one second later.
            u64 FrameWindowBytes() const noexcept { return m_WindowBytes; }
            u64 FrameUsedBytes() const noexcept { return m_SlotUsed; }
            bool FrameOverflowed() const noexcept { return m_FrameOverflowed; }

            // Windows that had to be waited for before they could be written: the CPU
            // reached this window while the GPU was still reading it, and BeginFrame
            // blocked instead of writing over it. Expected and healthy in a run without
            // vsync - it is the number that says the guarantee engaged rather than that
            // the frames happened to be spread out - and zero in a vsync-locked one.
            u32 WindowWaits() const noexcept { return m_WindowWaits; }

            // Frames BeginFrame() refused because the window could not be proven free.
            // Never anything but zero in a healthy run: it is the difference between
            // "we waited" and "we wrote anyway", and the second one is the bug.
            u32 WindowRejects() const noexcept { return m_WindowRejects; }
            u32 ActiveWindow() const noexcept { return m_ActiveWindow; }
            // Fence the active window's previous frame signalled (0 = never used).
            u64 ActiveWindowFenceValue() const noexcept
            {
                return m_Windows[m_ActiveWindow % kFramesInFlight].FenceValue;
            }

        private:
            struct Window
            {
                // Fence value the frame that last used this window signalled through
                // EndFrame(). 0 means "nothing was ever submitted from here", which is
                // the one case in which there is nothing to wait for - a window that has
                // no work queued cannot have the CPU and the GPU racing over it.
                u64 FenceValue = 0;
            };

            ID3D12Resource* m_Resource = nullptr;
            u8*             m_Mapped = nullptr;
            u64             m_Capacity = 0;
            u64             m_WindowBytes = 0;      // capacity / kFramesInFlight, aligned
            u64             m_SlotBase = 0;         // m_ActiveWindow * m_WindowBytes
            u64             m_SlotUsed = 0;         // bytes bumped inside the window
            bool            m_FrameOverflowed = false;
            u32             m_WindowWaits = 0;
            u32             m_WindowRejects = 0;

            Window m_Windows[kFramesInFlight] = {};
            u32    m_ActiveWindow = 0;
        };
    }
}
