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
//   * the ring is split into kFramesInFlight equal windows, one per back buffer;
//   * BeginFrame(completedFenceValue) rotates to the next window, resets its bump
//     pointer and records whether the previous user of that window has been
//     consumed by the GPU (it is the same window the same back buffer's frame
//     used, so the swap chain's own fence already covers it);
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

            void BeginFrame(u64 completedFenceValue) noexcept;
            Allocation Allocate(u64 sizeBytes, u64 alignment = kDefaultAlignment) noexcept;
            void EndFrame(u64 fenceValueForCurrentFrame) noexcept;

            // ---- diagnostics ---------------------------------------------------
            // Bytes one frame may use. A frame that needs more than this can never
            // be recorded, so the renderer checks the number at startup instead of
            // discovering it one second later.
            u64 FrameWindowBytes() const noexcept { return m_WindowBytes; }
            u64 FrameUsedBytes() const noexcept { return m_SlotUsed; }
            bool FrameOverflowed() const noexcept { return m_FrameOverflowed; }

            // True when BeginFrame reused a window whose frame the GPU had not
            // finished yet: the caller's fencing is wrong and the CPU is about to
            // overwrite memory still in flight.
            bool ReusedWindowInFlight() const noexcept { return m_ReusedInFlight; }

        private:
            struct Window
            {
                u64  FenceValue = 0;    // fence value of the frame that used it last
                bool Live = false;
            };

            ID3D12Resource* m_Resource = nullptr;
            u8*             m_Mapped = nullptr;
            u64             m_Capacity = 0;
            u64             m_WindowBytes = 0;      // capacity / kFramesInFlight, aligned
            u64             m_SlotBase = 0;         // m_ActiveWindow * m_WindowBytes
            u64             m_SlotUsed = 0;         // bytes bumped inside the window
            bool            m_FrameOverflowed = false;
            bool            m_ReusedInFlight = false;

            Window m_Windows[kFramesInFlight] = {};
            u32    m_ActiveWindow = 0;
        };
    }
}
