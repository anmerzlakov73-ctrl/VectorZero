#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// UploadRingBuffer.h - one persistently mapped upload-heap ring for per-frame
// CPU -> GPU traffic (root constant blocks, dynamic vertices, staging copies).
//
// Lifetime model (kFramesInFlight segments, matching the swap chain's triple
// buffering):
//   * BeginFrame(completedFenceValue) rotates to the next segment and, when the
//     segment about to be reused has been consumed by the GPU, advances the tail
//     so its space becomes available again;
//   * Allocate() bumps the head inside the current segment, returning a CPU
//     pointer and the matching GPU virtual address;
//   * EndFrame(fenceValue) tags the current segment with the value the frame
//     signalled, so a later BeginFrame can tell whether the GPU is done with it.
//
// Wrapping is deliberately conservative: the ring only returns to offset 0 when
// no segment is live. A single frame larger than the ring therefore fails
// Allocate() (returns a null allocation) instead of silently overwriting data the
// GPU may still be reading - callers either resize the ring or shrink the frame.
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
            static constexpr u64 kDefaultCapacity = 4ull * 1024ull * 1024ull;   // 4 MiB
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
            u64  UsedBytes() const noexcept { return m_Head - m_Tail; }

            void BeginFrame(u64 completedFenceValue) noexcept;
            Allocation Allocate(u64 sizeBytes, u64 alignment = kDefaultAlignment) noexcept;
            void EndFrame(u64 fenceValueForCurrentFrame) noexcept;

        private:
            struct Segment
            {
                u64 Begin = 0;
                u64 End = 0;
                u64 FenceValue = 0;
                bool Live = false;
            };

            static u64 AlignUp(u64 value, u64 alignment) noexcept
            {
                return (value + alignment - 1ull) & ~(alignment - 1ull);
            }

            ID3D12Resource* m_Resource = nullptr;
            u8*             m_Mapped = nullptr;
            u64             m_Capacity = 0;
            u64             m_Head = 0;
            u64             m_Tail = 0;

            Segment m_Segments[kFramesInFlight] = {};
            u32     m_ActiveSegment = 0;
            u32     m_LiveSegments = 0;
        };
    }
}
