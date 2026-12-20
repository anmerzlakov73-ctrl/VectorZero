#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// BindlessHeap.h - one shader-visible descriptor heap, indexed from HLSL.
//
// With Shader Model 6.6 the descriptor heap itself is the binding mechanism:
// a shader reads `ResourceDescriptorHeap[index]`, so the engine no longer has to
// rebuild root signatures or descriptor tables when the set of resources
// changes. This class owns that heap and hands out dense indices:
//
//     u32 slot = bindless.CreateRawBufferSrv(vertexBuffer);
//     ... pass `slot` to the shader through a 32-bit root constant ...
//     bindless.Release(slot);            // slot is reusable again
//
// Slot bookkeeping is a bitmap (no STL, no allocation, O(words) first-fit scan),
// which keeps the object a fixed ~600 bytes and makes allocation deterministic.
//
// Bound to the pipeline with Bind(): it must be called after every
// SetPipelineState/Reset, because the heap binding is part of the command list
// state, not of the root signature.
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
        class GpuBuffer;

        class BindlessHeap
        {
        public:
            // Hard ceiling: one word of bitmap per 64 slots, 64 words = 4 KiB of
            // bitmap at the maximum. 4096 shader-visible descriptors is far more
            // than this milestone needs and still fits the 1M-descriptor tier.
            static constexpr u32 kMaxCapacity = 4096;
            static constexpr u32 kInvalidSlot = 0xFFFFFFFFu;

            BindlessHeap() noexcept = default;
            ~BindlessHeap() noexcept { Shutdown(); }

            BindlessHeap(const BindlessHeap&) = delete;
            BindlessHeap& operator=(const BindlessHeap&) = delete;

            // Creates a shader-visible heap with D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.
            bool Initialize(ID3D12Device* device, u32 capacity = 256, const wchar_t* debugName = nullptr) noexcept;
            void Shutdown() noexcept;

            bool IsValid() const noexcept { return m_Heap != nullptr; }
            u32  Capacity() const noexcept { return m_Capacity; }
            u32  AllocatedCount() const noexcept { return m_Allocated; }

            // Whole-buffer raw SRV (ByteAddressBuffer): R32_TYPELESS + RAW flag.
            // Returns the heap index, or kInvalidSlot when the buffer is unusable
            // or the heap is full.
            u32 CreateRawBufferSrv(const GpuBuffer& buffer) noexcept;

            // Raw SRV over a *range* of a resource: what a per-frame ring
            // allocation needs, since the data the shader must read lives at an
            // offset inside one big upload buffer. `byteOffset` must be a multiple
            // of 4 (the view is expressed in DWORDs, because a buffer SRV cannot
            // start part way into an element).
            u32 CreateRawBufferSrv(ID3D12Resource* resource, u64 byteOffset, u64 sizeBytes) noexcept;

            // Whole-buffer UAV (RWByteAddressBuffer): what ClearUnorderedAccessViewUint
            // needs, and what a compute pass would bind through the heap. The same
            // resource can own both an SRV and a UAV slot.
            u32 CreateRawBufferUav(const GpuBuffer& buffer) noexcept;

            // Texture views. The hierarchical depth pyramid needs three shapes of
            // descriptor: one SRV over a whole mip chain (the culling pass samples
            // any level through Texture2D::Load), one UAV per mip (the build writes
            // them one level at a time), and an SRV over the depth buffer for the
            // mip-0 copy. A texture cannot be reached through a root descriptor, so
            // these slots are the only way a compute pass can see one.
            u32 CreateTextureSrv(ID3D12Resource* resource, DXGI_FORMAT format,
                                 u32 mostDetailedMip, u32 mipLevels) noexcept;
            // SRV over a TEXTURE2D ARRAY - the terrain's four BC1 albedo layers live in
            // one resource, so the shader reaches all four through one descriptor
            // (D3D12_SRV_DIMENSION_TEXTURE2DARRAY, FirstArraySlice 0, ArraySize
            // arraySize). Same contract as CreateTextureSrv: explicit mip range, kInvalidSlot
            // when the view does not fit the resource.
            u32 CreateTextureArraySrv(ID3D12Resource* resource, DXGI_FORMAT format,
                                      u32 arraySize, u32 mostDetailedMip,
                                      u32 mipLevels) noexcept;
            u32 CreateTextureUav(ID3D12Resource* resource, DXGI_FORMAT format, u32 mipSlice) noexcept;

            // ---- the CPU-only heap a clear needs -------------------------------
            //
            // ClearUnorderedAccessViewUint takes the view twice: once as a GPU handle
            // from the shader-visible heap (which has to be bound on the command list)
            // and once as a CPU handle. That CPU handle may *not* come from the
            // shader-visible heap: a shader-visible heap is write-only for the CPU, and
            // the runtime reads this descriptor while recording, which the debug layer
            // reports as
            //     EXECUTION ERROR #646: INVALID_DESCRIPTOR_HANDLE
            // and drivers are free to do something worse. This companion heap is a
            // plain D3D12_DESCRIPTOR_HEAP_FLAG_NONE CBV/SRV/UAV heap - just big enough
            // for the handful of views a clear needs - and nothing but the CPU ever
            // looks at it.
            static constexpr u32 kMaxClearViews = 8;
            static constexpr u32 kInvalidClearView = 0xFFFFFFFFu;

            u32 CreateClearUav(ID3D12Resource* resource, u64 sizeBytes) noexcept;
            D3D12_CPU_DESCRIPTOR_HANDLE ClearCpuHandle(u32 clearIndex) const noexcept;

            // Rewrites an existing SRV slot in place: the depth buffer is recreated
            // when the client area changes, and the slot number must stay valid.
            void UpdateTextureSrv(u32 slot, ID3D12Resource* resource, DXGI_FORMAT format) noexcept;

            // Handles of an existing slot. A clear needs one of each: the GPU handle
            // identifies the view inside a shader-visible heap, the CPU handle is
            // where the view itself lives.
            D3D12_CPU_DESCRIPTOR_HANDLE CpuHandleFor(u32 slot) const noexcept { return CpuHandle(slot); }
            D3D12_GPU_DESCRIPTOR_HANDLE GpuHandleFor(u32 slot) const noexcept
            {
                return (m_Heap != nullptr) ? GpuHandle(slot) : D3D12_GPU_DESCRIPTOR_HANDLE{ 0 };
            }

            // Re-points an existing slot at a new range: one descriptor write, no
            // allocation, no heap walk. This is how the object array is rebound
            // every frame; it costs a couple of nanoseconds and keeps the slot
            // number the shaders already have.
            void UpdateRawBufferSrv(u32 slot, ID3D12Resource* resource, u64 byteOffset, u64 sizeBytes) noexcept;

            // Frees a slot. Safe to call with kInvalidSlot (no-op).
            void Release(u32 slot) noexcept;

            // SetDescriptorHeaps with this heap. Must run after the command list
            // was reset or a new PSO was set.
            void Bind(ID3D12GraphicsCommandList* commandList) const noexcept;

            // GPU handle of slot 0: the base of the heap, which is what a root
            // descriptor table spanning the whole heap is bound with (the classic
            // bindless layout, see RootSignature::BindingMode::DescriptorTable).
            D3D12_GPU_DESCRIPTOR_HANDLE TableStart() const noexcept;

            ID3D12DescriptorHeap* Heap() const noexcept { return m_Heap; }
            u32 DescriptorSize() const noexcept { return m_DescriptorSize; }

        private:
            static constexpr u32 kWordCount = kMaxCapacity / 64u;

            u32 FindFreeSlot() const noexcept;

            void WriteRawSrv(u32 slot, ID3D12Resource* resource, u64 byteOffset, u64 sizeBytes) noexcept;
            D3D12_CPU_DESCRIPTOR_HANDLE CpuHandle(u32 slot) const noexcept;
            D3D12_GPU_DESCRIPTOR_HANDLE GpuHandle(u32 slot) const noexcept;

            ID3D12Device*         m_Device = nullptr;      // borrowed
            ID3D12DescriptorHeap* m_Heap = nullptr;
            u32                   m_Capacity = 0;
            u32                   m_DescriptorSize = 0;
            u32                   m_Allocated = 0;

            // CPU-only companion heap (see CreateClearUav).
            ID3D12DescriptorHeap* m_ClearHeap = nullptr;
            u32                   m_ClearDescriptorSize = 0;
            u32                   m_ClearViews = 0;

            // One bit per slot: 1 = occupied.
            u64 m_Occupied[kWordCount] = {};
        };
    }
}
