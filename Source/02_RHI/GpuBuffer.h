#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// GpuBuffer.h - a single GPU-resident buffer in the default heap.
//
// Scope is deliberately small: this is the storage the vertex-pulling path reads
// through a raw (ByteAddressBuffer) SRV, so it owns one resource plus the
// one-shot upload helper used at load time. Nothing here allocates from a
// sub-allocator yet - that belongs to a resource heap layer.
//
// UploadSync() is synchronous on purpose: it records a CopyBufferRegion into a
// throw-away command list, submits it on the queue and waits on a fence. Load
// time only, never per frame - per-frame uploads go through UploadRingBuffer.
//
// Header note: this is an RHI *resource* wrapper, so it works with the D3D12
// types directly and includes <d3d12.h>. <Windows.h> still stays out of every
// header in the tree; only the .cpp files include it.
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
        class GpuBuffer
        {
        public:
            GpuBuffer() noexcept = default;
            ~GpuBuffer() noexcept { Shutdown(); }

            GpuBuffer(const GpuBuffer&) = delete;
            GpuBuffer& operator=(const GpuBuffer&) = delete;

            // Default-heap buffer. `initialState` should already be the state the
            // buffer is read in (e.g. NON_PIXEL_SHADER_RESOURCE), so the draw path
            // needs no per-frame barrier.
            // `allowUnorderedAccess` sets D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.
            // D3D12 refuses to create *any* UAV (including a descriptor) for a
            // resource without that flag, and the refusal is a device removal rather
            // than an error code - so a compute-written buffer has to ask for it here.
            bool Initialize(ID3D12Device* device,
                            u64 sizeBytes,
                            D3D12_RESOURCE_STATES initialState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            const wchar_t* debugName = nullptr,
                            bool allowUnorderedAccess = false) noexcept;

            void Shutdown() noexcept;

            // Copies `sizeBytes` from `data` into the buffer and blocks until the
            // copy has completed on `queue`. Load time only.
            //
            // The buffer must have been created in D3D12_RESOURCE_STATE_COPY_DEST
            // (that is what Initialize() is for); after the copy a barrier moves it
            // to `finalState` so the first draw finds it in a shader-read state.
            // Which step of UploadSync() failed. The RHI has no logger of its own,
            // so it reports the step and the HRESULT and lets the caller trace them
            // - an upload that fails for an unknown reason is untraceable otherwise.
            enum class UploadStep : u32
            {
                None = 0,
                StagingResource,
                Map,
                CommandAllocator,
                CommandList,
                Close,
                Fence,
                Event,
                Signal,
                SetEventOnCompletion,
                Wait,          // the copy was submitted but the GPU never finished it
                Ok
            };

            UploadStep LastUploadStep() const noexcept { return m_LastUploadStep; }
            long       LastUploadResult() const noexcept { return m_LastUploadResult; }

            bool UploadSync(ID3D12Device* device,
                            ID3D12CommandQueue* queue,
                            const void* data,
                            u64 sizeBytes,
                            D3D12_RESOURCE_STATES finalState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) noexcept;

            bool IsValid() const noexcept { return m_Resource != nullptr; }
            ID3D12Resource* Resource() const noexcept { return m_Resource; }
            D3D12_GPU_VIRTUAL_ADDRESS GpuAddress() const noexcept { return m_GpuAddress; }
            u64 Size() const noexcept { return m_Size; }

        private:
            D3D12_RESOURCE_STATES m_InitialState = D3D12_RESOURCE_STATE_COMMON;
            UploadStep m_LastUploadStep = UploadStep::None;
            long       m_LastUploadResult = 0;

            ID3D12Resource*         m_Resource = nullptr;
            D3D12_GPU_VIRTUAL_ADDRESS m_GpuAddress = 0;
            u64                     m_Size = 0;
        };
    }
}
