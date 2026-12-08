#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// RootSignature.h - minimal root signature: 32-bit root constants only.
//
// This milestone needs no descriptor tables at all: the vertex data is reached
// through ResourceDescriptorHeap[] (bindless, Shader Model 6.6), so the whole
// binding model is two root parameters:
//
//   [0] D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, register b0 - small per-draw
//       values (bindless slot, vertex stride/count). These are copied into the
//       command list while it is recorded, so they cost no GPU memory;
//   [1] D3D12_ROOT_PARAMETER_TYPE_CBV, register b1 - the matrices, which *are*
//       GPU memory: they are written into UploadRingBuffer every frame and the
//       root parameter stores a GPU virtual address (must be 256-byte aligned).
//
// Both are D3D12_SHADER_VISIBILITY_ALL. No static samplers, no flags - vertex
// pulling uses no input assembler layout, so
// D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT is not needed.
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
        class RootSignature
        {
        public:
            // D3D12 allows at most 64 DWORDs of root constants per root parameter.
            static constexpr u32 kMaxRootConstants = 64;

            RootSignature() noexcept = default;
            ~RootSignature() noexcept { Shutdown(); }

            RootSignature(const RootSignature&) = delete;
            RootSignature& operator=(const RootSignature&) = delete;

            // `rootConstantCount` is a number of 32-bit values starting at b0.
            // `withRootConstantBuffer` adds the b1 root CBV used for per-frame
            // data that lives in GPU-visible memory (see UploadRingBuffer).
            bool Initialize(ID3D12Device* device,
                            u32 rootConstantCount,
                            bool withRootConstantBuffer = true,
                            const wchar_t* debugName = nullptr) noexcept;
            void Shutdown() noexcept;

            bool IsValid() const noexcept { return m_RootSignature != nullptr; }
            u32  RootConstantCount() const noexcept { return m_RootConstantCount; }
            ID3D12RootSignature* Get() const noexcept { return m_RootSignature; }

        private:
            ID3D12RootSignature* m_RootSignature = nullptr;
            u32                  m_RootConstantCount = 0;
            bool                 m_HasRootConstantBuffer = false;
        };
    }
}
