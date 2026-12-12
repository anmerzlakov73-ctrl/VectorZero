#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// RootSignature.h - the two binding models the draw path can use.
//
// Both models share the same two root parameters and differ only in how the
// vertex buffer is reached:
//
//   [0] D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, register b0 - small per-draw
//       values (bindless slot, vertex stride/count). Copied into the command list
//       while it is recorded, so they cost no GPU memory;
//   [1] D3D12_ROOT_PARAMETER_TYPE_CBV, register b1 - the matrices, which *are*
//       GPU memory: written into UploadRingBuffer every frame.
//
// BindingMode::DirectHeapIndexing (Shader Model 6.6, resource binding tier 3)
//   The shader reads ResourceDescriptorHeap[slot] and the root signature carries
//   D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED. There is no
//   descriptor table at all. D3D12 rejects the PSO if the flag is missing, and
//   older runtimes (or GPUs below tier 3) reject the flag itself.
//
// BindingMode::DescriptorTable (tier 2+, every D3D12 part in practice)
//   [2] D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE holding one unbounded SRV
//       range at t0/space0, declared with D3D12_DESCRIPTOR_RANGE_FLAG_
//       DESCRIPTORS_VOLATILE. The shader indexes an unbounded array
//       (ByteAddressBuffer g_Vertices[] : register(t0, space0)) with the same
//       slot number, so the CPU side and the DrawConstants block are identical.
//
// One optional parameter, for the one sampled texture in the tree - the world height
// field the terrain's vertex shader reads (Terrain.vs.hlsl):
//
//   [2] D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE holding exactly one SRV at
//       t1/space0, plus a static linear CLAMP sampler at s0. It sits at the same
//       index in both binding modes, so one draw call binds it without knowing which
//       mode is running. A signature with the height field does *not* also get the
//       unbounded t0 table: an unbounded range from t0 claims the rest of space 0, so
//       a range at t1 in the same space would overlap it, and a PSO built against such
//       a signature fails with E_INVALIDARG. The terrain never reads t0.
//       it - the table is *not* part of the unbounded t0 range, so the same terrain
//       shader works through it in either mode, and no shader in the tree needs
//       ResourceDescriptorHeap[] just to read one height map.
//
// The sampler is static on purpose. D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_
// INDEXED obliges every command list to have a sampler heap bound *before* the root
// signature, and nothing in the tree binds one; a static sampler lives in the root
// signature itself and needs no heap at all.
//
// Neither mode sets D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS or
// DENY_PIXEL_SHADER_ROOT_ACCESS: the vertex shader reads b0/b1, and denying root
// access on top of heap indexing produces a signature the validator refuses.
//
// Serialisation goes through D3D12SerializeVersionedRootSignature (1.1 first, so
// the volatile/unbounded range flags are expressible, then plain 1.0) because
// D3D12SerializeRootSignature with D3D_ROOT_SIGNATURE_VERSION_1 is what an older
// d3d12.dll refuses outright for the heap-indexing flags - which is exactly the
// "stage 52" failure this class used to report with no explanation.
//
// Any validator complaint is kept in LastErrorText() (the ID3DBlob the API
// returns) and the HRESULT in LastResult(), so the caller can trace the reason
// instead of guessing.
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

            // Longest validator message kept from the error blob.
            static constexpr u32 kMaxErrorText = 512;

            enum class BindingMode : u32
            {
                DirectHeapIndexing = 0,     // ResourceDescriptorHeap[] (SM 6.6, tier 3)
                DescriptorTable = 1         // unbounded SRV table at t0/space0 (tier 2+)
            };

            RootSignature() noexcept = default;
            ~RootSignature() noexcept { Shutdown(); }

            RootSignature(const RootSignature&) = delete;
            RootSignature& operator=(const RootSignature&) = delete;

            // `rootConstantCount` is a number of 32-bit values starting at b0.
            // `withRootConstantBuffer` adds the b1 root CBV used for per-frame
            // data that lives in GPU-visible memory (see UploadRingBuffer).
            bool Initialize(ID3D12Device* device,
                            BindingMode mode,
                            u32 rootConstantCount,
                            bool withRootConstantBuffer = true,
                            const wchar_t* debugName = nullptr) noexcept;

            // The same signature plus the sampled-height-field parameter described above:
            // [2] one SRV at t1/space0 and a static linear CLAMP sampler at s0. The
            // terrain is the only caller - its vertex shader samples the cooked height map
            // once per vertex, so it is also the only pass that needs a sampler at all.
            bool InitializeWithHeightmap(ID3D12Device* device,
                                         BindingMode mode,
                                         u32 rootConstantCount,
                                         bool withRootConstantBuffer = true,
                                         const wchar_t* debugName = nullptr) noexcept;

            void Shutdown() noexcept;

            // True when the last successful Initialize*() added the height-field parameter:
            // the caller has to bind a one-descriptor table at root index 2 before it draws.
            bool HasHeightmapTexture() const noexcept { return m_HasHeightmapTexture; }

            bool IsValid() const noexcept { return m_RootSignature != nullptr; }
            u32  RootConstantCount() const noexcept { return m_RootConstantCount; }
            BindingMode Mode() const noexcept { return m_Mode; }
            ID3D12RootSignature* Get() const noexcept { return m_RootSignature; }

            // Text of the ID3DBlob returned by the serialiser, NUL-terminated,
            // empty when the last call had nothing to say. Never allocates.
            const char* LastErrorText() const noexcept { return m_LastError; }
            long        LastResult() const noexcept { return m_LastResult; }

        private:
            bool Create(ID3D12Device* device,
                        BindingMode mode,
                        u32 rootConstantCount,
                        bool withRootConstantBuffer,
                        bool withHeightmapTexture,
                        const wchar_t* debugName) noexcept;

            ID3D12RootSignature* m_RootSignature = nullptr;
            u32                  m_RootConstantCount = 0;
            bool                 m_HasRootConstantBuffer = false;
            bool                 m_HasHeightmapTexture = false;
            BindingMode          m_Mode = BindingMode::DirectHeapIndexing;
            long                 m_LastResult = 0;
            char                 m_LastError[kMaxErrorText] = {};
        };
    }
}
