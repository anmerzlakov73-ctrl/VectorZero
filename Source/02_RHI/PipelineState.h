#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// PipelineState.h - graphics PSO for the vertex-pulling pipeline.
//
// Two things make this pipeline unusual, and both are deliberate:
//   * no InputLayout at all: the vertex shader pulls its own data out of a
//     ByteAddressBuffer indexed by SV_VertexID, so the input assembler has no
//     vertex buffers to describe;
//   * no descriptor tables: resources arrive through the bindless heap
//     (ResourceDescriptorHeap[]), per-draw values through root constants, so the
//     PSO only needs the root signature pointer.
//
// The bytecode arrives from the caller: it is DXIL compiled offline by
// Source/05_AssetCooker (see Assets/Shaders/*.hlsl) and read from
// Assets/Cooked/Shaders at startup, so this layer never sees HLSL and never needs
// a shader compiler at run time. Shader Model 6.6 is required by the
// ResourceDescriptorHeap variant; the unbounded-table variant needs 6.0.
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
        struct PipelineDesc
        {
            const void* VertexShaderBytecode = nullptr;
            u32         VertexShaderSize = 0;
            const void* PixelShaderBytecode = nullptr;
            u32         PixelShaderSize = 0;

            DXGI_FORMAT RenderTargetFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
            DXGI_FORMAT DepthStencilFormat = DXGI_FORMAT_D32_FLOAT;   // UNKNOWN = no depth
            D3D12_CULL_MODE CullMode = D3D12_CULL_MODE_BACK;

            // D3D12 convention (and the engine's): FALSE means a triangle is
            // front-facing when its vertices run clockwise as seen by the viewer.
            // This engine is left-handed, so "outward normal by the right-hand
            // rule" and "clockwise from outside" are the same thing - geometry that
            // follows that rule survives D3D12_CULL_MODE_BACK, and geometry that
            // does not disappears instead of showing its inside.
            bool FrontCounterClockwise = false;
            D3D12_COMPARISON_FUNC DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;

            bool DepthEnable = true;
            bool Wireframe = false;
        };

        class PipelineState
        {
        public:
            PipelineState() noexcept = default;
            ~PipelineState() noexcept { Shutdown(); }

            PipelineState(const PipelineState&) = delete;
            PipelineState& operator=(const PipelineState&) = delete;

            // `rootSignature` is borrowed and must outlive this object.
            bool Initialize(ID3D12Device* device, ID3D12RootSignature* rootSignature,
                            const PipelineDesc& desc, const wchar_t* debugName = nullptr) noexcept;
            void Shutdown() noexcept;

            bool IsValid() const noexcept { return m_PipelineState != nullptr; }
            ID3D12PipelineState* Get() const noexcept { return m_PipelineState; }

            // HRESULT of the last CreateGraphicsPipelineState call (S_OK on success).
            long LastResult() const noexcept { return m_LastResult; }

        private:
            ID3D12PipelineState* m_PipelineState = nullptr;
            long                 m_LastResult = 0;
        };
    }
}
