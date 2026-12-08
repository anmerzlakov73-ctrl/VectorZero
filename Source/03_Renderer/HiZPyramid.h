#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

#include "02_RHI/BindlessHeap.h"

//
// HiZPyramid.h - the hierarchical depth pyramid the occlusion test reads.
//
// One R32_FLOAT texture with a full mip chain. Mip 0 is a max-reduction of the
// frame's depth buffer, and every further mip is the max of a 2x2 block of the one
// below it, so a single texel holds "the farthest surface anywhere in this square
// of the screen". That is the conservative answer an occlusion test needs: an
// object can be skipped only when its nearest point is farther than that number.
//
// Size: the base is rounded *up* to a power of two (2048x1024 for a 720p/1080p
// window), because a mip chain is only meaningful at power-of-two extents. The
// copy from the depth buffer therefore either shrinks or magnifies, and the mip-0
// pass walks the whole footprint it covers (up to kMaxFootprintTaps per axis) so a
// farther surface is never lost between taps. A client area more than four times
// wider than the base is refused at creation rather than silently under-sampled.
//
// Resource states, all of them explicit and owned by this class' callers:
//
//   * Initialize() creates the texture in COMMON (D3D12's "promoted" state).
//   * Build() requires the pyramid to be in UNORDERED_ACCESS and the depth buffer
//     in NON_PIXEL_SHADER_RESOURCE, and leaves the pyramid in UNORDERED_ACCESS.
//     The culling pass that consumes it right afterwards needs
//     NON_PIXEL_SHADER_RESOURCE, and SceneRenderer::RecordFrame owns that
//     transition pair (two whole-resource barriers per frame, nothing per mip).
//   * The whole chain is written and later sampled as one unit, which is what
//     makes the per-mip state problem disappear: no mip is ever read through an
//     SRV while another is written.
//
// Descriptors live in the renderer's bindless heap: one SRV over the whole chain
// (the culling shader indexes the mip through Texture2D::Load), one UAV per mip
// (the build writes one level per dispatch), and one SRV over the depth buffer
// that is rewritten when the swap chain reallocates it on a resize.
//
// Both entry points are cooked from Assets/Shaders/BuildHiZ.hlsl as cs_6_0.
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

    class HiZPyramid
    {
    public:
        // A power-of-two base whose aspect matches 720p and 1080p. Bigger buys
        // nothing: the culling test picks a mip by the object's on-screen size, so
        // the extra resolution is never sampled.
        static constexpr u32 kBaseWidth = 2048;
        static constexpr u32 kBaseHeight = 1024;

        // 2048x1024 -> 12 levels down to 1x1.
        static constexpr u32 kMaxMips = 12;

        // Matches [numthreads(8, 8, 1)] in BuildHiZ.hlsl.
        static constexpr u32 kThreadGroupSize = 8;

        // Matches the tap clamp in BuildHiZ.hlsl.
        static constexpr u32 kMaxFootprintTaps = 4;

        // SrcWidth, SrcHeight, DstWidth, DstHeight.
        static constexpr u32 kRootConstantCount = 4;

        static constexpr u32 kMaxErrorText = 768;

        // b0 of the build shaders (mirrored by HiZBuildConstants in BuildHiZ.hlsl).
        struct BuildConstants
        {
            u32 SrcWidth = 0;
            u32 SrcHeight = 0;
            u32 DstWidth = 0;
            u32 DstHeight = 0;
        };

        HiZPyramid() noexcept = default;
        ~HiZPyramid() noexcept { Shutdown(); }

        HiZPyramid(const HiZPyramid&) = delete;
        HiZPyramid& operator=(const HiZPyramid&) = delete;

        // `copyDepthShader` / `downsampleShader` are the two cooked blobs from
        // BuildHiZ.hlsl. The pyramid owns its own root signature (root constants
        // plus three one-descriptor tables) because it shares no binding with any
        // other pass.
        bool Initialize(ID3D12Device* device,
                        Rhi::BindlessHeap& bindless,
                        const void* copyDepthShader,
                        u32 copyDepthShaderSize,
                        const void* downsampleShader,
                        u32 downsampleShaderSize,
                        u32 baseWidth = kBaseWidth,
                        u32 baseHeight = kBaseHeight,
                        const wchar_t* debugName = nullptr) noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept
        {
            return (m_Texture != nullptr) && (m_RootSignature != nullptr) &&
                   (m_CopyPipeline != nullptr) && (m_DownsamplePipeline != nullptr) &&
                   (m_SrvSlot != Rhi::BindlessHeap::kInvalidSlot);
        }

        u32 BaseWidth() const noexcept { return m_BaseWidth; }
        u32 BaseHeight() const noexcept { return m_BaseHeight; }
        u32 MipCount() const noexcept { return m_MipCount; }

        // Extent of one mip level, as the shader computes it: the base shifted
        // right, never below one texel.
        u32 MipWidth(u32 mip) const noexcept;
        u32 MipHeight(u32 mip) const noexcept;

        ID3D12Resource* Resource() const noexcept { return m_Texture; }

        // Bindless SRV slot over the whole chain: what the culling pass samples.
        u32 SrvSlot() const noexcept { return m_SrvSlot; }

        // Points the mip-0 copy at `depth`, rewriting the descriptor when the swap
        // chain reallocated it (window resize). Returns false only when no slot is
        // available at all.
        bool PrepareDepthSource(ID3D12Resource* depth, u32 depthWidth, u32 depthHeight,
                                Rhi::BindlessHeap& bindless) noexcept;

        bool HasDepthSource() const noexcept { return m_DepthSrvSlot != Rhi::BindlessHeap::kInvalidSlot; }
        u32  DepthSrvSlot() const noexcept { return m_DepthSrvSlot; }
        u32  DepthWidth() const noexcept { return m_DepthWidth; }
        u32  DepthHeight() const noexcept { return m_DepthHeight; }

        // Records the whole chain: one dispatch for mip 0 (copy from the depth
        // SRV) and one per further mip (max of 2x2 taps of the level below).
        // Requires the pyramid in UNORDERED_ACCESS and the depth buffer in
        // NON_PIXEL_SHADER_RESOURCE; leaves the pyramid in UNORDERED_ACCESS.
        bool Build(ID3D12GraphicsCommandList* commandList, Rhi::BindlessHeap& bindless) noexcept;

        u32 DispatchCount() const noexcept { return (m_MipCount > 0u) ? m_MipCount : 0u; }

        // Gives every descriptor slot back to the heap that owns them. Called
        // before the heap shuts down; Shutdown() itself only forgets the numbers.
        void ReleaseDescriptors(Rhi::BindlessHeap& bindless) noexcept;

        // Which initialization call refused, and what it said.
        const char* LastErrorText() const noexcept { return m_LastError; }
        long LastResult() const noexcept { return m_LastResult; }

    private:
        bool CreateTexture(ID3D12Device* device, u32 baseWidth, u32 baseHeight) noexcept;
        bool CreateRootSignature(ID3D12Device* device, const wchar_t* debugName) noexcept;
        bool CreatePipelines(ID3D12Device* device,
                             const void* copyDepthShader, u32 copyDepthShaderSize,
                             const void* downsampleShader, u32 downsampleShaderSize) noexcept;

        ID3D12Device* m_Device = nullptr;               // borrowed

        ID3D12Resource* m_Texture = nullptr;
        ID3D12RootSignature* m_RootSignature = nullptr;
        ID3D12PipelineState* m_CopyPipeline = nullptr;         // BuildHiZ.hlsl: CopyDepth
        ID3D12PipelineState* m_DownsamplePipeline = nullptr;   // BuildHiZ.hlsl: DownsampleMip

        u32 m_BaseWidth = 0;
        u32 m_BaseHeight = 0;
        u32 m_MipCount = 0;

        u32 m_SrvSlot = Rhi::BindlessHeap::kInvalidSlot;
        u32 m_UavSlots[kMaxMips] = {};
        u32 m_DepthSrvSlot = Rhi::BindlessHeap::kInvalidSlot;

        ID3D12Resource* m_DepthSource = nullptr;        // borrowed, re-checked every frame
        u32 m_DepthWidth = 0;
        u32 m_DepthHeight = 0;

        long m_LastResult = 0;
        char m_LastError[kMaxErrorText] = {};
    };
}
