#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

#include "02_RHI/PipelineState.h"
#include "02_RHI/RootSignature.h"
#include "03_Renderer/ShaderCache.h"

//
// TerrainPass.h - the terrain MVP: one static patch, one flat colour, two PSOs.
//
// What it is: a regular 256 m x 256 m grid of 2 m quads (128 x 128) centred on the
// world origin, displaced by an analytic wave of a couple of metres, drawn in a
// single flat colour - and the same geometry drawn as a wireframe when the user
// presses 'G'. Nothing else: no texture, no lighting, no LOD, no collision, no
// streaming. It is a prototype of the *pass*, and its value is that it exercises
// the draw path with the smallest possible number of moving parts.
//
// Why it is worth having:
//   * it is procedural - the vertex shader enumerates the grid from SV_VertexID
//     (see Terrain.vs.hlsl), so it needs no vertex buffer, no index buffer, no
//     input layout and no bindless slot. When the terrain draws, the root
//     signature, the constant layout, the winding and the camera-relative
//     convention are all proven at once;
//   * it is camera-relative like every other pass: the shader subtracts the camera
//     position before the projection, and the CPU hands it the same
//     ViewProjection (eye at the origin) the mesh pass uses. A patch built any
//     other way would jitter against the cubes as the camera moves away from the
//     origin, which is the bug camera-relative rendering exists to prevent;
//   * it costs no barrier: the pass touches no UAV and no copy destination, only
//     the depth buffer and the render target the mesh draws already left in the
//     right states. That is the whole state contract, and it is why Record() can
//     be called after the mesh draws without touching BarrierBatch.
//
// Binding model: b0 root constants (the grid, so the shader places exactly the
// cells the CPU counted) and b1 root CBV (the matrices, ring-allocated per frame
// by the caller). No descriptor table, no root SRV: the same root signature works
// in both binding modes, which is what makes one blob pair enough for the direct
// heap path and the portable table path alike.
//
// Winding, checked at compile time: the six vertices of a quad are submitted as
// A C B | B C D with A = (0,0), B = (1,0), C = (0,1), D = (1,1) in grid space.
// Both triangles' right-hand-rule normals point +Y, i.e. up, toward a viewer above
// the ground - which is the front face for D3D12_CULL_MODE_BACK with
// FrontCounterClockwise = FALSE (the same rule 01_Core/Geometry/UnitCube.h proves
// for the cube). TerrainWindingFacesUp() below recomputes it from the corner
// offsets, so the table and the static_assert cannot drift apart.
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

    class TerrainPass
    {
    public:
        // ---- the grid ---------------------------------------------------------
        //
        // 128 quads of 2 m along each axis: 256 m across, centred on the origin -
        // [-128, +128] on both X and Z, which is where the demo camera starts
        // looking. The numbers are in the root constants as well, so the shader
        // never spells them out on its own.
        static constexpr u32 kQuadsPerSide = 128;
        static constexpr f32 kMetresPerQuad = 2.0f;
        static constexpr f32 kHalfExtent = (static_cast<f32>(kQuadsPerSide) * kMetresPerQuad) * 0.5f;

        static constexpr u32 kVerticesPerSide = kQuadsPerSide + 1u;
        static constexpr u32 kVerticesPerQuad = 6u;         // two triangles, no index buffer

        // What the draw submits. 98 304 vertices for the whole patch: the four grid
        // corners are shared by the quads around them, and a non-indexed draw has to
        // submit each of them again. Cheap enough that an index buffer would only add
        // a resource to get wrong.
        static constexpr u32 kVertexCount = kQuadsPerSide * kQuadsPerSide * kVerticesPerQuad;

        // b0: four 32-bit values of grid description, mirrored by TerrainConstants in
        // Terrain.vs.hlsl.
        static constexpr u32 kRootConstantCount = 8u;

        struct DrawConstants
        {
            u32 QuadsPerSide = kQuadsPerSide;
            u32 VertexCount = kVertexCount;
            u32 FillMode = 0u;                  // 0 solid, 1 wireframe
            f32 StepMetres = kMetresPerQuad;
            f32 HalfExtent = kHalfExtent;
            u32 Reserved0 = 0u;
            u32 Reserved1 = 0u;
            u32 Reserved2 = 0u;
        };

        static_assert(sizeof(DrawConstants) == (kRootConstantCount * 4u),
                      "DrawConstants must stay one 32-bit value per root constant");

        // b1: written into the upload ring by the caller every frame.
        struct FrameConstants
        {
            f32 ViewProjection[16];     // camera at the origin (RenderCamera::ViewProjection)
            f32 CameraPosition[4];      // absolute world position, w = 1
            f32 BaseColor[4];           // the one colour the patch is drawn in
            f32 WaveParams[4];          // amplitude, frequency x, frequency z, diagonal
        };

        static_assert(sizeof(FrameConstants) == (64u + 16u + 16u + 16u),
                      "FrameConstants must match TerrainFrame in Terrain.vs.hlsl");

        // The patch's colour: matte olive, dark enough that the cube palette still
        // reads against it and bright enough to be obvious against the clear colour.
        static constexpr f32 kBaseColor[3] = { 0.30f, 0.34f, 0.21f };

        // Gentle hills over a 256 m patch. The wave lengths are ~110-150 m, i.e. far
        // longer than the 2 m step, so the grid samples a shape rather than a moire
        // pattern; the amplitude is big enough to read as relief from the demo camera
        // (110 m up, 900 m back) and small enough that no hill reaches eye level.
        static constexpr f32 kAmplitude = 5.0f;
        static constexpr f32 kFrequencyX = 0.055f;      // 2*pi/0.055 ~ 114 m
        static constexpr f32 kFrequencyZ = 0.043f;      // 2*pi/0.043 ~ 146 m
        static constexpr f32 kDiagonalAmplitude = 1.2f;

        TerrainPass() noexcept = default;
        ~TerrainPass() noexcept { Shutdown(); }

        TerrainPass(const TerrainPass&) = delete;
        TerrainPass& operator=(const TerrainPass&) = delete;

        // Builds the root signature and *both* pipeline states. Both are created here
        // rather than lazily on the first 'G': a PSO that is only ever built when a
        // key is pressed is a PSO the CI never validates, and the debug layer would
        // only see it on a machine with a human at the keyboard.
        bool Initialize(ID3D12Device* device,
                        const ShaderCache& shaders,
                        Rhi::RootSignature::BindingMode mode,
                        DXGI_FORMAT renderTargetFormat,
                        DXGI_FORMAT depthStencilFormat,
                        const wchar_t* debugName = L"VectorZero Terrain") noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept
        {
            return m_RootSignature.IsValid() && m_Solid.IsValid() && m_Wireframe.IsValid();
        }

        // 'G'. Solid <-> wireframe, i.e. which of the two PSOs the next frame uses.
        bool ToggleWireframe() noexcept { m_WireframeEnabled = !m_WireframeEnabled; return m_WireframeEnabled; }
        void SetWireframe(bool wireframe) noexcept { m_WireframeEnabled = wireframe; }
        bool Wireframe() const noexcept { return m_WireframeEnabled; }

        void SetEnabled(bool enabled) noexcept { m_Enabled = enabled; }
        bool Enabled() const noexcept { return m_Enabled; }

        u32 VertexCount() const noexcept { return kVertexCount; }

        // Fills a caller-provided ring allocation with one frame's b1 block. Static
        // because the memory is the caller's: the ring belongs to SceneRenderer, and
        // a pass that owned a fence-free pointer into it would be a lifetime bug
        // waiting for the first resize.
        static void WriteFrameConstants(void* destination,
                                        const f32 viewProjection[16],
                                        const f32 cameraPosition[3]) noexcept;

        // Records the draw. `frameConstantsGpu` must point at a block written by
        // WriteFrameConstants() and allocated from the frame's upload window. No
        // barriers: the patch reads nothing and writes only the render target and the
        // depth buffer, which are already in their target states.
        bool Record(ID3D12GraphicsCommandList* commandList,
                    D3D12_GPU_VIRTUAL_ADDRESS frameConstantsGpu) noexcept;

        // HRESULT of whichever creation call failed last (S_OK after success).
        long LastResult() const noexcept { return m_LastResult; }

    private:
        Rhi::RootSignature m_RootSignature;
        Rhi::PipelineState m_Solid;
        Rhi::PipelineState m_Wireframe;
        bool m_Enabled = true;
        bool m_WireframeEnabled = false;
        long m_LastResult = 0;
    };

    // ---- winding, proven rather than commented --------------------------------
    namespace TerrainDetail
    {
        // The six corners of one quad, in the order the vertex shader submits them:
        // A C B | B C D. Mirrors CornerOffset() in Terrain.vs.hlsl; the static_assert
        // below is what keeps the two honest.
        struct GridCorner
        {
            f32 X;
            f32 Z;
        };

        constexpr GridCorner CornerOffset(u32 corner) noexcept
        {
            const bool secondTriangle = (corner >= 3u);
            const u32 local = secondTriangle ? (corner - 3u) : corner;
            const u32 dx = secondTriangle ? ((local != 1u) ? 1u : 0u) : ((local == 2u) ? 1u : 0u);
            const u32 dz = secondTriangle ? ((local >= 1u) ? 1u : 0u) : ((local == 1u) ? 1u : 0u);
            return GridCorner{ static_cast<f32>(dx), static_cast<f32>(dz) };
        }

        // The Y component of (v1 - v0) x (v2 - v0) for one triangle of the quad, with
        // the height field ignored: a wave tilts a triangle but never changes which
        // side of it is up.
        constexpr f32 WindingNormalY(u32 corner0, u32 corner1, u32 corner2) noexcept
        {
            const GridCorner a = CornerOffset(corner0);
            const GridCorner b = CornerOffset(corner1);
            const GridCorner c = CornerOffset(corner2);
            return (b.Z - a.Z) * (c.X - a.X) - (b.X - a.X) * (c.Z - a.Z);
        }

        constexpr bool WindingFacesUp() noexcept
        {
            return (WindingNormalY(0u, 1u, 2u) > 0.0f) && (WindingNormalY(3u, 4u, 5u) > 0.0f);
        }
    }

    static_assert(TerrainDetail::WindingFacesUp(),
                  "the terrain quads must face +Y: D3D12_CULL_MODE_BACK with "
                  "FrontCounterClockwise = FALSE keeps a triangle whose right-hand-rule normal "
                  "points away from the viewer, and a patch that faces down is a patch culled away");
}
