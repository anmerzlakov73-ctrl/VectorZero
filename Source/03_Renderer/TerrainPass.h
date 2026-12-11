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
// What it is: a regular 256 m x 256 m patch centred on the world origin, displaced
// by an analytic wave, drawn in a single flat colour - and the same geometry drawn
// as a wireframe when the user presses 'G'. The patch keeps its world size and
// changes its resolution instead: four levels of detail, 128 x 128 quads of 2 m at
// LOD 0 down to 16 x 16 quads of 16 m at LOD 3 ('1'..'4'). Nothing else: no
// texture, no lighting, no collision, no streaming, no stitching of neighbouring
// levels. It is a prototype of the *pass*, and its value is that it exercises the
// draw path with the smallest possible number of moving parts.
//
// Why it is worth having:
//   * it is procedural - the vertex shader enumerates the grid from SV_VertexID
//     (see Terrain.vs.hlsl), so it needs no vertex buffer, no index buffer, no
//     input layout and no bindless slot. When the terrain draws, the root
//     signature, the constant layout, the winding and the camera-relative
//     convention are all proven at once;
//   * the level of detail is one pair of numbers in the root constants, so changing
//     it changes the draw and nothing else: same PSO, same shader, same constants
//     layout, no re-creation, no resource - which is what makes it useful for
//     debugging the grid itself;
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

    // ---- the levels of detail, as arithmetic ------------------------------------
    //
    // A namespace rather than members of TerrainPass: MSVC refuses to evaluate a
    // constexpr member function of a class that is still incomplete (C2131), and the
    // static_asserts below are exactly that - the class proving its own table. A free
    // function in a complete namespace has no such problem, and the class re-exports
    // the constants so callers still read them as TerrainPass::kQuadsPerSide.
    //
    //   LOD 0   128 x 128 quads of  2 m   98 304 vertices   32 768 triangles
    //   LOD 1    64 x  64 quads of  4 m   24 576 vertices    8 192 triangles
    //   LOD 2    32 x  32 quads of  8 m    6 144 vertices    2 048 triangles
    //   LOD 3    16 x  16 quads of 16 m    1 536 vertices      512 triangles
    //
    // Every level is the same 256 m: LodQuads(lod) * LodCellSize(lod) == kPatchMetres,
    // which is the invariant the whole idea rests on and what the asserts check.
    namespace TerrainDetail
    {
        constexpr u32 kLodCount = 4u;
        constexpr u32 kQuadsPerSide = 128u;         // LOD 0, quads along one axis
        constexpr f32 kPatchMetres = 256.0f;        // the patch, at every level
        constexpr f32 kHalfExtent = kPatchMetres * 0.5f;
        constexpr u32 kVerticesPerQuad = 6u;        // two triangles, no index buffer
        constexpr u32 kTrianglesPerQuad = 2u;       // A C B | B C D

        constexpr u32 LodQuads(u32 lod) noexcept
        {
            return (lod < kLodCount) ? (kQuadsPerSide >> lod) : kQuadsPerSide;
        }
        constexpr f32 LodCellSize(u32 lod) noexcept
        {
            return kPatchMetres / static_cast<f32>(LodQuads(lod));
        }
        constexpr u32 LodVertexCount(u32 lod) noexcept
        {
            return LodQuads(lod) * LodQuads(lod) * kVerticesPerQuad;
        }
        constexpr u32 LodTriangleCount(u32 lod) noexcept
        {
            return LodQuads(lod) * LodQuads(lod) * kTrianglesPerQuad;
        }

        static_assert(LodQuads(0u) == 128u, "LOD 0 is the reference grid");
        static_assert(LodQuads(1u) == 64u, "each level halves the resolution");
        static_assert(LodQuads(2u) == 32u, "each level halves the resolution");
        static_assert(LodQuads(3u) == 16u, "LOD 3 is the coarsest grid");
        static_assert(LodCellSize(0u) == 2.0f, "LOD 0 samples every 2 m");
        static_assert(LodCellSize(1u) == 4.0f, "each level doubles the cell");
        static_assert(LodCellSize(2u) == 8.0f, "each level doubles the cell");
        static_assert(LodCellSize(3u) == 16.0f, "LOD 3 samples every 16 m");
        static_assert(LodVertexCount(0u) == 98304u, "98 304 vertices at LOD 0");
        static_assert(LodVertexCount(1u) == 24576u, "24 576 vertices at LOD 1");
        static_assert(LodVertexCount(2u) == 6144u, "6 144 vertices at LOD 2");
        static_assert(LodVertexCount(3u) == 1536u, "1 536 vertices at LOD 3");
        static_assert(LodTriangleCount(0u) == 32768u, "32 768 triangles at LOD 0");
        static_assert(LodTriangleCount(1u) == 8192u, "8 192 triangles at LOD 1");
        static_assert(LodTriangleCount(2u) == 2048u, "2 048 triangles at LOD 2");
        static_assert(LodTriangleCount(3u) == 512u, "512 triangles at LOD 3");
        static_assert((static_cast<f32>(LodQuads(1u)) * LodCellSize(1u)) == kPatchMetres,
                      "the patch keeps its 256 m when the level changes: the cell grows by "
                      "exactly what the resolution loses");
    }

    class TerrainPass
    {
    public:
        // ---- the patch and its levels of detail -------------------------------
        //
        // The patch is always 256 m x 256 m, centred on the world origin: the world
        // size never changes with the level of detail, only how finely the grid
        // samples it. Four levels, each halving the resolution and doubling the cell:
        //
        //   LOD 0   128 x 128 quads of  2 m   98 304 vertices   32 768 triangles
        //   LOD 1    64 x  64 quads of  4 m   24 576 vertices    8 192 triangles
        //   LOD 2    32 x  32 quads of  8 m    6 144 vertices    2 048 triangles
        //   LOD 3    16 x  16 quads of 16 m    1 536 vertices      512 triangles
        //
        // 6 vertices per quad (two triangles, no index buffer), so the draw's vertex
        // count is GridResolution * GridResolution * 6 and the triangle count is half
        // that. LOD 0 is the reference grid every earlier run measured; LOD 3 is the
        // same 256 m of ground at 16 m, which is where the shape of the wave falls
        // apart - and seeing that fall apart is the point of being able to switch.
        static constexpr u32 kLodCount = TerrainDetail::kLodCount;
        static constexpr u32 kQuadsPerSide = TerrainDetail::kQuadsPerSide;
        static constexpr f32 kPatchMetres = TerrainDetail::kPatchMetres;
        static constexpr f32 kHalfExtent = TerrainDetail::kHalfExtent;
        static constexpr u32 kVerticesPerQuad = TerrainDetail::kVerticesPerQuad;
        static constexpr u32 kTrianglesPerQuad = TerrainDetail::kTrianglesPerQuad;

        // b0: eight 32-bit values of grid description, mirrored by TerrainConstants in
        // Terrain.vs.hlsl. GridResolution is the quad count per side; it and CellSize
        // always multiply out to kPatchMetres, which is why the patch does not change
        // size when the level does.
        static constexpr u32 kRootConstantCount = 8u;

        struct DrawConstants
        {
            u32 GridResolution = kQuadsPerSide;                                 // 128/64/32/16
            u32 VertexCount = TerrainDetail::LodVertexCount(0u);                // 6 * res * res
            u32 FillMode = 0u;                                                  // 0 solid, 1 wireframe
            f32 CellSize = TerrainDetail::LodCellSize(0u);                      // 2/4/8/16 m
            f32 HalfExtent = kHalfExtent;           // 128 m on both axes, at every level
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

        // ---- levels of detail -------------------------------------------------
        //
        // 0..3 ('1'..'4'). Out of range is refused rather than clamped: a silent
        // clamp would turn a typo in a CI argument into a run that measured a
        // different grid than the one it named.
        bool SetLod(u32 lod) noexcept
        {
            if (lod >= kLodCount) return false;
            m_Lod = lod;
            return true;
        }
        u32 Lod() const noexcept { return m_Lod; }
        u32 GridResolution() const noexcept { return TerrainDetail::LodQuads(m_Lod); }
        f32 CellSize() const noexcept { return TerrainDetail::LodCellSize(m_Lod); }
        u32 CellSizeMetres() const noexcept
        {
            return static_cast<u32>(TerrainDetail::LodCellSize(m_Lod) + 0.5f);
        }
        u32 VertexCount() const noexcept { return TerrainDetail::LodVertexCount(m_Lod); }
        u32 TriangleCount() const noexcept { return TerrainDetail::LodTriangleCount(m_Lod); }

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
        u32 m_Lod = 0;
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
