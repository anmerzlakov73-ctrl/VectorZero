#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

#include "02_RHI/PipelineState.h"
#include "02_RHI/RootSignature.h"
#include "03_Renderer/ShaderCache.h"

//
// TerrainPass.h - the terrain MVP: a patch grid, distance LOD, seams without
// T-junctions, one flat colour, two PSOs.
//
// What it is: 256 m x 256 m of ground centred on the world origin, split into 8 x 8
// patches of 32 m, displaced by an analytic wave, drawn in a single flat colour - and
// the same geometry drawn as a wireframe when the user presses 'G'. Each patch gets
// its own level of detail, chosen from the distance between the camera and the patch
// centre (2 m cells at LOD 0, doubling to 16 m at LOD 3), and neighbouring patches of
// different levels are stitched so that no T-junction is left in the mesh. Nothing
// else: no texture, no lighting, no collision, no streaming.
//
// Why it is worth having:
//   * the LOD decision is a distance and the seam is a 4-bit mask, so the whole
//     mechanism is visible in the constants of one draw call: GridResolution, CellSize
//     and StitchMask say exactly what the patch is going to look like;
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
// Seams: a patch whose neighbour is one level coarser has twice as many vertices along
// the shared edge, so the odd ones are T-junctions - they sit on the neighbour's
// segment without being part of it, and the analytic wave pulls them off it. The CPU
// writes the four directions into StitchMask and the vertex shader moves those odd
// vertices onto the straight line between their even neighbours; the two edges then
// describe the same polyline and the crack is gone by construction rather than by a
// skirt that hides it. The gradient is limited to one level between neighbours (see
// UpdateLods), because one midpoint is what a 2:1 difference needs.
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

    // ---- the patch grid and its levels of detail, as arithmetic ------------------
    //
    // A namespace rather than members of TerrainPass: MSVC refuses to evaluate a
    // constexpr member function of a class that is still incomplete (C2131), and the
    // static_asserts below are exactly that - the class proving its own table. A free
    // function in a complete namespace has no such problem, and the class re-exports
    // the constants so callers still read them as TerrainPass::kPatchesPerSide.
    //
    // The ground is 256 m x 256 m, [-128, +128] on both axes, split into 8 x 8 patches
    // of 32 m. The level decides the cell size, never the patch size:
    //
    //   LOD 0    2 m cells   16 x 16 quads per patch   1 536 vertices    512 triangles
    //   LOD 1    4 m cells    8 x  8 quads per patch     384 vertices    128 triangles
    //   LOD 2    8 m cells    4 x  4 quads per patch      96 vertices     32 triangles
    //   LOD 3   16 m cells    2 x  2 quads per patch      24 vertices      8 triangles
    //
    // Every cell size divides 32 m exactly, so a coarser patch's edge vertices are the
    // even ones of its finer neighbour - the property the seam stitch depends on, and
    // which the asserts below check instead of assuming.
    namespace TerrainDetail
    {
        constexpr u32 kLodCount = 4u;
        constexpr f32 kTerrainMetres = 256.0f;      // the whole ground, at every level
        constexpr f32 kHalfExtent = kTerrainMetres * 0.5f;
        constexpr u32 kPatchesPerSide = 8u;
        constexpr u32 kPatchCount = kPatchesPerSide * kPatchesPerSide;
        constexpr f32 kPatchMetres = kTerrainMetres / static_cast<f32>(kPatchesPerSide);
        constexpr f32 kFinestCellMetres = 2.0f;
        constexpr u32 kVerticesPerQuad = 6u;        // two triangles, no index buffer
        constexpr u32 kTrianglesPerQuad = 2u;       // A C B | B C D

        // Stitch bits, mirrored by the constants in Terrain.vs.hlsl. The name is the
        // direction of the *neighbour*: kStitchPositiveZ means "the patch at +Z is
        // coarser than I am, so my +Z edge has to be morphed".
        constexpr u32 kStitchPositiveZ = 1u;
        constexpr u32 kStitchNegativeZ = 2u;
        constexpr u32 kStitchPositiveX = 4u;
        constexpr u32 kStitchNegativeX = 8u;

        // How many patch edges one stitch mask can name.
        constexpr u32 kStitchDirections = 4u;

        // The distance bands, in metres from the camera to a patch's centre: LOD 0 inside
        // 70 m, LOD 1 to 140 m, LOD 2 to 210 m, LOD 3 beyond. Short next to the 256 m of
        // ground, because a band has to be narrower than the ground is wide for one frame
        // to hold several levels at once - and long enough that the patch under the camera
        // is never coarse (see the first-band note below).
        //
        // The ladder does not double any more: the cell does, but the bands are the thing
        // being tuned, and an explicit table says what the rule is instead of hiding it in
        // a ratio.
        constexpr f32 kLodDistanceMetres[kLodCount - 1u] = { 70.0f, 140.0f, 210.0f };

        // Why the first band is 70 and not a round 64: the guarantee is that the patch
        // under the camera *and the eight around it* are always drawn at LOD 0, wherever
        // the camera stands. The worst case is the camera in a corner of its own 32 m
        // patch, where the diagonal neighbour's centre is sqrt(2) * 48 m = 67.9 m away
        // horizontally, plus up to 11 m vertically (hills of +-5.6 m against a camera 2 m
        // up) - 68.8 m. 64 m would leave that one neighbour at LOD 1 four metres from
        // home, which is exactly the "coarse ground under the feet" a person notices.
        constexpr f32 kNearFieldGuaranteeMetres = 68.8f;

        // The far end of `lod`'s band: the distance at which a patch stops being drawn at
        // that level. Clamped rather than asserted, because the caller walks lod + 1.
        constexpr f32 LodDistanceMetres(u32 lod) noexcept
        {
            return kLodDistanceMetres[(lod < (kLodCount - 1u)) ? lod : (kLodCount - 2u)];
        }

        constexpr f32 LodCellSize(u32 lod) noexcept
        {
            const u32 clamped = (lod < kLodCount) ? lod : (kLodCount - 1u);
            return kFinestCellMetres * static_cast<f32>(1u << clamped);
        }
        constexpr u32 LodQuadsPerPatch(u32 lod) noexcept
        {
            return static_cast<u32>(kPatchMetres / LodCellSize(lod));
        }
        constexpr u32 LodVerticesPerPatch(u32 lod) noexcept
        {
            const u32 quads = LodQuadsPerPatch(lod);
            return quads * quads * kVerticesPerQuad;
        }
        constexpr u32 LodTrianglesPerPatch(u32 lod) noexcept
        {
            const u32 quads = LodQuadsPerPatch(lod);
            return quads * quads * kTrianglesPerQuad;
        }
        constexpr u32 TotalVertices(u32 lod) noexcept
        {
            return LodVerticesPerPatch(lod) * kPatchCount;
        }
        constexpr u32 TotalTriangles(u32 lod) noexcept
        {
            return LodTrianglesPerPatch(lod) * kPatchCount;
        }

        // Patch index -> its minimum corner in world metres. Index 0 is the corner at
        // (-128, -128); index 63 the one at (+96, +96).
        constexpr f32 PatchOriginX(u32 index) noexcept
        {
            return -kHalfExtent + static_cast<f32>(index % kPatchesPerSide) * kPatchMetres;
        }
        constexpr f32 PatchOriginZ(u32 index) noexcept
        {
            return -kHalfExtent + static_cast<f32>(index / kPatchesPerSide) * kPatchMetres;
        }
        constexpr f32 PatchCentreX(u32 index) noexcept { return PatchOriginX(index) + (kPatchMetres * 0.5f); }
        constexpr f32 PatchCentreZ(u32 index) noexcept { return PatchOriginZ(index) + (kPatchMetres * 0.5f); }

        static_assert(kPatchMetres == 32.0f, "8 x 8 patches of 32 m cover the 256 m ground");
        static_assert(kPatchCount == 64u, "64 patches");
        static_assert(LodQuadsPerPatch(0u) == 16u, "LOD 0 is 2 m cells");
        static_assert(LodQuadsPerPatch(1u) == 8u, "each level doubles the cell");
        static_assert(LodQuadsPerPatch(2u) == 4u, "each level doubles the cell");
        static_assert(LodQuadsPerPatch(3u) == 2u, "LOD 3 is 16 m cells");
        static_assert(LodVerticesPerPatch(0u) == 1536u, "1 536 vertices per patch at LOD 0");
        static_assert(LodVerticesPerPatch(3u) == 24u, "24 vertices per patch at LOD 3");
        static_assert(TotalVertices(0u) == 98304u, "98 304 vertices over the ground at LOD 0");
        static_assert(TotalTriangles(0u) == 32768u, "32 768 triangles over the ground at LOD 0");
        static_assert(TotalTriangles(3u) == 512u, "512 triangles over the ground at LOD 3");

        // The stitch rule, stated as the precondition it actually has: a coarser level's
        // edge samples are the even ones of the level below, because the cell doubles and
        // the patch does not. If that ever stops holding, midpoint morphing stops being
        // enough and the seam needs a different rule - so it is checked here.
        static_assert((LodQuadsPerPatch(0u) % 2u) == 0u, "even edge: no corner is ever a T-junction");
        static_assert(kLodDistanceMetres[0] >= kNearFieldGuaranteeMetres,
                      "the first band must cover the 3 x 3 block around the camera, or the ground under it can be coarse");
        static_assert(kLodDistanceMetres[0] < kLodDistanceMetres[1], "the bands must grow");
        static_assert(kLodDistanceMetres[1] < kLodDistanceMetres[2], "the bands must grow");
        static_assert(kLodDistanceMetres[2] < kTerrainMetres,
                      "the last band must end inside the ground, or no camera in it could ever reach LOD 3");
        static_assert(LodQuadsPerPatch(1u) * 2u == LodQuadsPerPatch(0u),
                      "one level up skips every other vertex");
        static_assert(LodQuadsPerPatch(2u) * 2u == LodQuadsPerPatch(1u),
                      "one level up skips every other vertex");
        static_assert(LodQuadsPerPatch(3u) * 2u == LodQuadsPerPatch(2u),
                      "one level up skips every other vertex");
    }

    class TerrainPass
    {
    public:
        // ---- the patch grid ----------------------------------------------------
        static constexpr u32 kLodCount = TerrainDetail::kLodCount;
        static constexpr u32 kPatchesPerSide = TerrainDetail::kPatchesPerSide;
        static constexpr u32 kPatchCount = TerrainDetail::kPatchCount;
        static constexpr f32 kPatchMetres = TerrainDetail::kPatchMetres;
        static constexpr f32 kTerrainMetres = TerrainDetail::kTerrainMetres;
        static constexpr f32 kHalfExtent = TerrainDetail::kHalfExtent;

        // b0: seven 32-bit values of patch description, mirrored by TerrainConstants in
        // Terrain.vs.hlsl. Seven and not eight because nothing else is needed: the patch
        // origin, its grid, its cell and its stitch mask *are* the geometry.
        static constexpr u32 kRootConstantCount = 7u;

        struct DrawConstants
        {
            u32 GridResolution = TerrainDetail::LodQuadsPerPatch(0u);           // 16/8/4/2
            u32 VertexCount = TerrainDetail::LodVerticesPerPatch(0u);           // 6 * res * res
            u32 FillMode = 0u;                                                  // 0 solid, 1 wireframe
            f32 CellSize = TerrainDetail::LodCellSize(0u);                      // 2/4/8/16 m
            f32 PatchOriginX = 0.0f;                                            // world metres
            f32 PatchOriginZ = 0.0f;                                            // world metres
            u32 StitchMask = 0u;                                                // 1:+Z 2:-Z 4:+X 8:-X
        };

        static_assert(sizeof(DrawConstants) == (kRootConstantCount * 4u),
                      "DrawConstants must stay one 32-bit value per root constant");

        // b1: written into the upload ring by the caller every frame.
        struct FrameConstants
        {
            f32 ViewProjection[16];     // camera at the origin (RenderCamera::ViewProjection)
            f32 CameraPosition[4];      // absolute world position, w = 1
            f32 BaseColor[4];           // the one colour the ground is drawn in
            f32 WaveParams[4];          // amplitude, frequency x, frequency z, diagonal
        };

        static_assert(sizeof(FrameConstants) == (64u + 16u + 16u + 16u),
                      "FrameConstants must match TerrainFrame in Terrain.vs.hlsl");

        // The bands the distance rule uses, re-exported so the trace and the CI can quote
        // the thresholds the decision actually uses instead of a copy of them.
        static constexpr f32 LodDistanceMetres(u32 lod) noexcept
        {
            return TerrainDetail::LodDistanceMetres(lod);
        }

        // The ground's colour: matte olive, dark enough that the cube palette still
        // reads against it and bright enough to be obvious against the clear colour.
        static constexpr f32 kBaseColor[3] = { 0.30f, 0.34f, 0.21f };

        // Gentle hills. The wave lengths are ~110-150 m, i.e. far longer than the 2 m cell,
        // so the grid samples a shape rather than a moire pattern; the amplitude is big
        // enough to read as relief and small enough that no hill reaches eye level.
        static constexpr f32 kAmplitude = 5.0f;
        static constexpr f32 kFrequencyX = 0.055f;      // 2*pi/0.055 ~ 114 m
        static constexpr f32 kFrequencyZ = 0.043f;      // 2*pi/0.043 ~ 146 m
        static constexpr f32 kDiagonalAmplitude = 1.2f;

        // The shader's TerrainHeight(), term for term (see Terrain.vs.hlsl). The LOD
        // decision has to measure to the ground that is about to be drawn, not to a plane
        // at y = 0: these hills are up to 5.6 m high, the camera in the ground view is
        // 6 m up, and the shortest band is 45 m - so "flat" is a band's worth of error at
        // the near end of the ladder. Two callers, one formula: if this and the shader
        // ever disagree, the patch under the camera changes level without moving.
        static f32 TerrainHeightAt(f32 x, f32 z) noexcept;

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

        // ---- the two LOD modes -------------------------------------------------
        //
        // Auto is the default: every frame the CPU measures the distance from the camera
        // to each patch centre and picks a level, then stitches the seams. '1'..'4' pin
        // one level over the whole ground and freeze the selection; 'L' returns to auto.
        //
        // Pinning is refused outside 0..3 rather than clamped: a silent clamp would turn a
        // typo in a CI argument into a run that measured a different grid than it named.
        bool SetLod(u32 lod) noexcept;
        u32 PinnedLod() const noexcept { return m_PinnedLod; }

        void SetAutoLod(bool autoLod) noexcept { m_AutoLod = autoLod; }
        bool AutoLod() const noexcept { return m_AutoLod; }

        // Recomputes the per-patch levels, the stitch masks and the counters from the
        // camera position. O(patches * levels), no allocation, no GPU readback: the
        // decision is a distance and a 4-bit mask per patch, and at 64 patches it is not
        // worth a compute dispatch - it is worth being readable.
        //
        // `cameraWorldPosition` is RenderCamera::WorldPosition(), i.e. the eye of the
        // frame that is being recorded: every patch is measured from that point to its own
        // centre, so the level pattern is a function of where the player stands and moves
        // with the camera. Nothing here reads a fixed reference point - and the position
        // is kept (LodCameraX/Y/Z) so the trace can print the one that was actually used
        // instead of the one someone believes was passed.
        void UpdateLods(const f32 cameraWorldPosition[3]) noexcept;

        // ---- what the last UpdateLods() decided ---------------------------------
        u32 PatchLod(u32 index) const noexcept { return (index < kPatchCount) ? m_PatchLod[index] : 0u; }
        u32 PatchStitchMask(u32 index) const noexcept
        {
            return (index < kPatchCount) ? m_PatchStitch[index] : 0u;
        }
        u32 PatchCountAtLod(u32 lod) const noexcept { return (lod < kLodCount) ? m_PatchCountAtLod[lod] : 0u; }
        u32 VertexCount() const noexcept { return m_VerticesDrawn; }
        u32 TriangleCount() const noexcept { return m_TrianglesDrawn; }
        u32 StitchedEdgeCount() const noexcept { return m_StitchedEdges; }

        // The largest level difference between two neighbours in the table the draw is
        // about to read. The stitch rule's precondition is that this never exceeds one -
        // one midpoint per odd vertex is exactly what a 2:1 difference needs - so the
        // number is reported (and asserted in CI) rather than assumed.
        u32 MaxNeighbourGradient() const noexcept { return m_MaxGradient; }

        // The measurement behind the decision, in metres: how far the nearest patch's
        // centre was from the camera in 3D, and how high above y = 0 that centre is. The
        // pair is what makes the rule checkable from outside - a build that forgot the
        // terrain height and measured to a flat plane cannot report a non-zero centre.
        f32 NearestPatchDistance() const noexcept { return m_NearestDistance; }
        f32 NearestPatchCentreHeight() const noexcept { return m_NearestHeight; }

        // The camera the levels above were computed from - the frame's render eye, kept
        // only so the trace can print it. If this ever disagreed with the camera the frame
        // was drawn from, the LOD pattern would describe a viewpoint nobody is looking
        // through.
        f32 LodCameraX() const noexcept { return m_LodCamera[0]; }
        f32 LodCameraY() const noexcept { return m_LodCamera[1]; }
        f32 LodCameraZ() const noexcept { return m_LodCamera[2]; }

        // Fills a caller-provided ring allocation with one frame's b1 block. Static
        // because the memory is the caller's: the ring belongs to SceneRenderer, and
        // a pass that owned a fence-free pointer into it would be a lifetime bug
        // waiting for the first resize.
        static void WriteFrameConstants(void* destination,
                                        const f32 viewProjection[16],
                                        const f32 cameraPosition[3]) noexcept;

        // Records the draw: one instanceless DrawInstanced per patch, each preceded by
        // its own seven root constants. `frameConstantsGpu` must point at a block written
        // by WriteFrameConstants() and allocated from the frame's upload window. No
        // barriers: the ground reads nothing and writes only the render target and the
        // depth buffer, which are already in their target states.
        bool Record(ID3D12GraphicsCommandList* commandList,
                    D3D12_GPU_VIRTUAL_ADDRESS frameConstantsGpu) noexcept;

        // HRESULT of whichever creation call failed last (S_OK after success).
        long LastResult() const noexcept { return m_LastResult; }

    private:
        // Index of the neighbour in `direction` (0 = +Z, 1 = -Z, 2 = +X, 3 = -X), or
        // kNoNeighbour when the patch is on the boundary of the ground. The boundary has
        // no neighbour, so it is never stitched - there is nothing on the other side to
        // stitch to.
        static constexpr u32 kNoNeighbour = 0xFFFFFFFFu;
        static u32 NeighbourIndex(u32 index, u32 direction) noexcept;
        static constexpr u32 kStitchBit(u32 direction) noexcept
        {
            return (direction < TerrainDetail::kStitchDirections) ? (1u << direction) : 0u;
        }

        void ApplyPinnedLevel() noexcept;
        void ComputeStitchMasks() noexcept;
        void RefreshCounters() noexcept;

        Rhi::RootSignature m_RootSignature;
        Rhi::PipelineState m_Solid;
        Rhi::PipelineState m_Wireframe;
        bool m_Enabled = true;
        bool m_WireframeEnabled = false;

        bool m_AutoLod = true;
        u32 m_PinnedLod = 0;
        u8 m_PatchLod[kPatchCount] = {};        // one level per patch, 0..3
        u8 m_PatchStitch[kPatchCount] = {};     // 4-bit mask per patch
        u32 m_PatchCountAtLod[kLodCount] = {};  // telemetry: how the levels are distributed
        u32 m_VerticesDrawn = 0;
        u32 m_TrianglesDrawn = 0;
        u32 m_StitchedEdges = 0;
        u32 m_MaxGradient = 0;
        f32 m_NearestDistance = 0.0f;
        f32 m_NearestHeight = 0.0f;
        f32 m_LodCamera[3] = { 0.0f, 0.0f, 0.0f };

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
