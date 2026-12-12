#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

#include "02_RHI/BindlessHeap.h"
#include "02_RHI/PipelineState.h"
#include "02_RHI/RootSignature.h"
#include "03_Renderer/ShaderCache.h"
#include "01_Core/Math/HeightField.h"

//
// TerrainPass.h - the terrain: concentric clipmap rings, stitched without a single
// T-junction, a height grading, two PSOs.
//
// What it is: 4 096 m x 4 096 m of ground centred on the world origin, displaced by the
// cooked world height field (a 2048 x 2048 R32_FLOAT texture the asset cooker bakes - a
// generated archipelago when there is no user file - sampled once per vertex), shaded by
// height in Terrain.ps.hlsl, and the same geometry drawn as a wireframe when the user
// presses 'G'. The ground is not a grid of patches; it is eight concentric square rings
// around the camera (geometry clipmaps):
//
//   LOD 0   2 m cells     64 m x    64 m   solid block around the camera
//   LOD 1   4 m cells    128 m x   128 m   hollow frame around the block
//   LOD 2   8 m cells    256 m x   256 m   hollow frame around the first
//   LOD 3  16 m cells    512 m x   512 m   hollow frame around the second
//   LOD 4  32 m cells   1024 m x  1024 m   ... out to the horizon at 4 km
//   LOD 5  64 m cells   2048 m x  2048 m
//   LOD 6 128 m cells   4096 m x  4096 m
//   LOD 7 256 m cells   8192 m x  8192 m       only used from a corner of the field
//
// The rings share one centre, snapped to a 16 m grid, and every ring is drawn at level
// (ring + base), where the base is 0..3 decided by how far the camera is above the ground
// (the altitude bias, 40/90/180 m) or pinned by '1'..'4'. Every ring's outer square is the
// inner square of the next one, which is what makes the seam between them a fixed 2:1 edge
// rather than a search: the odd vertices of the finer ring's outer perimeter are averaged
// onto the coarse ring's segments, and nothing else in the mesh is stitched.// Why it is worth having:
//   * the whole structure is arithmetic on the CPU - at most 57 rectangles of one to four
//     numbers each, no neighbour search, no per-patch state - and it is provable: the
//     rectangles tile the field exactly once (see the tests), the ring centre is a 16 m
//     multiple (so every level's grid lines up), and the seam mask of a rectangle is a
//     function of its ring alone;
//   * it is procedural - the vertex shader enumerates a rectangle from SV_VertexID (see
//     Terrain.vs.hlsl), so it needs no vertex buffer, no index buffer, no input layout
//     and no bindless slot. When the terrain draws, the root signature, the constant
//     layout, the winding and the camera-relative convention are all proven at once;
//   * it is camera-relative like every other pass: the shader subtracts the camera
//     position before the projection, and the CPU hands it the same ViewProjection (eye
//     at the origin) the mesh pass uses. Ground built any other way would jitter against
//     the cubes as the camera moves away from the origin, which is the bug
//     camera-relative rendering exists to prevent;
//   * it costs no barrier: the pass touches no UAV and no copy destination, only the
//     depth buffer and the render target the mesh draws already left in the right
//     states. That is the whole state contract, and it is why Record() can be called
//     after the mesh draws without touching BarrierBatch.
//
// Clipping instead of clamping: a ring whose square hangs over the edge of the field is
// clipped to [-2048, +2048] on the CPU, per rectangle, before it becomes root constants.
// Clamping vertices in the shader would fold the outside of a ring onto the border line
// and leave the finer ring's collapsed edge next to the coarser ring's edge there - a
// crack along the field border. Clipping keeps every vertex on its own ring's grid: the
// border is not a grid line for the coarse rings (128 m cells do not divide 2048 from a
// 16 m snapped centre), so the cut is rounded *outward* to the ring's own grid instead:
// a clipped rectangle is still a whole number of cells, and the region a
// ring loses to the clip is exactly the region another ring never had.
//
// Binding model: b0 root constants (the rectangle, so the shader places exactly the
// cells the CPU counted) and b1 root CBV (the matrices, ring-allocated per frame by the
// caller), plus - the one addition the height field brought - a single-descriptor SRV
// table at t1 and a static linear CLAMP sampler at s0 (root parameter [2]). It is a
// table, not a heap slot, on purpose: the terrain's vertex shader is one vs_6_0 blob used
// by both binding modes, so it cannot name ResourceDescriptorHeap[], and a table it can
// name works in either mode. Everything else about the signature is shared with the mesh
// pass, which is what keeps the terrain from acquiring a binding layout of its own.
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

    // ---- the clipmap and its rings, as arithmetic -------------------------------
    //
    // A namespace rather than members of TerrainPass: MSVC refuses to evaluate a
    // constexpr member function of a class that is still incomplete (C2131), and the
    // static_asserts below are exactly that - the class proving its own table. A free
    // function in a complete namespace has no such problem, and the class re-exports
    // the constants so callers still read them as TerrainPass::kLodCount.
    //
    // One ring, in cell units, is the same shape at every level: a 32 x 32 cell square
    // with a 16 x 16 cell hole in the middle. The cell doubles per level, so the ring's
    // outer square doubles too - 64, 128, 256 ... 8 192 m - and the hole of a ring is
    // exactly the outer square of the ring inside it. That is the whole structure:
    //
    //   ring lod: outer half = 16 cells of LodCellMetres(lod) = 32 * 2^lod metres
    //             hole  half =  8 cells of LodCellMetres(lod) = 32 * 2^(lod-1) metres
    //
    // Eight levels, 2 m cells under the camera to 256 m at the horizon, because the world
    // is 4 096 m across: level r's square has to reach 32 * 2^r >= 2 * 2 048 m from any
    // legal centre, so the last one is r = 7. Level 7 is normally clipped away entirely -
    // it only appears when the centre is pinned against a corner of the field, which is
    // exactly when the far half of the field would otherwise have no ring to cover it.
    //
    // The centre is snapped to kSnapMetres = 16 m: the cell of the three finest rings and a
    // multiple of every cell up to 16 m, so the block and its two neighbours share their
    // lines exactly. The coarser rings (32 m and up) are *not* multiples of it, which is
    // why ClipRect rounds its cut to each ring's own grid instead of assuming the field
    // border is on it - see the comment there.
    namespace TerrainDetail
    {
        constexpr u32 kLodCount = 8u;               // level 0 plus seven rings
        constexpr f32 kTerrainMetres = 4096.0f;     // the whole ground, at every level
        constexpr f32 kHalfExtent = kTerrainMetres * 0.5f;
        constexpr f32 kFinestCellMetres = 2.0f;
        constexpr u32 kVerticesPerQuad = 6u;        // two triangles, no index buffer
        constexpr u32 kTrianglesPerQuad = 2u;       // A C B | B C D

        // The ring, in cells: the outer square is 32 cells across, the hole 16.
        constexpr u32 kRingCellsPerSide = 32u;
        constexpr u32 kRingHoleCells = 16u;
        constexpr f32 kCentreSquareMetres = 64.0f;  // = kFinestCellMetres * kRingCellsPerSide
        // The snap is the cell of the three finest rings (2, 4, 8, 16 m) - the ones the
        // player actually walks on - so the block and its neighbours share their lines
        // exactly. Coarser rings are cut to their own grid by ClipRect instead.
        constexpr f32 kSnapMetres = 16.0f;

        // ---- the altitude bias --------------------------------------------------
        //
        // On the ground the clipmap starts at LOD 0 - 2 m cells, 1 024 quads directly under
        // the camera. From 40 m up that is detail nobody can see, and it is most of the
        // terrain's triangles. So the whole ring stack shifts by `baseLodOffset` levels:
        // ring i is drawn at level i + offset, which makes the block under the camera
        // coarser and every ring around it coarser by the same factor. The structure does
        // not change - the rings are still 32 x 32 cells with a 16 x 16 hole, adjacent
        // rings are still exactly 2:1, and the stitch is still the ring's own property -
        // only the level index moves, so a ring that used to be 2 m cells is 4, 8 or 16 m.
        //
        // Everything that falls off the bottom of the stack is simply not drawn: the fine
        // rings are the ones whose squares have shrunk inside the block, and at offset 3 the
        // block alone is 512 m across at 16 m cells, so the three finest rings are gone and
        // the stack starts at 32 m. That is the point - the
        // triangle count falls with the altitude instead of staying at 2 816 because the
        // block insists on 2 m cells nobody is looking at from up there.
        //
        // The bias has four bands (0..3), so the highest level a ring can carry is
        // (kLodCount - 1) + 3 = 10, i.e. 2 048 m cells. `kLodCount` stays 8 because it
        // counts *rings*, and the bias moves which levels they are drawn at.
        constexpr u32 kMaxAltitudeOffset = 3u;
        constexpr u32 kMaxLod = (kLodCount - 1u) + kMaxAltitudeOffset;     // 10

        // Altitude where the base level steps down - the spec's thresholds, measured from
        // the ground under the camera (max(0, camY - height)), not from y = 0.
        constexpr f32 kAltitudeLod1Metres = 40.0f;
        constexpr f32 kAltitudeLod2Metres = 90.0f;
        constexpr f32 kAltitudeLod3Metres = 180.0f;

        static_assert(kMaxAltitudeOffset == 3u, "the bias has four bands: 0, 1, 2 and 3");

        // The offset a given altitude above the ground asks for. Hard steps, no hysteresis:
        // the level is a function of the camera, so two runs of the same camera always
        // agree (the hysteresis this replaced made the level depend on history). A camera
        // hovering exactly on a threshold flips between two resolutions, which is visible
        // and harmless; a NaN altitude (a broken camera) falls through to 0, the finest
        // level, rather than to the coarsest.
        constexpr u32 LodOffsetForAltitude(f32 altitudeMetres) noexcept
        {
            if (!(altitudeMetres >= kAltitudeLod1Metres)) return 0u;
            if (altitudeMetres < kAltitudeLod2Metres) return 1u;
            if (altitudeMetres < kAltitudeLod3Metres) return 2u;
            return 3u;
        }

        // Stitch bits, mirrored by the constants in Terrain.vs.hlsl. The name is the
        // direction of the *neighbour*: kStitchPositiveZ means "the ring at +Z is
        // coarser than I am, so my +Z edge has to be morphed".
        constexpr u32 kStitchPositiveZ = 1u;
        constexpr u32 kStitchNegativeZ = 2u;
        constexpr u32 kStitchPositiveX = 4u;
        constexpr u32 kStitchNegativeX = 8u;
        constexpr u32 kStitchDirections = 4u;

        constexpr f32 LodCellMetres(u32 lod) noexcept
        {
            const u32 clamped = (lod <= kMaxLod) ? lod : kMaxLod;
            return kFinestCellMetres * static_cast<f32>(1u << clamped);
        }

        // Half the side of `lod`'s outer square, in metres: 32, 64, 128, 256 on the ground,
        // and 512, 1 024, 2 048 once the altitude bias has shifted the stack up.
        constexpr f32 RingHalfMetres(u32 lod) noexcept
        {
            const u32 clamped = (lod <= kMaxLod) ? lod : kMaxLod;
            return (kCentreSquareMetres * 0.5f) * static_cast<f32>(1u << clamped);
        }

        // One draw: a rectangle of cells of one level. `MinX/MinZ` are in cell units
        // measured from the ring centre, so the same table serves every level.
        struct RectCells
        {
            i32 MinX;
            i32 MinZ;
            u32 QuadsX;
            u32 QuadsZ;
            u32 StitchMask;
        };

        // The eight rectangles a ring is made of - four 8x8 corners and four middle
        // pieces - chosen so that every edge of every rectangle is one of exactly three
        // things: the ring's outer perimeter (stitch it), the hole's boundary (never
        // stitched: the *finer* ring stitches to us), or an internal edge shared with
        // another rectangle of the same ring (never stitched, same cell size).
        //
        // Splitting the ring into strips of the full width instead would put both kinds
        // of edge on one line and make the mask per rectangle wrong - which is exactly
        // the sort of "almost right" seam the stitch exists to rule out.
        constexpr RectCells RingRect(u32 index) noexcept
        {
            constexpr i32 kOuter = 16;      // kRingCellsPerSide / 2
            constexpr i32 kHole = 8;        // kRingHoleCells / 2
            constexpr u32 kSide = 8u;       // corner size in cells
            constexpr u32 kMiddle = 16u;    // middle piece length in cells

            switch (index % 8u)
            {
            case 0u: return RectCells{ -kOuter, -kOuter, kSide, kSide, kStitchNegativeX | kStitchNegativeZ };
            case 1u: return RectCells{ -kHole, -kOuter, kMiddle, kSide, kStitchNegativeZ };
            case 2u: return RectCells{ kHole, -kOuter, kSide, kSide, kStitchPositiveX | kStitchNegativeZ };
            case 3u: return RectCells{ -kOuter, -kHole, kSide, kMiddle, kStitchNegativeX };
            case 4u: return RectCells{ kHole, -kHole, kSide, kMiddle, kStitchPositiveX };
            case 5u: return RectCells{ -kOuter, kHole, kSide, kSide, kStitchNegativeX | kStitchPositiveZ };
            case 6u: return RectCells{ -kHole, kHole, kMiddle, kSide, kStitchPositiveZ };
            default: return RectCells{ kHole, kHole, kSide, kSide, kStitchPositiveX | kStitchPositiveZ };
            }
        }

        // LOD 0 is a solid block, not a frame: the same 32 x 32 cell square with no hole,
        // and all four of its sides stitch to ring 1.
        constexpr RectCells BlockRect() noexcept
        {
            return RectCells{ -16, -16, kRingCellsPerSide, kRingCellsPerSide,
                              kStitchPositiveZ | kStitchNegativeZ | kStitchPositiveX | kStitchNegativeX };
        }

        constexpr u32 kRingRectangles = 8u;
        constexpr u32 kMaxRectangles = 1u + ((kLodCount - 1u) * kRingRectangles);

        // The ring centre: the camera snapped down to the 16 m grid, and kept inside the
        // field so the squares stay symmetric around the ground rather than around a point
        // that is not on it. Both parts are exact in f32: the field is 4 096 m and the grid
        // is 16 m, so 2 048 / 16 = 128 cells and every sum and difference is an integer.
        // Round to the nearest integer, symmetrically. Not static_cast<i32>(x + 0.5f): that
        // truncates toward zero and would round -7.75 down to -7 while rounding +7.75 up to
        // 8, i.e. the two halves of the field would snap differently by one cell.
        // |v| without <cmath>, so the header stays free of a translation unit's macros. The
        // callers compare against half a cell, where the exactness of this matters more than
        // the tidiness of calling fabs.
        constexpr f32 Abs(f32 value) noexcept { return (value < 0.0f) ? -value : value; }
        static_assert(Abs(-1.5f) == 1.5f, "Abs is symmetric");

        constexpr i32 RoundToInt(f32 value) noexcept
        {
            return (value >= 0.0f) ? static_cast<i32>(value + 0.5f) : -static_cast<i32>((-value) + 0.5f);
        }

        // Floor and ceiling for values whose magnitude is a few thousand: the clip below
        // works in cell indices, and a cell index that is one too small is a hole in the
        // ground. Written out because std::floor is not constexpr and this header is
        // proved at compile time.
        constexpr i32 FloorToInt(f32 value) noexcept
        {
            const i32 truncated = static_cast<i32>(value);
            return (static_cast<f32>(truncated) > value) ? (truncated - 1) : truncated;
        }
        constexpr i32 CeilToInt(f32 value) noexcept
        {
            const i32 truncated = static_cast<i32>(value);
            return (static_cast<f32>(truncated) < value) ? (truncated + 1) : truncated;
        }
        static_assert(FloorToInt(2.5f) == 2, "floor");
        static_assert(FloorToInt(-2.5f) == -3, "floor, negative");
        static_assert(CeilToInt(2.5f) == 3, "ceil");
        static_assert(CeilToInt(-2.5f) == -2, "ceil, negative");
        static_assert(FloorToInt(4.0f) == 4, "an exact value is its own floor");
        static_assert(CeilToInt(4.0f) == 4, "an exact value is its own ceiling");

        constexpr f32 SnapCentre(f32 metres) noexcept
        {
            const f32 snapped = static_cast<f32>(RoundToInt(metres / kSnapMetres)) * kSnapMetres;
            if (snapped < -kHalfExtent) return -kHalfExtent;
            if (snapped > kHalfExtent) return kHalfExtent;
            return snapped;
        }

        // The finest ring whose square contains a point - the level the ground is drawn
        // at there. Coverage follows from the squares being nested: square lod minus
        // square (lod - 1) is ring lod, so "the smallest square containing the point"
        // names exactly one rectangle per point, and the level map the trace prints is
        // this function.
        // Returns the *ring*, 0..3, and the ring's square is level (ring + baseLodOffset) -
        // so with the altitude bias the answer is still "which ring", and the level the
        // ground is drawn at there is that plus the offset. The default keeps every caller
        // that predates the bias reading exactly as it did.
        constexpr u32 LevelCovering(f32 x, f32 z, f32 centreX, f32 centreZ,
                                    u32 baseLodOffset = 0u) noexcept
        {
            const f32 dx = (x > centreX) ? (x - centreX) : (centreX - x);
            const f32 dz = (z > centreZ) ? (z - centreZ) : (centreZ - z);
            const f32 extent = (dx > dz) ? dx : dz;
            const u32 offset = (baseLodOffset <= (kLodCount - 1u)) ? baseLodOffset : (kLodCount - 1u);
            for (u32 ring = 0; (ring + 1u) < kLodCount; ++ring)
            {
                if (extent <= RingHalfMetres(ring + offset)) return ring;
            }
            return kLodCount - 1u;
        }

        // A rectangle after clipping to the field: the origin is a real world position on
        // this level's grid, and the quads are whole cells. `Valid` is false when the clip
        // removed the rectangle entirely, which happens to the outer rings when the centre
        // is near a corner of the field.
        struct ClippedRect
        {
            bool Valid;
            f32 OriginX;
            f32 OriginZ;
            u32 QuadsX;
            u32 QuadsZ;
            u32 StitchMask;
        };

        // Clip one rectangle to the field [-2048, +2048] and fix its stitch mask.
        //
        // The clip works in *cell indices*, not in metres, and rounds outward: the first
        // cell kept is the one whose span still contains -2048, the last is the one that
        // contains +2048. Two consequences, both deliberate:
        //
        //   * every vertex of a clipped rectangle is still centre + k * cell, i.e. on this
        //     ring's own grid, whatever the snap and the cell size. That is what lets the
        //     centre snap to 16 m while the outer rings use 32, 64, 128 and 256 m cells:
        //     the old version divided the clipped width by the cell and rounded the count,
        //     which was only exact while the snap was a multiple of the coarsest cell;
        //   * the rectangle may hang over the border by less than one cell instead of
        //     stopping short of it. Stopping short would be a hole in the ground at the
        //     rim - the one failure the coverage test cannot forgive - where hanging over
        //     is a rim of stretched, clamped samples over deep water, which the generator
        //     puts at every edge of the field on purpose.
        //
        // Three things happen to the stitch mask here, and each one is a rule:
        //   * an edge that falls outside the field loses its bit - there is no coarser
        //     ring outside the ground to stitch to;
        //   * an edge that sits exactly on the border loses its bit: the ground beyond it
        //     is outside the field, so it is not drawn;
        //   * an edge that survives inside the field keeps its bit, which is the ring's
        //     outer perimeter - the fixed 2:1 seam, no neighbour search involved.
        // `ring` decides whether there is a coarser ring to stitch to; `lod` decides how
        // big a cell is. They are not the same number: the outermost ring is still ring 7
        // (no coarser neighbour, no stitch bit) even when the altitude bias draws it at
        // level 10.
        constexpr ClippedRect ClipRect(RectCells cells, u32 ring, u32 lod,
                                       f32 centreX, f32 centreZ) noexcept
        {
            const f32 cell = LodCellMetres(lod);

            // This ring's own cell range, then the field's, in the same units.
            i32 firstX = cells.MinX;
            i32 lastX = cells.MinX + static_cast<i32>(cells.QuadsX);        // exclusive
            i32 firstZ = cells.MinZ;
            i32 lastZ = cells.MinZ + static_cast<i32>(cells.QuadsZ);

            const f32 inverse = 1.0f / cell;
            const i32 fieldFirstX = FloorToInt((-kHalfExtent - centreX) * inverse);
            const i32 fieldLastX = CeilToInt((kHalfExtent - centreX) * inverse);
            const i32 fieldFirstZ = FloorToInt((-kHalfExtent - centreZ) * inverse);
            const i32 fieldLastZ = CeilToInt((kHalfExtent - centreZ) * inverse);

            if (fieldFirstX > firstX) firstX = fieldFirstX;
            if (fieldLastX < lastX) lastX = fieldLastX;
            if (fieldFirstZ > firstZ) firstZ = fieldFirstZ;
            if (fieldLastZ < lastZ) lastZ = fieldLastZ;

            if ((lastX <= firstX) || (lastZ <= firstZ))
            {
                return ClippedRect{ false, 0.0f, 0.0f, 0u, 0u, 0u };
            }

            const f32 minX = centreX + (static_cast<f32>(firstX) * cell);
            const f32 maxX = centreX + (static_cast<f32>(lastX) * cell);
            const f32 minZ = centreZ + (static_cast<f32>(firstZ) * cell);
            const f32 maxZ = centreZ + (static_cast<f32>(lastZ) * cell);

            u32 mask = ((ring + 1u) < kLodCount) ? cells.StitchMask : 0u;
            if (minX <= -kHalfExtent) mask &= ~kStitchNegativeX;
            if (maxX >= kHalfExtent) mask &= ~kStitchPositiveX;
            if (minZ <= -kHalfExtent) mask &= ~kStitchNegativeZ;
            if (maxZ >= kHalfExtent) mask &= ~kStitchPositiveZ;

            return ClippedRect{ true, minX, minZ,
                                static_cast<u32>(lastX - firstX),
                                static_cast<u32>(lastZ - firstZ),
                                mask };
        }

        static_assert(kCentreSquareMetres == (kFinestCellMetres * static_cast<f32>(kRingCellsPerSide)),
                      "the LOD 0 block is 32 quads of 2 m: 64 m");
        static_assert(RingHalfMetres(0u) == 32.0f, "the block around the camera is 64 m across");
        static_assert(RingHalfMetres(1u) == 64.0f, "each ring doubles the square");
        static_assert(RingHalfMetres(2u) == 128.0f, "each ring doubles the square");
        static_assert(RingHalfMetres(3u) == 256.0f, "each ring doubles the square");
        static_assert(RingHalfMetres(6u) == 2048.0f, "ring 6 reaches the field border from the centre");
        static_assert(RingHalfMetres(7u) == 4096.0f, "ring 7 reaches it from a corner");
        static_assert(RingHalfMetres(kLodCount - 1u) >= (2.0f * kHalfExtent),
                      "the outermost square must contain the whole field from any legal centre, "
                      "or a corner of the ground would have no ring to cover it");
        static_assert(LodCellMetres(kLodCount - 1u) == 256.0f, "2 m underfoot, 256 m at the horizon");
        static_assert((LodCellMetres(0u) * static_cast<f32>(kRingCellsPerSide)) == kCentreSquareMetres,
                      "a ring is 32 cells across at every level");
        static_assert(((kRingHoleCells / 2u) * LodCellMetres(1u)) == RingHalfMetres(0u),
                      "ring 1's hole is exactly the LOD 0 block: the seam has no gap to bridge");
        static_assert(((kRingHoleCells / 2u) * LodCellMetres(2u)) == RingHalfMetres(1u),
                      "ring 2's hole is exactly ring 1's square");
        static_assert(((kRingHoleCells / 2u) * LodCellMetres(7u)) == RingHalfMetres(6u),
                      "and the last ring's hole is the square inside it");
        // The snap stays the cell of the three finest rings, which is what keeps the block
        // under the player and its two neighbours on one grid. Every ring is cut to its own
        // grid by ClipRect, so the coarser cells do *not* have to divide the snap.
        static_assert((static_cast<u32>(kSnapMetres) % static_cast<u32>(LodCellMetres(0u))) == 0u,
                      "the snap grid is a multiple of the finest cell");
        static_assert((static_cast<u32>(kSnapMetres) % static_cast<u32>(LodCellMetres(3u))) == 0u,
                      "the snap grid is a multiple of every cell up to the snap itself");
        static_assert(LodCellMetres(1u) == (2.0f * LodCellMetres(0u)), "each level doubles the cell");
        static_assert(LodCellMetres(7u) == (2.0f * LodCellMetres(6u)), "each level doubles the cell");
        static_assert((kHalfExtent / LodCellMetres(kLodCount - 1u)) == 8.0f,
                      "the field border is 8 cells of the coarsest ring from the origin");
        static_assert(LevelCovering(0.0f, 0.0f, 0.0f, 0.0f) == 0u, "the centre of the field is LOD 0");
        static_assert(LevelCovering(31.0f, 0.0f, 0.0f, 0.0f) == 0u, "inside the block is LOD 0");
        static_assert(LevelCovering(33.0f, 0.0f, 0.0f, 0.0f) == 1u, "just outside it is ring 1");
        static_assert(LevelCovering(100.0f, 0.0f, 0.0f, 0.0f) == 2u, "further out is ring 2");
        static_assert(LevelCovering(200.0f, 0.0f, 0.0f, 0.0f) == 3u, "and further out ring 3");
        static_assert(LevelCovering(1000.0f, 0.0f, 0.0f, 0.0f) == 5u, "1 km out is ring 5");
        static_assert(LevelCovering(2048.0f, 0.0f, 0.0f, 0.0f) == 6u, "the field border is ring 6");
        static_assert(LevelCovering(2048.0f, 2048.0f, 2048.0f, 2048.0f) == 0u,
                      "the camera's own corner is always ring 0");
        static_assert(LevelCovering(-2048.0f, -2048.0f, 2048.0f, 2048.0f) == 7u,
                      "and the opposite corner is ring 7 - the only case that needs it");

        // ---- the altitude bias, pinned at compile time -------------------------
        static_assert(kMaxLod == 10u, "eight rings with an offset of up to 3 reach level 10");
        static_assert(LodCellMetres(8u) == 512.0f, "a shifted stack keeps doubling the cell");
        static_assert(LodCellMetres(10u) == 2048.0f, "the coarsest cell a ring can carry");
        static_assert(LodOffsetForAltitude(0.0f) == 0u, "on the ground: the finest level");
        static_assert(LodOffsetForAltitude(39.9f) == 0u, "under 40 m: LOD 0");
        static_assert(LodOffsetForAltitude(40.0f) == 1u, "40 m: LOD 1");
        static_assert(LodOffsetForAltitude(89.9f) == 1u, "under 90 m: LOD 1");
        static_assert(LodOffsetForAltitude(90.0f) == 2u, "90 m: LOD 2");
        static_assert(LodOffsetForAltitude(179.9f) == 2u, "under 180 m: LOD 2");
        static_assert(LodOffsetForAltitude(180.0f) == 3u, "180 m: LOD 3");
        static_assert(LodOffsetForAltitude(1.0e9f) == 3u, "the bias stops at 3, it does not keep climbing");
        static_assert(LodOffsetForAltitude(-7.0f) == 0u, "below the ground is still the ground");
        static_assert(LevelCovering(60.0f, 0.0f, 0.0f, 0.0f, 1u) == 0u,
                      "at offset 1 the block under the camera is 128 m across");
        static_assert(LevelCovering(100.0f, 0.0f, 0.0f, 0.0f, 1u) == 1u,
                      "at offset 1 ring 1 starts at 64 m, not at 32");
        static_assert(LevelCovering(0.0f, 0.0f, 0.0f, 0.0f, 3u) == 0u,
                      "at offset 3 the block alone is 512 m across");
        static_assert(SnapCentre(7.0f) == 0.0f, "the centre snaps to the 16 m grid");
        static_assert(SnapCentre(9.0f) == 16.0f, "the centre snaps to the 16 m grid");
        static_assert(SnapCentre(-7.0f) == 0.0f, "the snap is symmetric about zero");
        static_assert(SnapCentre(-9.0f) == -16.0f, "the snap is symmetric about zero");
        static_assert(SnapCentre(-2020.0f) == -2016.0f, "-2020 is nearer the -2016 grid line than -2032");
        static_assert(SnapCentre(-2060.0f) == -kHalfExtent, "beyond the field the centre is clamped to it");
        static_assert(SnapCentre(1900.0f) == 1904.0f, "1900 is nearer the 1904 grid line than 1888");
        static_assert(SnapCentre(-10000.0f) == -kHalfExtent, "the centre never leaves the field");
        static_assert(SnapCentre(10000.0f) == kHalfExtent, "the centre never leaves the field");

        // The clip keeps the whole field and rounds out to the ring's grid: from the centre
        // the coarsest ring is cut to exactly the 16 cells that span -2048 .. +2048, and
        // from a corner of the field it is cut to the cells that still touch the field.
        inline constexpr ClippedRect kCentreBlockClip = ClipRect(BlockRect(), 0u, 0u, 0.0f, 0.0f);
        static_assert(kCentreBlockClip.Valid, "the block is inside the field");
        static_assert(kCentreBlockClip.QuadsX == kRingCellsPerSide, "and is not cut at all");
        static_assert(kCentreBlockClip.OriginX == -32.0f, "32 m of 2 m cells either side of the centre");
        static_assert(kCentreBlockClip.StitchMask ==
                          (kStitchPositiveZ | kStitchNegativeZ | kStitchPositiveX | kStitchNegativeX),
                      "a block that is not cut keeps all four seams to ring 1");

        inline constexpr ClippedRect kCornerBlockClip =
            ClipRect(BlockRect(), 0u, 0u, kHalfExtent, kHalfExtent);
        static_assert(kCornerBlockClip.Valid, "half of the block is still on the field");
        static_assert(kCornerBlockClip.QuadsX == 16u, "the half that is inside is 16 cells");
        static_assert(kCornerBlockClip.OriginX == (kHalfExtent - 32.0f),
                      "and starts two cells short of the corner of the field");
        static_assert(kCornerBlockClip.StitchMask == (kStitchNegativeX | kStitchNegativeZ),
                      "the two edges on the field border are not stitched");

        // The coarsest ring from the centre: 32 cells of 128 m is 4 096 m across, so the
        // field cuts it to the 16 cells of 128 m that span -2048 .. +2048 - exactly, and
        // the cut is on the ring's own grid even though the snap (16 m) is not a multiple
        // of 128 m.
        inline constexpr ClippedRect kCentreRing6Clip =
            ClipRect(RingRect(0u), 6u, 6u, 0.0f, 0.0f);
        static_assert(kCentreRing6Clip.Valid, "ring 6 from the centre survives the clip");
        static_assert(kCentreRing6Clip.OriginX == -kHalfExtent,
                      "and is cut exactly at the field border");

        // The rectangles of one ring must tile it exactly once: 4 corners of 64 cells and
        // four middles of 128 cells is 768 cells, which is 32 x 32 minus 16 x 16.
        static_assert((4u * 8u * 8u) + (2u * 16u * 8u) + (2u * 8u * 16u) == 768u,
                      "the eight rectangles of a ring are its 768 cells, no more and no less");
        static_assert((kRingCellsPerSide * kRingCellsPerSide) - (kRingHoleCells * kRingHoleCells) == 768u,
                      "a ring is 32 x 32 minus its 16 x 16 hole");
        static_assert(kMaxRectangles == 57u, "57 draws per frame at most: one block and seven rings of eight");
    }

    class TerrainPass
    {
    public:
        // ---- the clipmap --------------------------------------------------------
        static constexpr u32 kLodCount = TerrainDetail::kLodCount;
        static constexpr u32 kMaxRectangles = TerrainDetail::kMaxRectangles;
        static constexpr f32 kTerrainMetres = TerrainDetail::kTerrainMetres;
        static constexpr f32 kHalfExtent = TerrainDetail::kHalfExtent;
        static constexpr f32 kSnapMetres = TerrainDetail::kSnapMetres;
        static constexpr f32 kCentreSquareMetres = TerrainDetail::kCentreSquareMetres;
        static constexpr f32 kFinestCellMetres = TerrainDetail::kFinestCellMetres;

        static constexpr f32 LodCellMetres(u32 lod) noexcept { return TerrainDetail::LodCellMetres(lod); }
        static constexpr f32 RingHalfMetres(u32 lod) noexcept { return TerrainDetail::RingHalfMetres(lod); }

        // The clipmap and the height field describe the same ground, and this is where the
        // build says so: a field baked over 4 096 m drawn on a 256 m clipmap (or the other
        // way round) is a world whose far half silently does not exist.
        static_assert(TerrainDetail::kTerrainMetres == HeightField::kMetres,
                      "the clipmap's field and the height field's field are the same field");
        static_assert(TerrainDetail::kHalfExtent == HeightField::kHalfMetres,
                      "and the same half-extent");

        // b0: eight 32-bit values of rectangle description, mirrored by TerrainConstants
        // in Terrain.vs.hlsl. Eight and not more because nothing else is needed: the
        // rectangle's origin, its grid, its cell and its stitch mask *are* the geometry.
        // The field bounds are not here - the CPU clips, so the shader never has to.
        static constexpr u32 kRootConstantCount = 8u;

        struct DrawConstants
        {
            u32 QuadsX = TerrainDetail::kRingCellsPerSide;                      // cells along X
            u32 QuadsZ = TerrainDetail::kRingCellsPerSide;                      // cells along Z
            u32 VertexCount = 6u * TerrainDetail::kRingCellsPerSide *
                              TerrainDetail::kRingCellsPerSide;                 // 6 * QuadsX * QuadsZ
            u32 FillMode = 0u;                                                  // 0 solid, 1 wireframe
            f32 CellSize = TerrainDetail::kFinestCellMetres;                    // 2 m .. 2048 m
            f32 OriginX = 0.0f;                                                 // world metres of MinX/MinZ
            f32 OriginZ = 0.0f;
            u32 StitchMask = 0u;                                                // 1:+Z 2:-Z 4:+X 8:-X
        };

        static_assert(sizeof(DrawConstants) == (kRootConstantCount * 4u),
                      "DrawConstants must stay one 32-bit value per root constant");

        // One DrawInstanced: a rectangle of one level's cells, already clipped to the
        // field and already carrying the seam bits the ring rule gives it. The trace and
        // the tests read this list, so "what the CPU decided" is one array and not a
        // re-derivation.
        struct Rect
        {
            f32 OriginX = 0.0f;
            f32 OriginZ = 0.0f;
            f32 CellSize = 0.0f;
            u32 QuadsX = 0u;
            u32 QuadsZ = 0u;
            u32 VertexCount = 0u;
            u32 StitchMask = 0u;
            u32 Lod = 0u;
        };

        // b1: written into the upload ring by the caller every frame.
        //
        // The wave parameters that used to describe the height field here are gone: the
        // ground's shape is a texture now, bound once per draw through root parameter [2]
        // rather than passed as four numbers every frame.
        struct FrameConstants
        {
            f32 ViewProjection[16];     // camera at the origin (RenderCamera::ViewProjection)
            f32 CameraPosition[4];      // absolute world position, w = 1
            f32 BaseColor[4];           // written, and read only by the wireframe lift
        };

        static_assert(sizeof(FrameConstants) == (64u + 16u + 16u),
                      "FrameConstants must match TerrainFrame in Terrain.vs.hlsl");

        // The ground's colour. The pixel shader grades the ground by height now - strait
        // floor, coast, plateau, rock - so this is no longer the colour of the ground: it is
        // the frame block's last spare slot, written every frame so the block cannot carry a
        // previous frame's bytes, and it is what a biome tint or a debug tint would land in.
        static constexpr f32 kBaseColor[3] = { 0.30f, 0.34f, 0.21f };

        // ---- the height field, on the CPU -------------------------------------
        //
        // The grid is 01_Core/Math/HeightField.h: 2048 x 2048 R32_FLOAT over the same
        // 4 096 m the rings cover, baked by 05_AssetCooker. The CPU keeps a copy of exactly
        // the bytes that were uploaded (LoadHeightmap() reads them, the upload sends the same
        // buffer), so this is not a second description of the ground - it is the same one:
        //
        //   * bilinear, CLAMP, at the same texel centres the GPU's linear sampler uses,
        //     which is what makes a camera placed 2 m above SampleHeight() actually stand
        //     2 m above the ground the vertex shader draws;
        //   * static, because the field is a property of the process and not of one pass:
        //     --terrain-lod-test builds TerrainPass on the stack, three times over, and a
        //     16 MiB member would be a 16 MiB stack frame per pass.
        //
        // Before any pass has loaded a file this returns the base field the cooker bakes,
        // so the tests get a sensible ground on a machine with no cooked assets at all.
        static f32 SampleHeight(f64 x, f64 z) noexcept;

        // Reads a cooked world.heightmap.bin into that grid. False (with the reason in
        // LastHeightmapProblem()) when the file is missing, truncated, or not this format;
        // the grid then holds the base field, so a caller that ignores the result still
        // draws ground.
        static bool LoadHeightmap(const wchar_t* path) noexcept;
        static const wchar_t* LastHeightmapProblem() noexcept;
        static bool HeightmapFromFile() noexcept;
        static f32 HeightmapMinMetres() noexcept;
        static f32 HeightmapMaxMetres() noexcept;

        TerrainPass() noexcept = default;
        ~TerrainPass() noexcept { Shutdown(); }

        TerrainPass(const TerrainPass&) = delete;
        TerrainPass& operator=(const TerrainPass&) = delete;

        // Builds the root signature and *both* pipeline states. Both are created here
        // rather than lazily on the first 'G': a PSO that is only ever built when a
        // key is pressed is a PSO the CI never validates, and the debug layer would
        // only see it on a machine with a human at the keyboard.
        //
        // `bindlessHeap` receives the height field's shader resource view and `uploadQueue`
        // is what the one-off texture upload is submitted to (load time only, exactly like
        // the unit cube's vertex upload). `heightmapPath` is the cooked blob; when it is
        // null, missing, or malformed the base field is baked into the same texture, so the
        // draw always has a valid t1 to read and never needs a branch.
        bool Initialize(ID3D12Device* device,
                        const ShaderCache& shaders,
                        Rhi::RootSignature::BindingMode mode,
                        DXGI_FORMAT renderTargetFormat,
                        DXGI_FORMAT depthStencilFormat,
                        Rhi::BindlessHeap& bindlessHeap,
                        ID3D12CommandQueue* uploadQueue,
                        const wchar_t* heightmapPath = nullptr,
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
        // Auto is the default and it is the clipmap: eight concentric rings around the
        // camera, rebuilt per frame from one snapped centre, with the base level decided by
        // the altitude bias below.
        //
        // '1'..'4' *pin* that base level: the rings stay, the centre stays on the camera,
        // but the block under it is drawn at level 0..3 instead of at the level the altitude
        // asked for. That is what pinning means in a 4 km world - pinning "one level over
        // the whole field" was the old meaning, and over 4 096 m a uniform level 0 grid is
        // 2 048 x 2 048 quads, i.e. 25 million vertices for one diagnostic. The pinned base
        // is the same measurement (which level the ground starts at, and what that costs)
        // at a scale the world can afford.
        //
        // 'L' hands the base back to the altitude. Pinning is refused outside 0..3 rather
        // than clamped: a silent clamp would turn a typo in a CI argument into a run that
        // measured a different stack than it named.
        bool SetLod(u32 lod) noexcept;
        u32 PinnedLod() const noexcept { return m_PinnedLod; }

        void SetAutoLod(bool autoLod) noexcept { m_AutoLod = autoLod; }
        bool AutoLod() const noexcept { return m_AutoLod; }

        // ---- the altitude bias -------------------------------------------------
        //
        // In auto mode the ring stack starts at `BaseLodOffset()` levels above 0, decided by
        // how far the camera is above the ground under it: 0 under 40 m, 1 under 90, 2 under
        // 180, 3 above that. Two runs of the same camera always agree - the level is a
        // function of the altitude, not of where the camera has been.
        //
        // Pinned base levels ('1'..'4') replace it: the altitude is still measured and
        // reported, but the stack starts where the key says. So this is the offset *in
        // force* - the altitude's when auto, the pinned one otherwise - and the trace can
        // print it before the next frame has rebuilt anything.
        u32 BaseLodOffset() const noexcept { return m_BaseLodOffset; }
        f32 AltitudeMetres() const noexcept { return m_AltitudeMetres; }
        f32 GroundMetres() const noexcept { return m_GroundMetres; }

        static constexpr u32 kMaxLod = TerrainDetail::kMaxLod;

        // Rebuilds the rectangle list from the camera position. O(rectangles), no
        // allocation, no search: the ring a rectangle belongs to decides its cell, its
        // position and its stitch mask, and the only per-frame state is the snapped
        // centre. Cheap enough to run every frame, which is what the clipmap exists for.
        //
        // `cameraWorldPosition` is RenderCamera::WorldPosition(), the eye of the frame
        // being recorded: only X and Z are used, and only through SnapCentre. Nothing
        // here reads a fixed reference point of the ground - and the position is kept
        // (LodCameraX/Y/Z) so the trace can print the one that was actually used.
        void UpdateLods(const f32 cameraWorldPosition[3]) noexcept;

        // ---- what the last update decided ---------------------------------------
        u32 RectCount() const noexcept { return m_RectCount; }
        const Rect& GetRect(u32 index) const noexcept
        {
            return m_Rects[(index < m_RectCount) ? index : 0u];
        }
        // Indexed by *level*, 0..kMaxLod: with the altitude bias the rings carry levels
        // 2..5 or 3..6, and the histogram has to be able to say so.
        u32 QuadsAtLod(u32 lod) const noexcept { return (lod <= kMaxLod) ? m_QuadsAtLod[lod] : 0u; }
        u32 RectanglesAtLod(u32 lod) const noexcept { return (lod <= kMaxLod) ? m_RectsAtLod[lod] : 0u; }
        u32 QuadCount() const noexcept { return m_QuadsDrawn; }
        u32 VertexCount() const noexcept { return m_VerticesDrawn; }
        u32 TriangleCount() const noexcept { return m_TrianglesDrawn; }

        // How many rectangle edges carry a seam bit: the fixed 2:1 seams between a ring and
        // the one outside it. Reported rather than assumed - a ring that forgot its mask
        // draws a crack, and a ring that stitched an internal edge draws a dent.
        u32 StitchedEdgeCount() const noexcept { return m_StitchedEdges; }

        // The snapped centre the rings are built around, in world metres.
        f32 CentreX() const noexcept { return m_CentreX; }
        f32 CentreZ() const noexcept { return m_CentreZ; }

        // True when the camera is inside the LOD 0 block - which is the property the
        // snapping exists for, so it is reported instead of being taken for granted.
        bool CameraOverCentreBlock() const noexcept { return m_CameraOverBlock; }

        // The camera the rectangles were computed from - the frame's render eye, kept only
        // so the trace can print it. If this ever disagreed with the camera the frame was
        // drawn from, the rings would describe a viewpoint nobody is looking through.
        f32 LodCameraX() const noexcept { return m_LodCamera[0]; }
        f32 LodCameraY() const noexcept { return m_LodCamera[1]; }
        f32 LodCameraZ() const noexcept { return m_LodCamera[2]; }

        // The level the ground is drawn at a world position: the finest ring containing it.
        // The trace's level map and the tests both ask this question, and it is the same
        // arithmetic the rectangles are built from (see TerrainDetail::LevelCovering).
        u32 LevelAt(f32 x, f32 z) const noexcept;

        // Fills a caller-provided ring allocation with one frame's b1 block. Static
        // because the memory is the caller's: the ring belongs to SceneRenderer, and
        // a pass that owned a fence-free pointer into it would be a lifetime bug
        // waiting for the first resize.
        static void WriteFrameConstants(void* destination,
                                        const f32 viewProjection[16],
                                        const f32 cameraPosition[3]) noexcept;

        // Records the draws: one instanceless DrawInstanced per rectangle, each preceded by
        // its own eight root constants. `frameConstantsGpu` must point at a block written
        // by WriteFrameConstants() and allocated from the frame's upload window. No
        // barriers: the ground reads nothing and writes only the render target and the
        // depth buffer, which are already in their target states.
        bool Record(ID3D12GraphicsCommandList* commandList,
                    D3D12_GPU_VIRTUAL_ADDRESS frameConstantsGpu) noexcept;

        // HRESULT of whichever creation call failed last (S_OK after success).
        long LastResult() const noexcept { return m_LastResult; }

    private:
        void AppendRect(const TerrainDetail::ClippedRect& clipped, u32 lod) noexcept;
        void RefreshCounters() noexcept;

        // The world height field on the GPU: an R32_FLOAT texture, and the one-descriptor
        // table (the bindless heap slot) root parameter [2] points at. The sampler is not
        // here - it is static in the root signature.
        bool CreateHeightmapTexture(ID3D12Device* device,
                                    ID3D12CommandQueue* uploadQueue,
                                    Rhi::BindlessHeap& bindlessHeap,
                                    const wchar_t* path) noexcept;

        Rhi::RootSignature m_RootSignature;
        Rhi::PipelineState m_Solid;
        Rhi::PipelineState m_Wireframe;
        ID3D12Resource* m_HeightmapTexture = nullptr;
        D3D12_GPU_DESCRIPTOR_HANDLE m_HeightmapTable = {};
        u32 m_HeightmapSlot = 0u;
        Rhi::BindlessHeap* m_BindlessHeap = nullptr;    // borrowed: the slot is released on Shutdown
        bool m_Enabled = true;
        bool m_WireframeEnabled = false;

        bool m_AutoLod = true;
        u32 m_PinnedLod = 0;

        Rect m_Rects[kMaxRectangles] = {};
        u32 m_RectCount = 0;
        u32 m_RectsAtLod[kMaxLod + 1u] = {};
        u32 m_QuadsAtLod[kMaxLod + 1u] = {};
        u32 m_QuadsDrawn = 0;
        u32 m_VerticesDrawn = 0;
        u32 m_TrianglesDrawn = 0;
        u32 m_StitchedEdges = 0;

        f32 m_CentreX = 0.0f;
        f32 m_CentreZ = 0.0f;
        bool m_CameraOverBlock = false;
        u32 m_BaseLodOffset = 0u;
        f32 m_AltitudeMetres = 0.0f;
        f32 m_GroundMetres = 0.0f;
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
                  "points away from the viewer, and a rectangle that faces down is one culled away");
}
