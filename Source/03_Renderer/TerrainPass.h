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
// TerrainPass.h - the terrain: a clipmap of nested rings, each on its own snap grid,
// stitched without a single T-junction, a height grading, two PSOs.
//
// What it is: 4 096 m x 4 096 m of ground centred on the world origin, displaced by the
// cooked world height field (a 2048 x 2048 R32_FLOAT texture the asset cooker bakes - a
// generated archipelago when there is no user file - sampled once per vertex), shaded by
// height in Terrain.ps.hlsl, and the same geometry drawn as a wireframe when the user
// presses 'G'. The ground is not a grid of patches; it is nine nested square rings around
// the camera (geometry clipmaps), each snapped to its own grid:
//
//   LOD 0  0.5 m cells     32 m x    32 m   solid block around the camera
//   LOD 1    1 m cells     64 m x    64 m   hollow frame around the block
//   LOD 2    2 m cells    128 m x   128 m   hollow frame around the first
//   LOD 3    4 m cells    256 m x   256 m   hollow frame around the second
//   LOD 4    8 m cells    512 m x   512 m
//   LOD 5   16 m cells   1024 m x  1024 m
//   LOD 6   32 m cells   2048 m x  2048 m
//   LOD 7   64 m cells   4096 m x  4096 m   ... out to the horizon at 4 km
//   LOD 8  128 m cells   8192 m x  8192 m       only used from a corner of the field
//
// Every ring snaps the camera to 2 * its *own* cell - the block to 1 m, ring 1 to 2 m, ring
// 8 to 256 m - and every ring is drawn at level (ring + base), where the base is 0..5
// decided by how far the camera is above the ground (the altitude bias, 20/45/90/160/280 m)
// or pinned by '1'..'4'. Nine rings on one shared grid was the first design, and it made
// the 64 m and 128 m rings move a metre at a time: their vertices slid across the ridges under a walking
// camera (the far mountains "swam"). A ring snapped to two of its own cells sits on a
// *fixed* lattice instead: its vertices are world positions it already had until the camera
// has walked one whole 2 * cell, which is 256 m for the outermost ring.
//
// The hole of a ring is the square of the ring inside it, centred on *that* ring's snapped
// centre (Losasso & Hoppe). The neighbour snaps to one of our cells and we snap to two, so
// the two centres are at most one cell apart and the hole is the same 32 x 32 square moved
// by -1, 0 or +1 cell - which is why RingRect takes a hole offset and why the rectangle's
// first cell (CellOffsetX/Z) travels as a root constant. Every ring's outer square is its
// neighbour's inner square by construction, so the seam is still a fixed 2:1 edge rather
// than a search: over the outer part of each ring the odd vertices fade from their exact
// height onto the coarse ring's segments, measured from the *live camera*, and nothing else
// in the mesh is stitched. The fade is Terrain.vs.hlsl's morphFactor, and measuring it from
// the camera rather than from the snapped centre is what makes it a wave that slides with
// the player instead of a step that arrives when the ring jumps: the fade covers everything
// from 14 cells inside the ring's edge to 2 cells inside it, so the edge itself is always
// fully morphed and the surface a ring hands to its neighbour is the same at every instant.
//
// Why it is worth having:
//   * the whole structure is arithmetic on the CPU - at most 65 rectangles of one to four
//     numbers each, no neighbour search, no per-patch state - and it is provable: the
//     rectangles tile the field exactly once (see the tests), every ring centre is a
//     multiple of that ring's 2 * cell (so each ring's grid holds still), and the seam mask
//     of a rectangle is a function of its ring alone;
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
// border is not a grid line for the coarse rings (128 m cells do not divide 2048, and each
// ring has its own snapped centre anyway), so the cut is rounded *outward* to the ring's own
// grid instead:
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
    // One ring, in cell units, is the same shape at every level: a 64 x 64 cell square
    // with a 32 x 32 cell hole in the middle. The cell doubles per level, so the ring's
    // outer square doubles too - 32, 64, 128 ... 8 192 m - and the hole of a ring is
    // exactly the outer square of the ring inside it. That is the whole structure:
    //
    //   ring lod: outer half = 32 cells of LodCellMetres(lod) = 16 * 2^lod metres
    //             hole  half = 16 cells of LodCellMetres(lod) =  8 * 2^lod metres
    //
    // Nine levels, half a metre under the camera out to 128 m on the horizon, because the
    // world is 4 096 m across: level r's square has to reach 16 * 2^r >= 2 048 m from any
    // legal centre, so the last one is r = 8. Level 8 is normally seen as a thin frame
    // hugging the field border, and it is what makes a camera pinned into a corner of the
    // field still find a ring over the far half of the ground.
    //
    // Why half-metre cells: at 2 m per cell the near ground was a 64 m block whose four
    // corners were all anyone could see of a 2 m height field, and the archipelago read as
    // a toy - the geometry was coarser than the data it displaced. The block is now 64 x 64
    // *cells* of 0.5 m (32 m across, the same physical size), so the near field is sixteen
    // times denser in each direction, and every ring around it doubles from there. The
    // world costs about five times the triangles (57 k instead of 11 k at the ground), which
    // is still a rounding error next to the streamed world's indirect draws.
    //
    // The centre is snapped to 2 * LodCellMetres(base) - 1 m on the ground, 2/4/8 m as the
    // altitude bias lifts the stack. That is the *smallest* grid on which the block's cells
    // stay aligned (two block cells) and every ring boundary that matters moves by a whole
    // number of its own cells, so walking does not swim the ground under the camera. The
    // coarser rings are cut to their own grids by ClipRect rather than assuming the field
    // border is on the snap grid - see the comment there.
    namespace TerrainDetail
    {
        constexpr u32 kLodCount = 9u;               // level 0 plus eight rings
        constexpr f32 kTerrainMetres = 4096.0f;     // the whole ground, at every level
        constexpr f32 kHalfExtent = kTerrainMetres * 0.5f;
        constexpr f32 kFinestCellMetres = 0.5f;
        constexpr u32 kVerticesPerQuad = 6u;        // two triangles, no index buffer
        constexpr u32 kTrianglesPerQuad = 2u;       // A C B | B C D

        // What one rectangle actually submits: the clipped surface plus one ring of
        // skirt quads on every side - (QuadsX + 2) x (QuadsZ + 2) in all, the outer
        // ring being the vertical curtain that hangs from the rectangle's own edge and
        // closes a seam. VertexCount and the draw are counted with this; the trace's
        // "quads" line keeps counting the surface alone, because that number describes
        // the clipmap's structure rather than the draw's cost.
        constexpr u32 DrawnQuads(u32 quadsX, u32 quadsZ) noexcept
        {
            return (quadsX + 2u) * (quadsZ + 2u);
        }

        // The skirt's drop below a rectangle's edge, in metres. Terrain.vs.hlsl
        // computes max(4, CellSize * 0.5) for the very same value - the shader cannot
        // include this header, so the formula lives in both places and this comment is
        // what ties them together. The frustum box needs it too: a rectangle whose
        // curtain is the only thing left on screen at an edge of the view must not be
        // culled, or its absence is a black rectangle of background.
        constexpr f32 SkirtDepthMetres(f32 cellSize) noexcept
        {
            const f32 half = cellSize * 0.5f;
            return (half > 4.0f) ? half : 4.0f;
        }

        // The ring, in cells: the outer square is 64 cells across, the hole 32.
        constexpr u32 kRingCellsPerSide = 64u;
        constexpr u32 kRingHoleCells = 32u;
        constexpr f32 kCentreSquareMetres = kFinestCellMetres * static_cast<f32>(kRingCellsPerSide);
        // 32 m: the block around the camera, at 0.5 m cells.

        // ---- the snap -----------------------------------------------------------
        //
        // 2 * the *ring's own* cell, and every ring has its own: 1 m for the block of 0.5 m
        // cells, 2 m for ring 1 at 1 m, 256 m for ring 8 at 128 m. One grid for the whole
        // stack - what this code did first - is wrong in a way that only shows up on a GPU:
        // the block's 1 m grid moved the 64 m and 128 m rings by a metre per step too, so
        // the far mountains swam under the camera while their cells stayed the same size.
        // Snapping each ring to two of its own cells means a ring's vertex lattice is a
        // *fixed* set of world positions: a 128 m ring moves once per 256 m of walking, and
        // between moves every vertex sits at the same world coordinate it sat at before.
        //
        // Two cells rather than one because the morph ramp needs the whole cell step to
        // complete: at the moment a ring jumps by 2 * cell the ramp is already at 1.0, so the
        // jump lands on the surface the ring outside it draws.
        //
        // The hole of ring r is the square of ring r - 1, centred on *its* snapped centre.
        // That is the whole of the Losasso-Hoppe trick: independent centres, and a hole that
        // follows the neighbour instead of the ring, so the two squares still meet exactly.
        // Because ring r - 1 snaps to 1 * cell_r and ring r snaps to 2 * cell_r, the two
        // centres differ by at most one cell of ring r - so the hole is always the same
        // 32 x 32 square, moved by -1, 0 or +1 cell.
        constexpr f32 kSnapMetres = 2.0f * kFinestCellMetres;

        // ---- the altitude bias --------------------------------------------------
        //
        // On the ground the clipmap starts at LOD 0 - 0.5 m cells, 4 096 quads directly
        // under the camera. From 20 m up that is detail nobody can see, and it is most of
        // the terrain's triangles. So the whole ring stack shifts by `baseLodOffset` levels:
        // ring i is drawn at level i + offset, which makes the block under the camera
        // coarser and every ring around it coarser by the same factor. The structure does
        // not change - the rings are still 64 x 64 cells with a 32 x 32 hole, adjacent
        // rings are still exactly 2:1, and the seam is still the ring's own property - only
        // the level index moves, so a ring that used to be 0.5 m cells is 1, 2 or 4 m.
        //
        // The bias has six bands (0..5), so the highest level a ring can carry is
        // (kLodCount - 1) + 5 = 13, i.e. 4 096 m cells. `kLodCount` stays 9 because it
        // counts *rings*, and the bias moves which levels they are drawn at. Six bands
        // because four were too gentle: a camera 300 m up was still drawing 4 m cells
        // under itself, and the point of gaining altitude is to stop paying for ground
        // the eye cannot resolve.
        constexpr u32 kMaxAltitudeOffset = 5u;
        constexpr u32 kMaxLod = (kLodCount - 1u) + kMaxAltitudeOffset;     // 13

        // Altitude where the base level steps down - measured from the ground under the
        // camera (max(0, camY - height)), not from y = 0. The first two steps are close
        // together because the finest cells are worthless almost immediately; the later
        // ones stretch because past 90 m every band is already coarser than a glance
        // resolves.
        constexpr f32 kAltitudeLod1Metres = 20.0f;
        constexpr f32 kAltitudeLod2Metres = 45.0f;
        constexpr f32 kAltitudeLod3Metres = 90.0f;
        constexpr f32 kAltitudeLod4Metres = 160.0f;
        constexpr f32 kAltitudeLod5Metres = 280.0f;

        static_assert(kMaxAltitudeOffset == 5u, "the bias has six bands: 0 through 5");

        // The snap a given base level uses: 2 * LodCellMetres(base). Declared here because
        // it reads kMaxAltitudeOffset; every caller below is later still.
        constexpr f32 SnapMetres(u32 baseLodOffset) noexcept
        {
            const u32 base = (baseLodOffset <= kMaxAltitudeOffset) ? baseLodOffset
                                                                   : kMaxAltitudeOffset;
            return 2.0f * kFinestCellMetres * static_cast<f32>(1u << base);
        }

        // The offset a given altitude above the ground asks for. Hard steps, no hysteresis:
        // the level is a function of the camera, so two runs of the same camera always
        // agree. A camera hovering exactly on a threshold flips between two resolutions,
        // which is visible and harmless now that every boundary morphs; a NaN altitude (a
        // broken camera) falls through to 0, the finest level, rather than to the coarsest.
        constexpr u32 LodOffsetForAltitude(f32 altitudeMetres) noexcept
        {
            if (!(altitudeMetres >= kAltitudeLod1Metres)) return 0u;
            if (altitudeMetres < kAltitudeLod2Metres) return 1u;
            if (altitudeMetres < kAltitudeLod3Metres) return 2u;
            if (altitudeMetres < kAltitudeLod4Metres) return 3u;
            if (altitudeMetres < kAltitudeLod5Metres) return 4u;
            return 5u;
        }

        // Stitch bits, mirrored by the constants in Terrain.vs.hlsl. The name is the
        // direction of the *neighbour*: kStitchPositiveZ means "the ring at +Z is
        // coarser than I am". In the shader they carry both jobs: on the boundary line
        // they force the hard average - an odd edge vertex becomes the midpoint of its
        // two even neighbours, whatever the morph factor says - and inside the ring the
        // geomorph ramp carries the transition continuously. The CPU counts them, and
        // the tests prove them: one bit per ring boundary that has to join the coarser
        // ring exactly.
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

        // The snap of the ring drawn at `lod`: two of its cells. Declared here, after kMaxLod
        // and next to the cell it doubles, because it reads both - a snap that read kMaxLod
        // before it existed was a C2065 waiting to happen once already.
        constexpr f32 RingSnapMetres(u32 lod) noexcept
        {
            return 2.0f * LodCellMetres(lod);
        }

        // Half the side of `lod`'s outer square, in metres: 16, 32, 64 ... 4 096 on the
        // ground, and 8 192 once the altitude bias has shifted the stack up.
        constexpr f32 RingHalfMetres(u32 lod) noexcept
        {
            const u32 clamped = (lod <= kMaxLod) ? lod : kMaxLod;
            return (kCentreSquareMetres * 0.5f) * static_cast<f32>(1u << clamped);
        }

        // ---- the morph ramp ------------------------------------------------------
        //
        // Every ring fades into the surface of the ring outside it, and the fade is
        // measured from the *live camera*, not from the snapped centre. That is the second
        // half of the Losasso & Hoppe morph, and it is what a snapped centre cannot give:
        // the centre stands still for a whole 2 * cell and then jumps, so a ramp measured
        // from it changes only at the jump, and the ground changes shape all at once.
        // Measured from the camera the ramp slides with the player, one frame at a time.
        //
        // The two numbers below are metres of Chebyshev distance from the camera, and they
        // are per-rectangle root constants (`outer` is the ring's own half extent):
        //
        //   MorphStartMetres  outer - 14 * cell   where the fade begins
        //   MorphEndMetres    outer -  2 * cell   where it is complete
        //
        // Why 14 and 2, in the terms the geometry is in: a ring's hole is half its width, so
        // the hole's edge is at outer / 2 = 16 cells, and the camera is at most one cell from
        // the ring's centre (the snap is two cells). So every vertex on the hole's boundary is
        // at most 16.5 cells from the camera and every vertex on the ring's outer boundary is
        // at least 31 cells from it. A ramp that starts at 18 cells and ends at 30 therefore
        // touches neither edge, and ends a whole cell before the outer edge is reachable - so
        // the edge is *always* fully morphed, whatever the camera does, including the instant
        // the ring jumps. `RampClearsBothEdges` below is that argument as a compile-time
        // check for all twelve levels.
        //
        // Between those two distances every odd vertex blends from its exact height to the
        // value the coarse grid would give it, which is what makes the transition continuous
        // in space; measuring from the camera makes it continuous in time as well.
        constexpr f32 kMorphStartCells = 14.0f;
        constexpr f32 kMorphEndCells = 2.0f;

        struct MorphRamp
        {
            f32 Start;
            f32 End;
        };

        constexpr MorphRamp RampForRing(u32 lod) noexcept
        {
            const f32 outer = RingHalfMetres(lod);
            const f32 cell = LodCellMetres(lod);
            return MorphRamp{ outer - (kMorphStartCells * cell), outer - (kMorphEndCells * cell) };
        }

        // The ramp cannot touch either edge of the ring, for any level and any camera
        // position inside the ring's snap cell. Written out rather than asserted in prose:
        // a hole edge that climbs above the ramp start, or an outer edge that dips below its
        // end, is a visible crease that only appears on a GPU when the camera is at the wrong
        // end of its cell.
        constexpr bool RampClearsBothEdges() noexcept
        {
            for (u32 lod = 0u; lod <= kMaxLod; ++lod)
            {
                const MorphRamp ramp = RampForRing(lod);
                const f32 cell = LodCellMetres(lod);
                const f32 half = RingHalfMetres(lod);
                // The hole is half the ring wide, so its edge is half / 2 from the centre;
                // the camera is one whole cell from that centre at worst, and the outer edge
                // is the other way round.
                if (ramp.Start < ((half * 0.5f) + cell)) return false;
                if (ramp.End > (half - cell)) return false;
            }
            return true;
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

        // The eight rectangles a ring is made of - four corners and four middle pieces -
        // chosen so that every edge of every rectangle is one of exactly three things: the
        // ring's outer perimeter (morphed), the hole's boundary (never morphed: the *finer*
        // ring fades to us), or an internal edge shared with another rectangle of the same
        // ring (never morphed, same cell size).
        //
        // The hole is not centred on this ring's own centre: it is the parent ring's square,
        // centred on the parent's snapped centre, which is up to one cell away. So the hole
        // is a 32 x 32 square that can sit at -1, 0 or +1 cells on either axis, and the four
        // bands around it change size by a cell each - the eight rectangles still tile the
        // ring exactly (64 x 64 minus 32 x 32 = 3 072 cells), which the static_asserts below
        // check for every one of the nine offsets.
        //
        // Cell origins are no longer all even: an offset hole moves a rectangle's origin by
        // one cell, so a local cell index's parity says nothing about the ring's grid. The
        // shader takes parity from the world position instead - round(world / cell), always
        // an integer because every centre is clamped onto its own lattice (SnapToGrid) -
        // while CellOffsetX/Z keep travelling in the root constants as the rectangle's
        // ring-local origin.
        constexpr RectCells RingRect(u32 index, i32 holeOffsetX, i32 holeOffsetZ) noexcept
        {
            constexpr i32 kOuter = 32;      // kRingCellsPerSide / 2
            constexpr i32 kHole = 16;       // kRingHoleCells / 2

            const i32 left = -kHole + holeOffsetX;          // hole's minimum corner
            const i32 bottom = -kHole + holeOffsetZ;
            const i32 right = left + static_cast<i32>(kRingHoleCells);
            const i32 top = bottom + static_cast<i32>(kRingHoleCells);

            switch (index % 8u)
            {
            case 0u: return RectCells{ -kOuter, -kOuter, static_cast<u32>(left + kOuter),
                                       static_cast<u32>(bottom + kOuter),
                                       kStitchNegativeX | kStitchNegativeZ };
            case 1u: return RectCells{ left, -kOuter, kRingHoleCells,
                                       static_cast<u32>(bottom + kOuter), kStitchNegativeZ };
            case 2u: return RectCells{ right, -kOuter, static_cast<u32>(kOuter - right),
                                       static_cast<u32>(bottom + kOuter),
                                       kStitchPositiveX | kStitchNegativeZ };
            case 3u: return RectCells{ -kOuter, bottom, static_cast<u32>(left + kOuter),
                                       kRingHoleCells, kStitchNegativeX };
            case 4u: return RectCells{ right, bottom, static_cast<u32>(kOuter - right),
                                       kRingHoleCells, kStitchPositiveX };
            case 5u: return RectCells{ -kOuter, top, static_cast<u32>(left + kOuter),
                                       static_cast<u32>(kOuter - top),
                                       kStitchNegativeX | kStitchPositiveZ };
            case 6u: return RectCells{ left, top, kRingHoleCells,
                                       static_cast<u32>(kOuter - top), kStitchPositiveZ };
            default: return RectCells{ right, top, static_cast<u32>(kOuter - right),
                                       static_cast<u32>(kOuter - top),
                                       kStitchPositiveX | kStitchPositiveZ };
            }
        }

        // LOD 0 is a solid block, not a frame: the same 64 x 64 cell square with no hole,
        // and all four of its sides are boundaries against ring 1.
        constexpr RectCells BlockRect() noexcept
        {
            return RectCells{ -32, -32, kRingCellsPerSide, kRingCellsPerSide,
                              kStitchPositiveZ | kStitchNegativeZ | kStitchPositiveX | kStitchNegativeX };
        }

        constexpr u32 kRingRectangles = 8u;
        constexpr u32 kMaxRectangles = 1u + ((kLodCount - 1u) * kRingRectangles);

        // The cells the eight rectangles of one ring cover, for one hole offset. Every
        // offset has to come to the same 3 072: the hole moves, it does not change size, and
        // a ring that covered one cell twice would draw a seam inside itself.
        constexpr u32 RingCellsAt(i32 holeOffsetX, i32 holeOffsetZ) noexcept
        {
            u32 cells = 0u;
            for (u32 index = 0u; index < kRingRectangles; ++index)
            {
                const RectCells rect = RingRect(index, holeOffsetX, holeOffsetZ);
                cells += rect.QuadsX * rect.QuadsZ;
            }
            return cells;
        }

        // The smallest rectangle of a ring, for one offset: 15 x 15 for a corner when the
        // hole has moved a cell towards it. Nothing may come out degenerate.
        constexpr u32 RingSmallestRect(i32 holeOffsetX, i32 holeOffsetZ) noexcept
        {
            u32 smallest = 0xFFFFFFFFu;
            for (u32 index = 0u; index < kRingRectangles; ++index)
            {
                const RectCells rect = RingRect(index, holeOffsetX, holeOffsetZ);
                if (rect.QuadsX < smallest) smallest = rect.QuadsX;
                if (rect.QuadsZ < smallest) smallest = rect.QuadsZ;
            }
            return smallest;
        }

        // The ring centre: the camera snapped down to the base level's snap grid, and kept
        // inside the field so the squares stay symmetric around the ground rather than
        // around a point that is not on it. Both parts are exact in f32: the field is
        // 4 096 m and the snap is 1..8 m, so every sum and difference is an integer.
        // Round to the nearest integer, symmetrically. Not static_cast<i32>(x + 0.5f): that
        // truncates toward zero and would round -7.75 down to -7 while rounding +7.75 up to
        // 8, i.e. the two halves of the field would snap differently by one cell.
        // |v| without <cmath>, so the header stays free of a translation unit's macros.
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

        // How far the hole of ring `lod` sits from this ring's centre, in cells: the parent
        // ring snapped to one of *our* cells, we snapped to two of them, so the difference is
        // 0 or exactly one cell. Clamped to that range rather than trusted: a centre that
        // hit the field's clamp on one ring and not the other would otherwise be able to ask
        // for a hole the ring cannot have.
        constexpr i32 HoleOffsetCells(f32 parentCentre, f32 ringCentre, f32 cell) noexcept
        {
            const i32 cells = RoundToInt((parentCentre - ringCentre) / cell);
            if (cells > 1) return 1;
            if (cells < -1) return -1;
            return cells;
        }

        // One grid, one rule: round to the nearest multiple of `snap`, then keep the result
        // inside the field - and on the grid. Clamping to +-kHalfExtent directly would park
        // a centre at 2 048 m whether or not `snap` divides it, and a centre off its own
        // lattice breaks two things at once: the world-aligned parity the vertex shader
        // reads as round(world / cell) stops being an integer, and the hole of the ring
        // around it stops landing exactly on the ring inside it. The largest multiple of
        // `snap` inside the field is the honest clamp, and it is exact in f32 for every
        // snap the stack uses - the field is 4 096 m and the snaps are powers of two.
        constexpr f32 SnapToGrid(f32 metres, f32 snap) noexcept
        {
            const f32 snapped = static_cast<f32>(RoundToInt(metres / snap)) * snap;
            const f32 limit = static_cast<f32>(FloorToInt(kHalfExtent / snap)) * snap;
            if (snapped < -limit) return -limit;
            if (snapped > limit) return limit;
            return snapped;
        }

        // The block's centre - and, because the block is ring 0, the centre the trace, the
        // maps and the near grid are anchored on.
        constexpr f32 SnapCentre(f32 metres, u32 baseLodOffset) noexcept
        {
            return SnapToGrid(metres, SnapMetres(baseLodOffset));
        }

        // Any other ring's centre: its own 2 * cell grid, not the block's.
        constexpr f32 SnapRingCentre(f32 metres, u32 lod) noexcept
        {
            return SnapToGrid(metres, RingSnapMetres(lod));
        }

        // Whether ring `lod`'s outer square contains the point, the square being centred on
        // that ring's own snapped centre.
        constexpr bool RingContains(f32 x, f32 z, f32 centreX, f32 centreZ, u32 lod) noexcept
        {
            const f32 half = RingHalfMetres(lod);
            return (Abs(x - centreX) <= half) && (Abs(z - centreZ) <= half);
        }

        // The finest ring whose square contains a point - the ring that draws the ground
        // there. The squares are *not* concentric any more: each is centred on its own
        // snapped centre. They still nest exactly, because ring r - 1's square is ring r's
        // hole (same centre, same half-extent), so "the smallest square containing the
        // point" still names exactly one ring per point - which is what the coverage test
        // counts and what the level map prints.
        //
        // Returns the *ring*, 0..8; the level it is drawn at is ring + baseLodOffset, so
        // with the altitude bias the answer is still "which ring".
        constexpr u32 LevelCovering(f32 x, f32 z, const f32* centreX, const f32* centreZ,
                                    u32 baseLodOffset = 0u) noexcept
        {
            for (u32 ring = 0; (ring + 1u) < kLodCount; ++ring)
            {
                if (RingContains(x, z, centreX[ring], centreZ[ring], ring + baseLodOffset)) return ring;
            }
            return kLodCount - 1u;
        }

        // The same question asked of a camera instead of a list of centres: every ring
        // snapped from the same position. Used by the constexpr proofs below, and by the
        // tests that want to know the answer without a TerrainPass.
        constexpr u32 LevelCoveringOfCamera(f32 x, f32 z, f32 cameraX, f32 cameraZ,
                                            u32 baseLodOffset = 0u) noexcept
        {
            for (u32 ring = 0; (ring + 1u) < kLodCount; ++ring)
            {
                const u32 lod = ring + baseLodOffset;
                if (RingContains(x, z, SnapRingCentre(cameraX, lod), SnapRingCentre(cameraZ, lod), lod))
                {
                    return ring;
                }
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
            // Where the kept rectangle's first vertex sits in *this ring's* cell grid,
            // measured from the ring's own centre: the clip can move the first cell, so the
            // shader cannot recover this from the origin without dividing floats.
            i32 FirstCellX;
            i32 FirstCellZ;
        };

        // Clip one rectangle to the field [-2048, +2048] and fix its stitch mask.
        //
        // The clip works in *cell indices*, not in metres, and rounds outward: the first
        // cell kept is the one whose span still contains -2048, the last is the one that
        // contains +2048. Two consequences, both deliberate:
        //
        //   * every vertex of a clipped rectangle is still centre + k * cell, i.e. on this
        //     ring's own grid, whatever the snap and the cell size. The snap is 2 cells of
        //     the *base* level, which is not a multiple of the coarser cells, so this is
        //     the property that makes the outer rings clip cleanly at all;
        //   * the rectangle may hang over the border by less than one cell instead of
        //     stopping short of it. Stopping short would be a hole in the ground at the
        //     rim - the one failure the coverage test cannot forgive - where hanging over
        //     is a rim of stretched, clamped samples over deep water, which the generator
        //     puts at every edge of the field on purpose.
        //
        // Three things happen to the stitch mask here, and each one is a rule:
        //   * an edge that falls outside the field loses its bit - there is no coarser
        //     ring outside the ground to morph to;
        //   * an edge that sits exactly on the border loses its bit: the ground beyond it
        //     is outside the field, so it is not drawn;
        //   * an edge that survives inside the field keeps its bit, which is the ring's
        //     outer perimeter - the fixed 2:1 boundary, no neighbour search involved.
        // `ring` decides whether there is a coarser ring to stitch to; `lod` decides how
        // big a cell is. They are not the same number: the outermost ring is still ring 8
        // (no coarser neighbour, no stitch bit) even when the altitude bias draws it at
        // level 11.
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
                return ClippedRect{ false, 0.0f, 0.0f, 0u, 0u, 0u, 0, 0 };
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
                                mask, firstX, firstZ };
        }

        static_assert(kCentreSquareMetres == 32.0f, "the LOD 0 block is 64 cells of 0.5 m: 32 m");
        static_assert(RingHalfMetres(0u) == 16.0f, "the block around the camera is 32 m across");
        static_assert(RingHalfMetres(1u) == 32.0f, "each ring doubles the square");
        static_assert(RingHalfMetres(2u) == 64.0f, "each ring doubles the square");
        static_assert(RingHalfMetres(3u) == 128.0f, "each ring doubles the square");
        static_assert(RingHalfMetres(7u) == 2048.0f, "ring 7 reaches the field border from the centre");
        static_assert(RingHalfMetres(8u) == 4096.0f, "ring 8 reaches it from a corner");
        static_assert(RingHalfMetres(kLodCount - 1u) >= (2.0f * kHalfExtent),
                      "the outermost square must contain the whole field from any legal centre, "
                      "or a corner of the ground would have no ring to cover it");
        static_assert(LodCellMetres(kLodCount - 1u) == 128.0f, "0.5 m underfoot, 128 m at the horizon");
        static_assert((LodCellMetres(0u) * static_cast<f32>(kRingCellsPerSide)) == kCentreSquareMetres,
                      "a ring is 64 cells across at every level");
        static_assert(((kRingHoleCells / 2u) * LodCellMetres(1u)) == RingHalfMetres(0u),
                      "ring 1's hole is exactly the LOD 0 block: the boundary has no gap to bridge");
        static_assert(((kRingHoleCells / 2u) * LodCellMetres(2u)) == RingHalfMetres(1u),
                      "ring 2's hole is exactly ring 1's square");
        static_assert(((kRingHoleCells / 2u) * LodCellMetres(8u)) == RingHalfMetres(7u),
                      "and the last ring's hole is the square inside it");
        static_assert(SnapMetres(0u) == 1.0f, "the ground snaps its centre to 1 m");
        static_assert(SnapMetres(1u) == 2.0f, "the snap doubles with the base level");
        static_assert(SnapMetres(3u) == 8.0f, "and reaches 8 m at the coarsest base");
        static_assert(LodCellMetres(1u) == (2.0f * LodCellMetres(0u)), "each level doubles the cell");
        static_assert(LodCellMetres(8u) == (2.0f * LodCellMetres(7u)), "each level doubles the cell");
        static_assert(((kHalfExtent / LodCellMetres(kLodCount - 1u)) == 16.0f),
                      "the field border is 16 cells of the coarsest ring from the origin");
        static_assert(LevelCoveringOfCamera(0.0f, 0.0f, 0.0f, 0.0f) == 0u, "the centre of the field is LOD 0");
        static_assert(LevelCoveringOfCamera(15.0f, 0.0f, 0.0f, 0.0f) == 0u, "inside the block is LOD 0");
        static_assert(LevelCoveringOfCamera(17.0f, 0.0f, 0.0f, 0.0f) == 1u, "just outside it is ring 1");
        static_assert(LevelCoveringOfCamera(100.0f, 0.0f, 0.0f, 0.0f) == 3u, "further out is ring 3");
        static_assert(LevelCoveringOfCamera(1000.0f, 0.0f, 0.0f, 0.0f) == 6u, "1 km out is ring 6");
        static_assert(LevelCoveringOfCamera(2048.0f, 0.0f, 0.0f, 0.0f) == 7u, "the field border is ring 7");
        static_assert(LevelCoveringOfCamera(2048.0f, 2048.0f, 2048.0f, 2048.0f) == 0u,
                      "the camera's own corner is always ring 0");
        static_assert(LevelCoveringOfCamera(-2048.0f, -2048.0f, 2048.0f, 2048.0f) == 8u,
                      "and the opposite corner is ring 8 - the only case that needs it");

        // ---- the altitude bias, pinned at compile time -------------------------
        static_assert(kMaxLod == 13u, "nine rings with an offset of up to 5 reach level 13");
        static_assert(LodCellMetres(9u) == 256.0f, "a shifted stack keeps doubling the cell");
        static_assert(LodCellMetres(13u) == 4096.0f, "the coarsest cell a ring can carry");
        static_assert(LodOffsetForAltitude(0.0f) == 0u, "on the ground: the finest level");
        static_assert(LodOffsetForAltitude(19.9f) == 0u, "under 20 m: LOD 0");
        static_assert(LodOffsetForAltitude(20.0f) == 1u, "20 m: LOD 1");
        static_assert(LodOffsetForAltitude(44.9f) == 1u, "under 45 m: LOD 1");
        static_assert(LodOffsetForAltitude(45.0f) == 2u, "45 m: LOD 2");
        static_assert(LodOffsetForAltitude(89.9f) == 2u, "under 90 m: LOD 2");
        static_assert(LodOffsetForAltitude(90.0f) == 3u, "90 m: LOD 3");
        static_assert(LodOffsetForAltitude(159.9f) == 3u, "under 160 m: LOD 3");
        static_assert(LodOffsetForAltitude(160.0f) == 4u, "160 m: LOD 4");
        static_assert(LodOffsetForAltitude(279.9f) == 4u, "under 280 m: LOD 4");
        static_assert(LodOffsetForAltitude(280.0f) == 5u, "280 m: LOD 5");
        static_assert(LodOffsetForAltitude(1.0e9f) == 5u, "the bias stops at 5, it does not keep climbing");
        static_assert(LodOffsetForAltitude(-7.0f) == 0u, "below the ground is still the ground");
        static_assert(LevelCoveringOfCamera(30.0f, 0.0f, 0.0f, 0.0f, 1u) == 0u,
                      "at offset 1 the block under the camera is 64 m across");
        static_assert(LevelCoveringOfCamera(50.0f, 0.0f, 0.0f, 0.0f, 1u) == 1u,
                      "at offset 1 ring 1 starts at 32 m, not at 16");
        static_assert(LevelCoveringOfCamera(0.0f, 0.0f, 0.0f, 0.0f, 3u) == 0u,
                      "at offset 3 the block alone is 256 m across");
        static_assert(SnapCentre(0.4f, 0u) == 0.0f, "the centre snaps to the 1 m grid");
        static_assert(SnapCentre(0.6f, 0u) == 1.0f, "the centre snaps to the 1 m grid");
        static_assert(SnapCentre(-0.6f, 0u) == -1.0f, "the snap is symmetric about zero");
        static_assert(SnapCentre(7.5f, 3u) == 8.0f, "at base 3 the grid is 8 m");
        static_assert(SnapCentre(1900.0f, 3u) == 1904.0f, "1900 is nearer the 1904 grid line than 1896");
        static_assert(SnapCentre(-2020.0f, 0u) == -2020.0f, "the 1 m grid keeps the camera's metres");
        static_assert(SnapCentre(-2060.0f, 0u) == -kHalfExtent, "beyond the field the centre is clamped to it");
        static_assert(SnapCentre(-10000.0f, 0u) == -kHalfExtent, "the centre never leaves the field");
        static_assert(SnapCentre(10000.0f, 0u) == kHalfExtent, "the centre never leaves the field");
        static_assert(SnapRingCentre(-10000.0f, 11u) == -kHalfExtent,
                      "past the field the centre clamps onto the 2 048 m grid line");
        static_assert(SnapRingCentre(-10000.0f, 13u) == 0.0f,
                      "a snap wider than the field clamps to 0, still on its own lattice");

        // The morph ramps, from the camera: 14 cells short of the ring's outer edge is where
        // the fade begins, 2 cells short is where it is complete. In metres, the block fades
        // from 9 m to 15 m, ring 1 from 18 m to 30 m (of its 32 m), the outermost ring from
        // 2 304 m to 3 840 m (of its 4 096 m).
        static_assert(RampForRing(0u).Start == 9.0f, "the block's ramp begins 9 m from the camera");
        static_assert(RampForRing(0u).End == 15.0f, "and is complete a cell before its edge");
        static_assert(RampForRing(1u).Start == 18.0f, "ring 1 fades from 18 m out to 30 m");
        static_assert(RampForRing(1u).End == 30.0f, "of its 32 m half-width");
        static_assert(RampForRing(8u).Start == 2304.0f, "the outermost ring fades over 1 536 m");
        static_assert(RampForRing(8u).End == 3840.0f, "and is complete 256 m inside its edge");
        static_assert(RampClearsBothEdges(),
                      "no ramp reaches the hole's edge, and every ramp ends before the ring's");

        // The clip keeps the whole field and rounds out to the ring's grid.
        inline constexpr ClippedRect kCentreBlockClip = ClipRect(BlockRect(), 0u, 0u, 0.0f, 0.0f);
        static_assert(kCentreBlockClip.Valid, "the block is inside the field");
        static_assert(kCentreBlockClip.QuadsX == kRingCellsPerSide, "and is not cut at all");
        static_assert(kCentreBlockClip.OriginX == -16.0f, "16 m of 0.5 m cells either side of the centre");
        static_assert(kCentreBlockClip.StitchMask ==
                          (kStitchPositiveZ | kStitchNegativeZ | kStitchPositiveX | kStitchNegativeX),
                      "a block that is not cut keeps all four boundaries to ring 1");

        inline constexpr ClippedRect kCornerBlockClip =
            ClipRect(BlockRect(), 0u, 0u, kHalfExtent, kHalfExtent);
        static_assert(kCornerBlockClip.Valid, "half of the block is still on the field");
        static_assert(kCornerBlockClip.QuadsX == 32u, "the half that is inside is 32 cells");
        static_assert(kCornerBlockClip.OriginX == (kHalfExtent - 16.0f),
                      "and starts 16 m short of the corner of the field");
        static_assert(kCornerBlockClip.StitchMask == (kStitchNegativeX | kStitchNegativeZ),
                      "the two edges on the field border are not morphed");

        // Ring 7 from the centre: 64 cells of 64 m is 4 096 m across, so the field cuts
        // its outer corner rectangle exactly at -2048 - the cut is on the ring's own grid
        // even though the snap (1 m) is not a multiple of 64 m.
        inline constexpr ClippedRect kCentreRing7Clip = ClipRect(RingRect(0u, 0, 0), 7u, 7u, 0.0f, 0.0f);
        static_assert(kCentreRing7Clip.Valid, "ring 7 from the centre survives the clip");
        static_assert(kCentreRing7Clip.OriginX == -kHalfExtent,
                      "and is cut exactly at the field border");
        static_assert(kCentreRing7Clip.QuadsX == 16u, "16 cells of 64 m span the field's half width");

        // Ring 8 from the centre is *entirely* outside the field - its hole is the field -
        // and it only exists for a camera pinned into a corner. Both halves of that
        // sentence are assertions, because a ring that quietly draws nothing from the
        // middle of the map is exactly what the coverage test would trip over.
        inline constexpr ClippedRect kCentreRing8Clip = ClipRect(RingRect(0u, 0, 0), 8u, 8u, 0.0f, 0.0f);
        static_assert(!kCentreRing8Clip.Valid,
                      "from the centre, ring 8 has nothing inside the field to draw");
        inline constexpr ClippedRect kCornerRing8Clip =
            ClipRect(RingRect(0u, 0, 0), 8u, 8u, kHalfExtent, kHalfExtent);
        static_assert(kCornerRing8Clip.Valid, "from a corner of the field it covers the far half");
        static_assert(kCornerRing8Clip.OriginX == -kHalfExtent, "starting at the far corner");
        static_assert(kCornerRing8Clip.QuadsX == 16u, "16 cells of 128 m to the nearest corner");

        // The rectangles of one ring must tile it exactly once: 4 corners of 256 cells and
        // four middles of 512 is 3 072 cells, which is 64 x 64 minus 32 x 32.
        static_assert((4u * 16u * 16u) + (2u * 32u * 16u) + (2u * 16u * 32u) == 3072u,
                      "the eight rectangles of a ring are its 3 072 cells, no more and no less");
        static_assert((kRingCellsPerSide * kRingCellsPerSide) - (kRingHoleCells * kRingHoleCells) == 3072u,
                      "a ring is 64 x 64 minus its 32 x 32 hole");

        // The hole follows the parent ring, so it can sit one cell off on either axis. All
        // nine offsets must still tile exactly 3 072 cells, with no rectangle degenerate.
        static_assert(RingCellsAt(0, 0) == 3072u, "a centred hole: 3 072 cells");
        static_assert(RingCellsAt(-1, 0) == 3072u, "a hole one cell to -X: 3 072 cells");
        static_assert(RingCellsAt(1, 0) == 3072u, "a hole one cell to +X: 3 072 cells");
        static_assert(RingCellsAt(0, -1) == 3072u, "a hole one cell to -Z: 3 072 cells");
        static_assert(RingCellsAt(0, 1) == 3072u, "a hole one cell to +Z: 3 072 cells");
        static_assert(RingCellsAt(-1, -1) == 3072u, "a hole in the corner: 3 072 cells");
        static_assert(RingCellsAt(-1, 1) == 3072u, "a hole in the corner: 3 072 cells");
        static_assert(RingCellsAt(1, -1) == 3072u, "a hole in the corner: 3 072 cells");
        static_assert(RingCellsAt(1, 1) == 3072u, "a hole in the corner: 3 072 cells");
        static_assert(RingSmallestRect(0, 0) == 16u, "a centred hole leaves 16 x 16 corners");
        static_assert(RingSmallestRect(-1, -1) == 15u, "a shifted hole leaves 15 x 15 corners");
        static_assert(RingSmallestRect(1, 1) == 15u, "in either direction");

        // The hole offset is one cell of the ring, never more: the parent snaps to one of
        // our cells, we snap to two of them, so the two centres cannot be farther apart.
        static_assert(RingSnapMetres(0u) == 1.0f, "the block snaps to 1 m - two of its 0.5 m cells");
        static_assert(RingSnapMetres(1u) == 2.0f, "ring 1 to 2 m");
        static_assert(RingSnapMetres(8u) == 256.0f, "ring 8 to 256 m: it moves once per 256 m walked");
        static_assert(HoleOffsetCells(1.0f, 0.0f, 1.0f) == 1, "a parent one of our cells to +X");
        static_assert(HoleOffsetCells(0.0f, 1.0f, 1.0f) == -1, "and one to -X is -1");
        static_assert(HoleOffsetCells(0.0f, 0.0f, 1.0f) == 0, "the same centre is 0");
        static_assert(HoleOffsetCells(6.0f, 0.0f, 1.0f) == 1, "and never more than one cell");
        static_assert(SnapRingCentre(0.6f, 1u) == 0.0f, "0.6 m on ring 1's 2 m grid is 0");
        static_assert(SnapRingCentre(1.2f, 1u) == 2.0f, "1.2 m is nearer 2 than 0");
        static_assert(SnapRingCentre(300.0f, 8u) == 256.0f, "300 m on ring 8's 256 m grid is 256");
        static_assert(SnapRingCentre(1000.0f, 0u) == 1000.0f, "the block still keeps the camera's metres");
        static_assert(kMaxRectangles == 65u, "65 draws per frame at most: one block and eight rings of eight");

        // ---- the min/max height grid, for culling -------------------------------
        //
        // A clipmap rectangle can be thrown away before it is recorded if it lies
        // outside the frustum, and the only thing that test needs is the rectangle's
        // vertical extent. The honest extent of the *whole field* - the strait floor to
        // the highest ridge, about 480 m - would make the test useless: a flat beach
        // rectangle would become a 480 m tall box and be drawn along with the mountains,
        // because its box would reach into any view that sees any hill.
        //
        // So the field is summarised once, at load, into a 64 x 64 grid of 64 m tiles,
        // each carrying the lowest and highest height anywhere inside it. A rectangle's
        // range is the range of the tiles it covers. 64 tiles over 4 096 m is 64 m per
        // tile, one tile is 32 texels of the 2 m field, and both arrays together are
        // 32 768 bytes - static storage, no heap, and one linear pass over the 4 M-texel
        // field to build.
        //
        // The pad: every tile's range is widened by kCullMarginMetres, because the
        // shader never reads the field at exactly the position it is asked about. It
        // samples bilinearly, so a vertex on a rectangle's edge reads a texel up to a
        // metre outside the rectangle, and the geomorph samples the field a whole *cell*
        // away to land on the coarse neighbour's surface. Cell + a metre is what the
        // query below adds in XZ; the metre is what the tiles carry in Y.
        constexpr u32 kMinMaxTiles = 64u;
        constexpr f32 kMinMaxTileMetres = kTerrainMetres / static_cast<f32>(kMinMaxTiles);
        constexpr f32 kCullMarginMetres = 1.0f;

        struct MinMaxHeightGrid
        {
            f32 Min[kMinMaxTiles * kMinMaxTiles] = {};
            f32 Max[kMinMaxTiles * kMinMaxTiles] = {};

            // `heights` is the field row-major, `side` texels per side (2 048), covering
            // [-kHalfExtent, +kHalfExtent] on both axes - the same array the vertex
            // shader samples, so the summary cannot describe other ground than the
            // ground it draws. Row 0 is z = -kHalfExtent, as in HeightField.
            void Build(const f32* heights, u32 side) noexcept
            {
                if (heights == nullptr) return;

                const u32 texelsPerTile = (side > 0u) ? (side / kMinMaxTiles) : 0u;
                if (texelsPerTile == 0u) return;

                for (u32 tileZ = 0u; tileZ < kMinMaxTiles; ++tileZ)
                {
                    for (u32 tileX = 0u; tileX < kMinMaxTiles; ++tileX)
                    {
                        f32 low = 0.0f;
                        f32 high = 0.0f;
                        for (u32 row = 0u; row < texelsPerTile; ++row)
                        {
                            const f32* line = heights + (((tileZ * texelsPerTile) + row) * side) +
                                              (tileX * texelsPerTile);
                            for (u32 column = 0u; column < texelsPerTile; ++column)
                            {
                                const f32 value = line[column];
                                if ((row == 0u) && (column == 0u))
                                {
                                    low = value;
                                    high = value;
                                    continue;
                                }
                                if (value < low) low = value;
                                if (value > high) high = value;
                            }
                        }

                        const u32 index = (tileZ * kMinMaxTiles) + tileX;
                        Min[index] = low - kCullMarginMetres;
                        Max[index] = high + kCullMarginMetres;
                    }
                }
            }

            // The vertical range of the tiles covering [minX, maxX] x [minZ, maxZ], in
            // world XZ metres. Clamped to the field, so a rectangle that hangs over the
            // border - the clipped outer rings do - asks for the border tile, which is
            // what the vertex shader's CLAMP sampler does with the same coordinate.
            bool Query(f64 minX, f64 minZ, f64 maxX, f64 maxZ, f32& outMinY, f32& outMaxY) const noexcept
            {
                const u32 firstX = TileOf((minX <= maxX) ? minX : maxX);
                const u32 lastX = TileOf((minX <= maxX) ? maxX : minX);
                const u32 firstZ = TileOf((minZ <= maxZ) ? minZ : maxZ);
                const u32 lastZ = TileOf((minZ <= maxZ) ? maxZ : minZ);

                f32 low = Min[(firstZ * kMinMaxTiles) + firstX];
                f32 high = Max[(firstZ * kMinMaxTiles) + firstX];
                for (u32 tileZ = firstZ; tileZ <= lastZ; ++tileZ)
                {
                    for (u32 tileX = firstX; tileX <= lastX; ++tileX)
                    {
                        const u32 index = (tileZ * kMinMaxTiles) + tileX;
                        if (Min[index] < low) low = Min[index];
                        if (Max[index] > high) high = Max[index];
                    }
                }

                outMinY = low;
                outMaxY = high;
                return true;
            }

            // The tile a world XZ coordinate falls in, clamped into the grid. Truncation
            // is the floor here because the clamped value is never negative; a coordinate
            // exactly on a tile edge lands in the tile outside it, which only ever adds a
            // tile to a query and so stays on the conservative side.
            static u32 TileOf(f64 metres) noexcept
            {
                const f64 tiles = (metres + static_cast<f64>(kHalfExtent)) /
                                  static_cast<f64>(kMinMaxTileMetres);
                if (!(tiles > 0.0)) return 0u;
                const f64 highest = static_cast<f64>(kMinMaxTiles - 1u);
                if (tiles > highest) return kMinMaxTiles - 1u;
                return static_cast<u32>(tiles);
            }
        };

        // Conservative box-vs-frustum: reject only when the whole box lies behind one
        // plane, and test the corner *furthest along* that plane's normal. Testing the
        // centre, or the nearest corner, culls boxes that straddle a plane - precisely the
        // ones at the corners of the view - and a terrain that loses a rectangle at the
        // edge of the screen is a hole in the ground; the box is kept unless it is
        // provably invisible. Planes point inwards and are normalised (Mat4::FrustumPlanes),
        // and the box is in the same camera-relative space as they are.
        constexpr bool BoxInsideFrustum(const f32* planes, const f32 boxMin[3], const f32 boxMax[3]) noexcept
        {
            for (u32 plane = 0u; plane < 6u; ++plane)
            {
                const f32* p = planes + (plane * 4u);
                const f32 x = (p[0] >= 0.0f) ? boxMax[0] : boxMin[0];
                const f32 y = (p[1] >= 0.0f) ? boxMax[1] : boxMin[1];
                const f32 z = (p[2] >= 0.0f) ? boxMax[2] : boxMin[2];
                if (((p[0] * x) + (p[1] * y) + (p[2] * z) + p[3]) < 0.0f) return false;
            }
            return true;
        }

        static_assert(kMinMaxTileMetres == 64.0f, "64 tiles over 4 096 m is a tile every 64 m");
        static_assert((kMinMaxTiles * kMinMaxTiles) == 4096u, "the summary is 64 x 64 tiles");
        static_assert((kMinMaxTiles * kMinMaxTiles) * 2u * sizeof(f32) == 32768u,
                      "the whole grid is 32 KiB: static storage, no heap, no allocation per frame");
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

        // b0: sixteen 32-bit values, mirrored by TerrainConstants in Terrain.vs.hlsl. The
        // rectangle's origin, its grid, its cell and its stitch mask *are* the geometry; the
        // five numbers that follow are what the geomorph ramp needs, and they are per
        // rectangle because a rectangle is drawn at one level and the ramp is that level's
        // own cells: the *live camera* the fade is measured from, where the fade begins and
        // ends, and where the rectangle's first cell sits in the ring's grid. The camera
        // used to be the ring's
        // snapped centre, which only moved once per 2 * cell - a ramp measured from a point
        // that stands still and then jumps is a transition that stands still and then jumps,
        // which is the pop this line exists to remove. The last two used to be implied -
        // every origin was a multiple of 16 cells, so a local index had the same parity as
        // the ring's - and stopped being implied when the hole began following the parent.
        //
        // The field bounds are not here - the CPU clips, so the shader never has to. Nor is
        // the altitude bias: the CPU has already resolved it into CellSize.
        // Fourteen became sixteen when the texture pipeline arrived: b0 now also carries
        // the albedo array's bindless slot and the HasCustomTextures flag the pixel
        // shader branches on (Terrain.ps.hlsl), and the same pair for the BC5 normal
        // array - NormalSlot + HasCustomNormals. The HLSL structs grew by the same
        // words, so both static_asserts keep holding without being touched.
        static constexpr u32 kRootConstantCount = 18u;

        struct DrawConstants
        {
            u32 QuadsX = TerrainDetail::kRingCellsPerSide;                      // cells along X
            u32 QuadsZ = TerrainDetail::kRingCellsPerSide;                      // cells along Z
            u32 VertexCount = TerrainDetail::DrawnQuads(TerrainDetail::kRingCellsPerSide,
                                                         TerrainDetail::kRingCellsPerSide) *
                              TerrainDetail::kVerticesPerQuad;                  // (Q + 2)^2 * 6, skirt in
            u32 FillMode = 0u;                                                  // 0 solid, 1 wireframe
            f32 CellSize = TerrainDetail::kFinestCellMetres;                    // 0.5 m .. 1024 m
            f32 OriginX = 0.0f;                                                 // world metres of MinX/MinZ
            f32 OriginZ = 0.0f;
            u32 StitchMask = 0u;                                                // 1:+Z 2:-Z 4:+X 8:-X
            f32 CameraWorldX = 0.0f;                                            // the live camera, world m
            f32 CameraWorldZ = 0.0f;
            f32 MorphStartMetres = 0.0f;                                        // ramp begins this far from it
            f32 MorphEndMetres = 0.0f;                                          // ...and is complete here
            i32 CellOffsetX = 0;                                                // first cell, in cells from the centre
            i32 CellOffsetZ = 0;
            u32 AlbedoSlot = 0u;        // BindlessHeap slot of the BC1 albedo array SRV
            u32 HasCustomTextures = 0u; // 0 = the cooked stub, 1 = the user's files
            u32 NormalSlot = 0u;        // BindlessHeap slot of the BC5 normal array SRV
            u32 HasCustomNormals = 0u;  // 0 = the flat stub, 1 = the user's maps
        };

        static_assert(sizeof(DrawConstants) == (kRootConstantCount * 4u),
                      "DrawConstants must stay one 32-bit value per root constant");

        // b0 again, read by the *landmark* pipeline. Same sixteen DWORDs, same root
        // signature, different meaning: the terrain PSOs place a rectangle of cells, the
        // landmark PSO places one box. Two structs rather than one struct with fields
        // nothing reads, and the static_assert keeps them the same size - which is the
        // only thing the root signature actually cares about.
        struct LandmarkConstants
        {
            f32 CentreX = 0.0f;             // world metres, the box's centre
            f32 CentreZ = 0.0f;
            f32 GroundY = 0.0f;             // the ground under it, world Y
            f32 TrunkHeight = 0.0f;         // 12 .. 18 m for a tree, 4 m for a block
            f32 CrownRadius = 0.0f;         // half the crown's width: 2 m
            f32 CrownHeight = 0.0f;         // the crown's height above the trunk's top
            f32 BlockSide = 0.0f;           // 4 m blocks: half-width of the trunk box then
            u32 Kind = 0u;                  // 0 tree (trunk + crown), 1 block (one box)
            u32 VertexCount = 0u;           // 72 for a tree, 36 for a block
            u32 FillMode = 0u;              // 0 solid, 1 wireframe (the land is drawn as both)
            u32 Index = 0u;                 // which landmark of the field, for the trace
            u32 Pad0 = 0u;                  // written, so the block never carries stale bytes
            u32 Pad1 = 0u;                  // the terrain's b0 grew to 16; this block follows
            u32 Pad2 = 0u;
            u32 Pad3 = 0u;                  // the albedo and normal words: a landmark
            u32 Pad4 = 0u;                  // reads neither, and the block is still one
            u32 Pad5 = 0u;                  // value per constant - b0 grew to 18, and
            u32 Pad6 = 0u;                  // this struct follows it in size only.
        };

        static_assert(sizeof(LandmarkConstants) == (kRootConstantCount * 4u),
                      "LandmarkConstants shares b0 with DrawConstants: same size, other meaning");

        // One DrawInstanced: a rectangle of one level's cells, already clipped to the
        // field and already carrying the seam bits the ring rule gives it, plus the morph
        // ramp its ring fades over. The trace and the tests read this list, so "what the
        // CPU decided" is one array and not a re-derivation.
        struct Rect
        {
            f32 OriginX = 0.0f;
            f32 OriginZ = 0.0f;
            f32 CellSize = 0.0f;
            f32 MorphStartMetres = 0.0f;    // Chebyshev metres from the live camera
            f32 MorphEndMetres = 0.0f;
            u32 QuadsX = 0u;
            u32 QuadsZ = 0u;
            u32 VertexCount = 0u;
            u32 StitchMask = 0u;
            u32 Lod = 0u;
            u32 Ring = 0u;
            i32 CellOffsetX = 0;            // first cell, in cells from that centre
            i32 CellOffsetZ = 0;
            // The rectangle's world AABB, vertical extent included, and whether the last
            // cull pass kept it. MinY/MaxY come from the min/max grid (the field's range
            // is used until the grid exists), so a flat rectangle on the beach is a few
            // metres tall rather than the whole field's 480.
            f32 MinY = 0.0f;
            f32 MaxY = 0.0f;
            bool Visible = true;
        };

        // b1: written into the upload ring by the caller every frame.
        //
        // The wave parameters that used to describe the height field here are gone: the
        // ground's shape is a texture now, bound once per draw through root parameter [2]
        // rather than passed as four numbers every frame.
        //
        // What the lighting needs is here, and it is a frame constant rather than a literal
        // in the pixel shader because the sun is a property of the *scene*: one direction,
        // one colour, one sky/ground ambient pair and one haze colour, shared by the
        // terrain and the landmarks. A second pass that lights something would read the
        // same block - which is why it is a frame constant and not four #defines.
        struct FrameConstants
        {
            f32 ViewProjection[16];     // camera at the origin (RenderCamera::ViewProjection)
            f32 CameraPosition[4];      // absolute world position, w = 1
            f32 BaseColor[4];           // written, and read only by the wireframe lift
            f32 SunDirection[4];        // xyz normalised, *towards* the sun; w = 1
            f32 SunColour[4];           // linear rgb of the sun at the zenith
            f32 AmbientSky[4];          // the sky's contribution to an up-facing surface
            f32 AmbientGround[4];       // ...and the ground's, to a down-facing one
            f32 HazeColour[4];          // rgb of the distance haze; w = density per metre
        };

        static_assert(sizeof(FrameConstants) == (64u + (7u * 16u)),
                      "FrameConstants must match TerrainFrame in Terrain.vs.hlsl");
        static_assert(sizeof(FrameConstants) == 176u, "seven 16-byte blocks after the matrix");

        // The ground's colour. The pixel shader grades the ground by height now - strait
        // floor, coast, plateau, rock - so this is no longer the colour of the ground: it is
        // the frame block's last spare slot, written every frame so the block cannot carry a
        // previous frame's bytes, and it is what a biome tint or a debug tint would land in.
        static constexpr f32 kBaseColor[3] = { 0.30f, 0.34f, 0.21f };

        // ---- the sun, the sky and the air ---------------------------------------
        //
        // One light and one atmosphere, as numbers the trace can print and the pixel shader
        // reads from the frame block: a late-morning sun 33 degrees up in the south-east, a
        // warm key (1.06, 0.99, 0.88), a cool sky above (0.20, 0.26, 0.36), a dim warm
        // bounce off the ground below, and a haze that reaches 37% at the far corner of the
        // field. The direction points *towards* the sun, which is the convention
        // saturate(dot(normal, sun)) wants with no sign change anywhere.
        static constexpr f32 kSunDirection[3] = { 0.4496f, 0.7194f, -0.5295f };
        static constexpr f32 kSunColour[3] = { 1.06f, 0.99f, 0.88f };
        static constexpr f32 kAmbientSky[3] = { 0.20f, 0.26f, 0.36f };
        static constexpr f32 kAmbientGround[3] = { 0.13f, 0.12f, 0.09f };
        static constexpr f32 kHazeColour[3] = { 0.56f, 0.63f, 0.72f };
        static constexpr f32 kHazeDensityPerMetre = 1.0f / 2600.0f;

        // ---- scale references ('B') ---------------------------------------------
        //
        // The archipelago is 4 km across and nothing in it has a known size, so the eye has
        // no way to tell a 20 m cliff from a 200 m one - the complaint that started this.
        // 'B' drops a field of scale references on the islands: 12..18 m trunks with 4 x 4 m
        // crowns, and 4 m blocks, every one of them on land above 2 m and on ground flat
        // enough to stand it on.
        //
        // The placement is a pure function of the height field - a jittered 16 x 16 lattice
        // over the field, walked in row-major order, rejecting on height and slope - so the
        // renderer and the test compute the same list without a buffer between them, and a
        // landmark that moved would fail --terrain-lod-test instead of a screenshot.
        //
        // The capacity is the buffer, not a target: the field yields 64 acceptable sites of
        // its 256, so nothing is ever dropped and there is no thinned-out subset to disagree
        // about. It is written twice over so a future height field with more land does not
        // silently start spilling.
        static constexpr u32 kLandmarkMax = 128u;
        static constexpr f32 kLandmarkMinGroundMetres = 2.0f;   // strictly on land
        static constexpr f32 kLandmarkMaxSlope = 0.34f;         // rise over run: about 19 degrees
        static constexpr f32 kLandmarkMinTrunkMetres = 12.0f;
        static constexpr f32 kLandmarkMaxTrunkMetres = 18.0f;
        static constexpr f32 kLandmarkCrownMetres = 4.0f;       // the crown is 4 m across
        static constexpr f32 kLandmarkBlockMetres = 4.0f;       // so is the block

        struct Landmark
        {
            f32 X = 0.0f;
            f32 Z = 0.0f;
            f32 GroundY = 0.0f;
            f32 TrunkHeight = 0.0f;
            f32 CrownRadius = 0.0f;
            f32 CrownHeight = 0.0f;
            f32 BlockSide = 0.0f;
            u32 Kind = 0u;          // 0 tree (trunk + crown), 1 block
        };

        // Fills `out` with up to `capacity` landmarks and returns how many. Deterministic,
        // allocation-free, and the only place the rule lives.
        static u32 CollectLandmarks(Landmark* out, u32 capacity) noexcept;

        // The height field's steepest gradient at a point, as rise over run (0 flat, 1 at
        // 45 degrees). Finite differences 1 m either side of the sample, which is half a
        // texel - fine enough to see a cliff, coarse enough not to see the bilinear seams.
        static f32 SlopeAt(f32 x, f32 z) noexcept;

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

        // The albedo array's load state, quoted by the caller's trace the same way the
        // height field's is: nullptr = the cooked file was read and validated; anything
        // else is the reason the neutral stub stands in its place (missing, truncated,
        // foreign format - never a launch failure, always a spoken one).
        static const wchar_t* LastAlbedoProblem() noexcept;
        // True when the loaded file carried the user's texture files (the header's
        // HasCustomTextures). False for the stub: the pixel shader then keeps its
        // procedural grade, which is what CI renders.
        static bool HasCustomAlbedo() noexcept;

        // The normal map array's load state, same contract as the albedo's above.
        static const wchar_t* LastNormalsProblem() noexcept;
        // True when the loaded file carried the user's *_normal maps; false for the
        // flat (128, 128) stub, where the pixel shader leaves the macro normal alone
        // and adds no sun lobe - which is exactly what CI renders.
        static bool HasCustomNormals() noexcept;
        static f32 HeightmapMinMetres() noexcept;
        static f32 HeightmapMaxMetres() noexcept;

        // ---- the vertical range of a clipmap rectangle --------------------------
        //
        // The exact vertical range of any rectangle the clipmap can produce, from the
        // 64 x 64 min/max summary the field is loaded into. `QueryMinMaxHeight` is what
        // the frustum test uses, and it answers for the *whole* rectangle, morphed
        // surface and skirt included: the caller asks for the rectangle's XZ box widened
        // by two of its own cells (the geomorph's coarse sample reaches one cell out,
        // the bilinear fetch the edge, and a taller box never punches a hole) and the
        // grid adds the tiles' own margin.
        //
        // False when no field has been summarised yet (nothing loaded); the caller then
        // falls back to the whole field's range, which never culls anything - a wrong
        // answer in the safe direction, never a hole in the ground.
        static bool QueryMinMaxHeight(f64 minX, f64 minZ, f64 maxX, f64 maxZ,
                                      f32& outMinY, f32& outMaxY) noexcept;

        // Builds the summary from the field that is in memory *now*. Called once, when
        // the height field is loaded; exposed because a test that fills the field itself
        // has to say when the field is final.
        static bool RebuildMinMaxGrid() noexcept;
        static bool MinMaxGridReady() noexcept;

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
        // is what the one-off texture uploads are submitted to (load time only, exactly
        // like the unit cube's vertex upload). `heightmapPath` is the cooked blob; when it
        // is null, missing, or malformed the base field is baked into the same texture, so
        // the draw always has a valid t1 to read and never needs a branch.
        // `albedoPath` is the cooked BC1 array (terrain_albedo.vtex); null, missing or
        // malformed falls back to a neutral 4x4 layer with HasCustomTextures = 0, which
        // is the same state CI runs in - the pixel shader then keeps its procedural grade.
        bool Initialize(ID3D12Device* device,
                        const ShaderCache& shaders,
                        Rhi::RootSignature::BindingMode mode,
                        DXGI_FORMAT renderTargetFormat,
                        DXGI_FORMAT depthStencilFormat,
                        Rhi::BindlessHeap& bindlessHeap,
                        ID3D12CommandQueue* uploadQueue,
                        const wchar_t* heightmapPath = nullptr,
                        const wchar_t* albedoPath = nullptr,
                        const wchar_t* normalsPath = nullptr,
                        const wchar_t* debugName = L"VectorZero Terrain") noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept
        {
            return m_RootSignature.IsValid() && m_Solid.IsValid() && m_Wireframe.IsValid() &&
                   m_LandmarkPipeline.IsValid();
        }

        // 'G'. Solid <-> wireframe, i.e. which of the two PSOs the next frame uses.
        bool ToggleWireframe() noexcept { m_WireframeEnabled = !m_WireframeEnabled; return m_WireframeEnabled; }
        void SetWireframe(bool wireframe) noexcept { m_WireframeEnabled = wireframe; }
        bool Wireframe() const noexcept { return m_WireframeEnabled; }

        void SetEnabled(bool enabled) noexcept { m_Enabled = enabled; }
        bool Enabled() const noexcept { return m_Enabled; }

        // 'B': the scale references. Off by default; enabling them collects the field once
        // (they do not move), and the count is what the trace prints.
        void SetLandmarks(bool enabled) noexcept
        {
            if (!enabled) { m_LandmarksEnabled = false; return; }
            m_LandmarksEnabled = true;
            if (m_LandmarkCount == 0u)
            {
                m_LandmarkCount = CollectLandmarks(m_Landmarks, kLandmarkMax);
            }
        }
        bool ToggleLandmarks() noexcept
        {
            SetLandmarks(!m_LandmarksEnabled);
            return m_LandmarksEnabled;
        }
        bool Landmarks() const noexcept { return m_LandmarksEnabled; }
        u32 LandmarkCount() const noexcept { return m_LandmarkCount; }
        const Landmark& GetLandmark(u32 index) const noexcept
        {
            return m_Landmarks[(index < m_LandmarkCount) ? index : 0u];
        }

        // ---- the two LOD modes -------------------------------------------------
        //
        // Auto is the default and it is the clipmap: nine nested rings around the camera,
        // rebuilt per frame from one snapped centre *per ring*, with the base level decided
        // by the altitude bias below.
        //
        // '1'..'4' *pin* that base level: the rings stay, the centre stays on the camera,
        // but the block under it is drawn at level 0..3 instead of at the level the altitude
        // asked for. That is what pinning means in a 4 km world - pinning "one level over
        // the whole field" was the old meaning, and over 4 096 m a uniform level 0 grid is
        // 2 048 x 2 048 quads, i.e. 25 million vertices for one diagnostic. The pinned base
        // is the same measurement (which level the ground starts at, and what that costs)
        // at a scale the world can afford.
        //
        // 'L' hands the base back to the altitude. Pinning is refused outside the
        // altitude's own range (0..5) rather than clamped: a silent clamp would turn a
        // typo in a CI argument into a run that measured a different stack than it named.
        // The keys still offer 0..3 - the four stacks the cost of one level is measured
        // for - while the altitude itself can ask for all six bands.
        bool SetLod(u32 lod) noexcept;
        u32 PinnedLod() const noexcept { return m_PinnedLod; }

        void SetAutoLod(bool autoLod) noexcept { m_AutoLod = autoLod; }
        bool AutoLod() const noexcept { return m_AutoLod; }

        // ---- the altitude bias -------------------------------------------------
        //
        // In auto mode the ring stack starts at `BaseLodOffset()` levels above 0, decided by
        // how far the camera is above the ground under it: 0 under 20 m, then 1, 2, 3, 4 and
        // 5 as it climbs past 45, 90, 160 and 280 m. Two runs of the same camera always
        // agree - the level is a function of the altitude, not of where the camera has been.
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

        // ---- frustum culling of the rectangles ---------------------------------
        //
        // Six planes pointing inwards, normalised, and the world position they are
        // relative to (Mat4::FrustumPlanes of the frame's camera-relative matrix, and
        // RenderCamera::WorldPosition()). Every rectangle's AABB is tested against them
        // after the list is built and before anything is recorded: an invisible rectangle
        // costs neither its sixteen root constants nor its draw, which is the whole
        // point - the clipmap covers a 4 km square and the view covers a wedge of it.
        //
        // The eye is passed with the planes because they are relative to it and the
        // rectangles are absolute: the box is moved into the eye's space here.
        //
        // While 'F' is held, SceneRenderer hands this the *frozen* planes and eye, i.e.
        // the cull camera rather than the render camera, so a wireframe fly-around shows
        // the sector the ground was allowed to draw and nothing else. Without a freeze
        // the two cameras are the same camera, frame for frame.
        void SetCullFrustum(const f32 eyeWorldPosition[3], const f32 planes[24]) noexcept;
        void ClearCullFrustum() noexcept;
        bool CullingActive() const noexcept { return m_CullActive; }

        // ---- the previous frame's depth pyramid, for the outer rings -------------
        //
        // SceneRenderer copies one coarse mip of the Hi-Z pyramid into a readback slot
        // each frame and hands it here before UpdateLods runs. CullRects then asks, for
        // every frustum-visible rectangle of ring 2 and outward, whether the pyramid
        // proves the *whole* box hidden behind something nearer - and drops only those.
        //
        // Everything about the test leans conservative, because a false "hidden" is a
        // hole in the ground: the box is projected with the matrix the pyramid was
        // built with (so the footprint lands where the depth was rasterised), the
        // footprint takes the maximum over every mip texel it touches (a larger
        // farthest can only make culling harder), and the slack grows with how far the
        // camera has moved since that pyramid was built - twice the distance, which is
        // the bound on how much a move of d metres can change a separation. The ring 0
        // block and ring 1 are never tested: the ground under the camera is the ground
        // the player is standing on, and cutting it is never a saving.
        void SetHiZCull(const f32* mipData, u32 mipWidth, u32 mipHeight, u32 rowPitchTexels,
                        u32 baseWidth, u32 baseHeight,
                        const f32 viewProjection[16], const f32 pyramidEye[3],
                        const f32 testEye[3]) noexcept;
        void ClearHiZCull() noexcept { m_HiZCullValid = false; }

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

        // What the cull pass kept and what it threw away. Rectangles are counted
        // separately from triangles because they are different costs: a rectangle is a
        // draw and sixteen root constants, a triangle is the geometry inside it.
        u32 VisibleRectCount() const noexcept { return m_VisibleRects; }
        u32 CulledRectCount() const noexcept { return m_CulledRects; }
        u32 VisibleTriangleCount() const noexcept { return m_VisibleTriangles; }
        u32 CulledTriangleCount() const noexcept { return m_CulledTriangles; }
        // The two tests that threw a rectangle away, kept apart: the frustum knows the
        // view, the Hi-Z test knows what was already drawn in front of it. The summary
        // prints both splits, while CulledRectCount stays the *total* - the number the
        // drawn pair has to add up to.
        u32 FrustumCulledRectCount() const noexcept { return m_CulledFrustumRects; }
        u32 HiZCulledRectCount() const noexcept { return m_CulledHiZRects; }
        u32 FrustumCulledTriangleCount() const noexcept { return m_CulledFrustumTriangles; }
        u32 HiZCulledTriangleCount() const noexcept { return m_CulledHiZTriangles; }
        bool HiZCullActive() const noexcept { return m_HiZCullValid; }
        bool RectVisible(u32 index) const noexcept
        {
            return (index < m_RectCount) ? m_Rects[index].Visible : false;
        }

        // How many rectangle edges carry a seam bit: the fixed 2:1 seams between a ring and
        // the one outside it. Reported rather than assumed - a ring that forgot its mask
        // draws a crack, and a ring that stitched an internal edge draws a dent.
        u32 StitchedEdgeCount() const noexcept { return m_StitchedEdges; }

        // The snapped centre the rings are built around, in world metres.
        // The centre the maps, the trace and the near grid are anchored on: the block's,
        // i.e. ring 0's. Every ring has its own now - see RingCentreX/RingCentreZ - and the
        // two are the same number only for ring 0.
        f32 CentreX() const noexcept { return m_CentreX; }
        f32 CentreZ() const noexcept { return m_CentreZ; }

        // Ring `ring`'s own snapped centre. This is what the ring's rectangle list and its
        // vertex lattice are built from, and what the tests check is a multiple of that
        // ring's 2 * cell grid. The morph ramp is *not* measured from it: the ramp follows
        // the live camera, which is the point of the ramp.
        f32 RingCentreX(u32 ring) const noexcept
        {
            return m_RingCentreX[(ring < kLodCount) ? ring : 0u];
        }
        f32 RingCentreZ(u32 ring) const noexcept
        {
            return m_RingCentreZ[(ring < kLodCount) ? ring : 0u];
        }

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
        // One rectangle into the draw list. The centre is the *ring's*, and the two cell
        // offsets are where the rectangle's first vertex sits in that ring's grid - they
        // travel into b0 because the shader's morph decides "odd vertex" from them.
        void AppendRect(const TerrainDetail::ClippedRect& clipped, u32 ring, u32 lod) noexcept;
        void RefreshCounters() noexcept;
        void CullRects() noexcept;
        bool HiZOccluded(const Rect& rect) const noexcept;

        // The world height field on the GPU: an R32_FLOAT texture, and the one-descriptor
        // table (the bindless heap slot) root parameter [2] points at. The sampler is not
        // here - it is static in the root signature.
        bool CreateHeightmapTexture(ID3D12Device* device,
                                    ID3D12CommandQueue* uploadQueue,
                                    Rhi::BindlessHeap& bindlessHeap,
                                    const wchar_t* path) noexcept;

        // The albedo array, same shape as the height field's above: read the cooked
        // .vtex (never fatally - bad file = neutral stub), create the four-layer BC1
        // texture, upload every subresource, register one array SRV. Sets
        // m_AlbedoSlot/m_AlbedoTable/m_HasCustomTextures, which Record() binds and
        // hands to b0.
        bool CreateAlbedoTexture(ID3D12Device* device,
                                 ID3D12CommandQueue* uploadQueue,
                                 Rhi::BindlessHeap& bindlessHeap,
                                 const wchar_t* path) noexcept;

        // The normal map array, same shape as the albedo's above: read the cooked
        // .vtex (never fatally - bad file = flat stub), create the four-layer BC5
        // texture, upload every subresource, register one array SRV. Sets
        // m_NormalsSlot/m_NormalsTable/m_HasCustomNormals, which Record() binds and
        // hands to b0.
        bool CreateNormalsTexture(ID3D12Device* device,
                                  ID3D12CommandQueue* uploadQueue,
                                  Rhi::BindlessHeap& bindlessHeap,
                                  const wchar_t* path) noexcept;

        Rhi::RootSignature m_RootSignature;
        Rhi::PipelineState m_Solid;
        Rhi::PipelineState m_Wireframe;
        Rhi::PipelineState m_LandmarkPipeline;
        ID3D12Resource* m_HeightmapTexture = nullptr;
        D3D12_GPU_DESCRIPTOR_HANDLE m_HeightmapTable = {};
        u32 m_HeightmapSlot = 0u;

        // The albedo array: BC1 layers in one resource, one array SRV, one table handle
        // - and the flag the pixel shader branches on. A failed file leaves the neutral
        // stub texture (flag 0), never a missing binding: t2 is always valid.
        ID3D12Resource* m_AlbedoTexture = nullptr;
        D3D12_GPU_DESCRIPTOR_HANDLE m_AlbedoTable = {};
        u32 m_AlbedoSlot = 0u;
        u32 m_HasCustomTextures = 0u;

        // The normal map array: BC5 layers in one resource, one array SRV, one
        // table handle - and the flag the pixel shader branches on. A failed file
        // leaves the flat stub texture (flag 0), never a missing binding: t3 is
        // always valid, exactly like t2 above.
        ID3D12Resource* m_NormalsTexture = nullptr;
        D3D12_GPU_DESCRIPTOR_HANDLE m_NormalsTable = {};
        u32 m_NormalsSlot = 0u;
        u32 m_HasCustomNormals = 0u;
        Rhi::BindlessHeap* m_BindlessHeap = nullptr;    // borrowed: the slot is released on Shutdown
        bool m_Enabled = true;
        bool m_WireframeEnabled = false;
        bool m_LandmarksEnabled = false;
        Landmark m_Landmarks[kLandmarkMax] = {};
        u32 m_LandmarkCount = 0u;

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

        f32 m_CullEye[3] = { 0.0f, 0.0f, 0.0f };   // world position the planes are relative to
        f32 m_CullPlanes[24] = {};                 // left, right, bottom, top, near, far
        bool m_CullActive = false;
        u32 m_VisibleRects = 0;
        u32 m_CulledRects = 0;                     // total: frustum + Hi-Z
        u32 m_VisibleTriangles = 0;
        u32 m_CulledTriangles = 0;
        u32 m_CulledFrustumRects = 0;
        u32 m_CulledFrustumTriangles = 0;
        u32 m_CulledHiZRects = 0;
        u32 m_CulledHiZTriangles = 0;

        // The pyramid shadow the Hi-Z test reads: one mip, the matrix and eye it was
        // built with, and the eye the current frame's rectangles are judged from. The
        // pointer only lives between SetHiZCull and the end of the frame's CullRects -
        // it names the mapped readback slot, which is unmapped before the frame ends.
        const f32* m_HiZData = nullptr;
        u32 m_HiZWidth = 0u;
        u32 m_HiZHeight = 0u;
        u32 m_HiZRowPitch = 0u;                    // texels, not bytes
        u32 m_HiZBaseWidth = 0u;                   // the screen extent the mip came from
        u32 m_HiZBaseHeight = 0u;
        f32 m_HiZViewProjection[16] = {};
        f32 m_HiZEye[3] = {};
        f32 m_HiZTestEye[3] = {};
        bool m_HiZCullValid = false;

        f32 m_CentreX = 0.0f;                                  // ring 0's centre
        f32 m_CentreZ = 0.0f;
        f32 m_RingCentreX[kLodCount] = {};                     // one snapped centre per ring
        f32 m_RingCentreZ[kLodCount] = {};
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

        // The skirt quads reuse the ground's corner order with one grid column hanging
        // below the other, so their winding is NOT the ground's: each of the four
        // curtains has to come out front-facing from outside its rectangle, or
        // CULL_MODE_BACK would eat the very sliver it is there to cover. The proof
        // builds all eight skirt triangles in cell units - the ground column of the
        // quad at y = 0, the dropped one at y = -1 - and checks the outward component
        // of (v1 - v0) x (v2 - v0), the same way WindingNormalY checks +Y.
        struct SkirtPoint
        {
            f32 X;
            f32 Y;
            f32 Z;
        };

        constexpr SkirtPoint SkirtCorner(u32 side, u32 corner) noexcept
        {
            const GridCorner g = CornerOffset(corner);
            if (side < 2u)
            {
                // -X (side 0) and +X (side 1): the curtain lies in a plane of constant
                // X, and on -X the FIRST grid offset of the quad is the dropped column
                // while on +X it is the LAST - the skirt ring is the first quad on the
                // negative side of an axis and the last on the positive one.
                const bool dropped = (side == 0u) ? (g.X == 0.0f) : (g.X != 0.0f);
                return SkirtPoint{ (side == 0u) ? 0.0f : 1.0f, dropped ? -1.0f : 0.0f, g.Z };
            }
            const bool dropped = (side == 2u) ? (g.Z == 0.0f) : (g.Z != 0.0f);
            return SkirtPoint{ g.X, dropped ? -1.0f : 0.0f, (side == 2u) ? 0.0f : 1.0f };
        }

        constexpr bool SkirtFacesOut() noexcept
        {
            for (u32 side = 0u; side < 4u; ++side)
            {
                for (u32 triangle = 0u; triangle < 2u; ++triangle)
                {
                    const SkirtPoint a = SkirtCorner(side, triangle * 3u);
                    const SkirtPoint b = SkirtCorner(side, triangle * 3u + 1u);
                    const SkirtPoint c = SkirtCorner(side, triangle * 3u + 2u);
                    const f32 nx = (b.Y - a.Y) * (c.Z - a.Z) - (b.Z - a.Z) * (c.Y - a.Y);
                    const f32 nz = (b.X - a.X) * (c.Y - a.Y) - (b.Y - a.Y) * (c.X - a.X);
                    const f32 outward = (side == 0u) ? -nx
                                       : (side == 1u) ? nx
                                       : (side == 2u) ? -nz : nz;
                    if (outward <= 0.0f) return false;
                }
            }
            return true;
        }
    }

    static_assert(TerrainDetail::WindingFacesUp(),
                  "the terrain quads must face +Y: D3D12_CULL_MODE_BACK with "
                  "FrontCounterClockwise = FALSE keeps a triangle whose right-hand-rule normal "
                  "points away from the viewer, and a rectangle that faces down is one culled away");

    static_assert(TerrainDetail::SkirtFacesOut(),
                  "the skirt curtains must face out of their rectangle: CULL_MODE_BACK keeps "
                  "only the outward side, and a curtain facing into its own rectangle would "
                  "be invisible from every position that needs it");

    static_assert(TerrainDetail::DrawnQuads(TerrainDetail::kRingCellsPerSide,
                                            TerrainDetail::kRingCellsPerSide) == (66u * 66u),
                  "a full rectangle draws 66 x 66 quads: 64 x 64 of ground plus the skirt ring");

    static_assert((TerrainDetail::SkirtDepthMetres(0.5f) == 4.0f) &&
                      (TerrainDetail::SkirtDepthMetres(128.0f) == 64.0f),
                  "the skirt drops 4 m on the fine cells and half a cell on the coarse ones");
}
