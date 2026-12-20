// -----------------------------------------------------------------------------
// Terrain.vs.hlsl - one clipmap rectangle, generated entirely from SV_VertexID.
//
// No vertex buffer, no index buffer, no input layout: one rectangle of the ground is
// described by the numbers in b0 - OriginX/Z, QuadsX/Z and CellSize - and enumerated by
// the vertex shader. The one input it does read is the world height field (a texture at
// t1, see below); everything else about the ground is arithmetic. That keeps the terrain
// the cheapest possible proof of the pull-vertex pipeline - if this draws, the root
// signature, the camera-relative convention and the winding order are all right, with
// nothing else in the way.
//
// One draw per rectangle: the CPU builds nine concentric rings around a solid block under
// the camera - 65 rectangles at most, and the 4 km field clips the outer ones - and writes
// each one's grid and cell size (0.5/1/2/4/8/16/32/64/128 m, shifted up by the altitude
// bias) into the root constants. Nothing here branches on the level: the same arithmetic
// places a coarser grid, so all nine levels and both fill modes re-use this one compiled
// shader and one pipeline state per fill mode.
//
// Height: the ground's shape is a texture, not a formula. TerrainHeight() samples the
// cooked height map - 2048 x 2048 R32_FLOAT over the same 4 096 m the clipmap covers,
// baked by 05_AssetCooker into Assets/Cooked/Terrain/world.heightmap.bin - through a
// single-descriptor root table at t1 and a static linear CLAMP sampler at s0. SampleLevel
// with an explicit LOD 0 is the only sample a vertex shader may issue (there are no
// gradients in a VS), and it is also exactly what the CPU's TerrainPass::SampleHeight
// does with the same bytes, so the camera the tests place 2 m above the ground and the
// ground the GPU draws are the same surface.
//
// Geomorphing, with a hard stitch where the neighbour is coarser: a ring's outer square is
// the next ring's inner square, so at every boundary this rectangle has twice as many
// vertices along the shared edge as its coarser neighbour. The patch used to *snap* the odd
// ones onto the neighbour's segments - correct, but a step: the ground changed shape along
// that line as the ring moved, and that step is what popped while walking.
//
// Now the step is spread over a wide band near the ring's edge, and the band is measured
// from the *live camera*: MorphStartMetres and MorphEndMetres are Chebyshev distances from
// CameraWorldXZ, fourteen and two of the ring's own cells inside its outer edge, so the band
// is twelve cells wide and the surface inside it re-shapes a little on every frame the player
// walks instead of all at once on the frame a ring jumps. morphFactor is 0 at the start and 1
// two cells before the edge, so the edge itself is always fully morphed. Every odd vertex -
// odd in x, in z, or both - is blended from its exact height towards the height the
// coarser grid would give it: the average of its two even neighbours along that axis, or
// the average of the four diagonal ones when it is odd in both, which is exactly the
// bilinear value of the parent quad. At the end of the ramp the blend is complete, so the
// odd vertices sit on the coarse segments to the last bit - and before it the ground is
// smooth.
//
// The ramp, though, is a claim about the camera staying inside its snap cell, and a claim
// is not a seam: on a steep slope a factor short of one opens the join as a sub-pixel
// black line. So wherever the CPU set a StitchMask bit - its own statement that the
// neighbour across that edge is coarser, whatever the hole cut and the camera did - the
// boundary line does not fade at all. An odd vertex on such an edge is forced to the
// midpoint of its two even edge neighbours, an even one keeps its exact sample, and a
// corner where two stitched edges meet is a node of the coarse grid either way: the join
// is exact at every instant, on any slope. Nothing else in the mesh is stitched, and the
// even vertices elsewhere are never touched, so a ring boundary can no longer be found by
// looking for a crease.
//
//   vertexId -> quad = vertexId / 6, corner = vertexId % 6
//   quad     -> (cellX, cellZ) = (quad % QuadsX, quad / QuadsX)
//
// 6 vertices per quad is what "no index buffer" costs: the four shared corners are
// submitted twice. A whole frame of rings is ~28 700 quads at most - 172 000 vertices for
// 4 km of ground at half-metre cells under the camera - which is still an order of
// magnitude below the streamed world's indirect draws, and it buys ground that cannot be
// corrupted by a stale buffer or a wrong stride.
//
// Clipping: the CPU has already clipped every rectangle to the field [-2048, +2048], and
// the clip rounds out to the rectangle's own cell size - which leaves a vertex or two a
// hair past the border, hanging over the edge of the map. VSMain clamps the final world
// xz back onto +/-kHalfExtent after the morph, so every rim vertex lands exactly on the
// border line whatever ring drew it: the perimeter is a clean edge from any angle outside
// the field, instead of sub-pixel gaps between overhanging triangles and the clear colour
// behind them. The clamp replaces nothing - the CPU clip is what keeps every vertex on its
// own ring's grid - it only shaves the overhang the rounding left, and because the height
// was sampled through the CLAMP sampler a vertex moved this way keeps the rim's own
// height, so the two rings that meet on the border still agree to the texel.
//
// Winding: clockwise as seen from above, i.e. the right-hand-rule normal
// (v1 - v0) x (v2 - v0) points up - the same rule the unit cube is proven against
// at compile time (01_Core/Geometry/UnitCube.h) and the only one that survives
// D3D12_CULL_MODE_BACK with FrontCounterClockwise = FALSE. TerrainPass.h repeats
// the corner order and static_asserts the two triangles' normals, so a change to
// this table fails the build instead of making the ground disappear.
//
// Camera-relative: the rectangle is placed in absolute world coordinates and the
// camera position is subtracted here, exactly like GpuScene::WriteRelativeObjects
// does for the instance array. Both passes then share one ViewProjection whose
// eye is the origin (RenderCamera::View is a LookToLH at 0,0,0), so the terrain
// and the cubes cannot disagree about where the camera is.
// -----------------------------------------------------------------------------

// b0: 32-bit root constants, copied while the command list is recorded. Mirrors
// TerrainPass::DrawConstants field for field; the runtime passes the grid it drew and the
// shader places the vertices with it, so the two can never disagree about the extent.
struct TerrainConstants
{
    uint  QuadsX;           // cells along X of *this* rectangle: 16 or 32
    uint  QuadsZ;           // cells along Z (not always equal: a ring's middles are 32 x 16)
    uint  VertexCount;      // 6 * QuadsX * QuadsZ
    uint  FillMode;         // 0 solid, 1 wireframe (the PSO decides; this is the tint)
    float CellSize;         // metres between neighbours: 0.5 .. 1024
    float OriginX;          // world metres of the rectangle's minimum corner
    float OriginZ;
    uint  StitchMask;       // 1: +Z coarser, 2: -Z coarser, 4: +X coarser, 8: -X coarser
    float CameraWorldX;     // the live camera, world metres: the ramp is measured from it
    float CameraWorldZ;
    float MorphStartMetres; // Chebyshev distance from the camera where the fade begins
    float MorphEndMetres;   // ...and where it is complete: two cells inside the ring's edge
    int   CellOffsetX;      // where the rectangle's first vertex sits in the ring's grid
    int   CellOffsetZ;      // (the clip moves it; parity comes from the world xz now,
                            // these keep the ring-local origin explicit)
    uint  AlbedoSlot;       // bindless heap slot of the BC1 albedo array (the pixel
                            // shader's direct-heap path reads it; unused here)
    uint  HasCustomTextures;// 0 = the cooked neutral stub, 1 = user texture files
    uint  NormalSlot;       // bindless heap slot of the BC5 normal array (unused here)
    uint  HasCustomNormals; // 0 = the flat (128,128) stub, 1 = user *_normal maps
};

// Mirrors TerrainDetail in TerrainPass.h. The name is the direction of the neighbour
// that is coarser than this rectangle is.
static const uint kStitchPositiveZ = 1u;
static const uint kStitchNegativeZ = 2u;
static const uint kStitchPositiveX = 4u;
static const uint kStitchNegativeX = 8u;

// The field's half-extent in metres: TerrainPass::kHalfExtent, repeated here the same way
// the height field's 4 096 m is - this shader cannot include the header, and the border
// clamp below is only honest if both sides mean the same line.
static const float kHalfExtent = 2048.0f;

// b1: root CBV, written into the upload ring every frame. Only the matrix and the camera
// are read here; the light is the pixel shader's business (see Terrain.ps.hlsl), and the
// block is one struct so both shaders describe the same 176 bytes.
struct TerrainFrame
{
    row_major float4x4 ViewProjection;  // camera at the origin, so no rebasing here
    float4 CameraPosition;              // absolute world position, w = 1
    float4 BaseColor;                   // the wireframe's line colour
    float4 SunDirection;                // xyz towards the sun, normalised
    float4 SunColour;
    float4 AmbientSky;
    float4 AmbientGround;
    float4 HazeColour;                  // rgb, w = density per metre
};

ConstantBuffer<TerrainConstants> g_Terrain : register(b0);
ConstantBuffer<TerrainFrame>     g_Frame   : register(b1);

// The world height field, and the only sampled texture in the tree.
//
// t1, a single-descriptor root table of its own - not a slot in the unbounded t0 table -
// because this shader is compiled once and used by both binding modes: the direct-heap
// mode cannot be named here (a vs_6_0 blob has no ResourceDescriptorHeap[]), and a table
// it *can* name works in either mode. s0 is a static sampler in the root signature:
// linear filtering, CLAMP addressing, so a vertex on the field's edge reads the edge
// texel instead of wrapping to the opposite side.
//
// Mirrors 01_Core/Math/HeightField.h: one texel per 2 m over 4 096 m centred on the
// origin, row 0 at z = -2048, x fastest. SampleLevel(.., 0) with an explicit LOD is
// required in a vertex shader (no gradients), and it keeps the rings' shared edges
// sampling identically: two vertices at the same xz get the same bits, which is what
// makes the morph land exactly on the coarse neighbour's surface.
Texture2D<float> g_Heightmap : register(t1);
SamplerState     g_LinearClamp : register(s0);

float TerrainHeight(float2 xz)
{
    // The field is centred on the origin and 4 096 m across: uv 0 is -2048 m, uv 1 is
    // +2048 m. Both numbers come from HeightField::kHalfMetres / kMetres; this shader is
    // the one reader that cannot include that header, so they are repeated here - and
    // TerrainPass.h static_asserts that the clipmap's field is the same 4 096 m, which is
    // what keeps the repetition honest.
    const float2 uv = (xz + float2(2048.0f, 2048.0f)) * (1.0f / 4096.0f);
    return g_Heightmap.SampleLevel(g_LinearClamp, uv, 0.0f);
}

// Corner offsets of the six vertices of one quad, in the order the draw submits
// them: A C B | B C D, with
//
//   A = (0, 0)   B = (1, 0)   C = (0, 1)   D = (1, 1)
//
// which is the pair of triangles TerrainPass.h proves faces up. Written as
// arithmetic rather than a lookup table: a dynamically indexed local array is an
// indexable temp in DXIL, and there is no reason to pay for one here.
void CornerOffset(uint corner, out uint dx, out uint dz)
{
    const bool secondTriangle = (corner >= 3u);
    const uint local = secondTriangle ? (corner - 3u) : corner;

    dx = secondTriangle ? ((local != 1u) ? 1u : 0u) : ((local == 2u) ? 1u : 0u);
    dz = secondTriangle ? ((local >= 1u) ? 1u : 0u) : ((local == 1u) ? 1u : 0u);
}

struct VsOutput
{
    float4 Position : SV_Position;
    // Absolute world position. The pixel shader needs xz for the micro-relief (which is
    // world-space noise, so the same patch of ground looks the same whichever ring drew
    // it) and the whole point for the distance haze.
    float3 World    : TEXCOORD0;
};

VsOutput VSMain(uint vertexId : SV_VertexID)
{
    // The drawn grid is two quads wider than the clipped surface on every side: the
    // inner cellsX x cellsZ quads are the ground, the ring of quads around them is a
    // vertical skirt that hangs from the rectangle's own edge - same XZ, dropped by
    // SkirtDepth - and closes every crack the two rings at a seam can disagree by: a
    // T-vertex, a rounding sliver on a steep slope, a diagonal one ring splits
    // differently than the other. The vertex count the CPU draws comes from the same
    // (QuadsX + 2) * (QuadsZ + 2) rule (TerrainDetail::DrawnQuads), so the two grids
    // cannot drift apart.
    const uint cellsX = max(g_Terrain.QuadsX, 1u);
    const uint cellsZ = max(g_Terrain.QuadsZ, 1u);
    const uint quadsX = cellsX + 2u;
    const uint quadsZ = cellsZ + 2u;
    const uint quadCount = quadsX * quadsZ;

    // Clamped, not trusted: the draw's vertex count comes from the same constants,
    // but a shader that would read outside its own grid is a bug that shows up as
    // geometry in the wrong place, and a clamp turns it into a degenerate triangle.
    const uint quad = min(vertexId / 6u, quadCount - 1u);
    const uint corner = vertexId % 6u;

    uint dx = 0u;
    uint dz = 0u;
    CornerOffset(corner, dx, dz);

    // Grid position in the expanded grid: 0 and cells + 2 are the skirt's columns and
    // rows, 1..cells + 1 are the ground. A skirt vertex takes the edge vertex's cell -
    // the same XZ, the same height, computed by the same morph and the same stitch -
    // and is dropped at the very end, so the curtain's top edge IS the surface's edge,
    // bit for bit.
    const uint gridX = min((quad % quadsX) + dx, quadsX);
    const uint gridZ = min((quad / quadsX) + dz, quadsZ);
    const bool skirtX = (gridX == 0u) || (gridX == quadsX);
    const bool skirtZ = (gridZ == 0u) || (gridZ == quadsZ);
    const uint cellX = min(max(gridX, 1u), cellsX + 1u) - 1u;
    const uint cellZ = min(max(gridZ, 1u), cellsZ + 1u) - 1u;

    // Grid space -> world metres. Cell 0 is the rectangle's minimum corner and cell
    // QuadsX/Z its maximum one, whatever the level: CellSize doubles as the ring doubles,
    // so a rectangle keeps the span the CPU clipped for it and only the spacing inside it
    // changes. The CPU clip keeps this on the ring's grid; the border itself is clamped
    // after the morph, below - which is why xz is not const: the clamp rewrites it.
    const float cellStep = g_Terrain.CellSize;
    float2 xz = float2(g_Terrain.OriginX, g_Terrain.OriginZ) +
                float2((float)cellX, (float)cellZ) * cellStep;

    float height = TerrainHeight(xz);

    // ---- the geomorph ---------------------------------------------------------------
    //
    // Distance from the *live camera*, in the Chebyshev metric the rings are square in. The
    // ramp begins at MorphStartMetres and is complete at MorphEndMetres, which the CPU sets
    // to fourteen and two of the ring's own cells inside its outer edge. Both come from the
    // same block as the rectangle, so the band a rectangle morphs over is the band its own
    // cell size implies.
    //
    // Measured from the camera and not from the ring's snapped centre, and that is the whole
    // of the difference between a smooth transition and a step: the centre stands still for
    // a whole 2 * cell and then jumps, so a ramp tied to it only moves on the frame of the
    // jump, and the ground re-shapes in one frame. The camera moves every frame, so the band
    // slides across the ring continuously and each vertex's blend follows it. The margin on
    // the far side is what makes that safe: the camera is at most one cell from the ring's
    // centre (the snap is two cells), so every vertex on the ring's outer edge is at least
    // 32 - 1 = 31 cells away while the ramp is complete at 30 - so every edge vertex is
    // fully morphed at every instant, before and after a jump.
    const float2 cameraXZ = float2(g_Terrain.CameraWorldX, g_Terrain.CameraWorldZ);
    const float dist = max(abs(xz.x - cameraXZ.x), abs(xz.y - cameraXZ.y));
    const float ramp = max(g_Terrain.MorphEndMetres - g_Terrain.MorphStartMetres, 1.0e-4f);
    const float morph = saturate((dist - g_Terrain.MorphStartMetres) / ramp);

    // Parity comes from the *world* position, not from CellOffset + the local cell: the
    // ring's lattice is world-aligned - every centre snaps to two of its own cells on a
    // grid that runs from the world origin, and SnapToGrid puts even a clamped centre
    // back onto that grid - so round(world / CellSize) is the vertex's cell index on the
    // ring's grid, always an integer. Even is exactly what the coarser neighbour also
    // has (its snap is two of this ring's cells, so both lattices coincide), which is
    // what makes the blend land on its segments; odd is the midpoint of one of them.
    // One rule that depends on neither CellOffset nor the hole's offset and holds on
    // every rectangle of every ring, wherever the clip moved the rectangle's origin.
    // (int) and not static_cast: HLSL rejects the C++-style cast outright, and the file
    // above already spells its float casts the C way for the same reason.
    const int gridCellX = (int)round(xz.x / cellStep);
    const int gridCellZ = (int)round(xz.y / cellStep);
    const bool oddX = ((abs(gridCellX) & 1) != 0);
    const bool oddZ = ((abs(gridCellZ) & 1) != 0);

    // ---- the hard stitch on a coarser neighbour's edge ------------------------------
    //
    // A StitchMask bit means the rectangle across that edge is at the next coarser
    // level: 1/2 for a +Z/-Z edge, 4/8 for +X/-X. On such an edge the odd vertex must
    // sit exactly on the neighbour's segment - the midpoint of its two even neighbours
    // along the edge - or the two rings disagree by a fraction of a cell of height and
    // the background shows through as a black hairline, steepest where the slope is.
    // The morph would take it there too, but only once its factor reaches one; this
    // forces it, independent of the camera and of where the hole was cut.
    //
    // Along a +Z/-Z edge the neighbour's segment runs in X, so the average is over the
    // X neighbours (+/- one CellSize); along +X/-X it runs in Z. An even vertex on the
    // edge is a node of the coarse grid - both rings sample it identically - and a
    // corner where two stitched edges meet is even in both axes and is left exactly as
    // sampled, which is the coarse node the join has to agree on.
    // The edge cells of the SURFACE (0 and cellsX/Z), not of the expanded grid: the
    // skirt's outermost columns are not part of the seam and carry no stitch.
    const uint stitch = g_Terrain.StitchMask;
    const bool stitchedZ = ((cellZ == 0u) && ((stitch & kStitchNegativeZ) != 0u)) ||
                           ((cellZ == cellsZ) && ((stitch & kStitchPositiveZ) != 0u));
    const bool stitchedX = ((cellX == 0u) && ((stitch & kStitchNegativeX) != 0u)) ||
                           ((cellX == cellsX) && ((stitch & kStitchPositiveX) != 0u));

    // No artificial dip on the pulled vertex: the average is the honest meeting line
    // of the two rings, and forcing it five centimetres down made the fine edge sink
    // under the coarse one - with CULL_MODE_BACK that opened a dotted black line along
    // every boundary. Whatever sub-pixel rounding the rasteriser can still find at the
    // seam, the skirt hanging around this rectangle catches.
    if (stitchedZ && oddX)
    {
        height = 0.5f * (TerrainHeight(xz + float2(-cellStep, 0.0f)) +
                         TerrainHeight(xz + float2(cellStep, 0.0f)));
    }
    else if (stitchedX && oddZ)
    {
        height = 0.5f * (TerrainHeight(xz + float2(0.0f, -cellStep)) +
                         TerrainHeight(xz + float2(0.0f, cellStep)));
    }
    else if (!stitchedZ && !stitchedX && (morph > 0.0f))
    {
        float coarse = height;
        if (oddX && oddZ)
        {
            // Odd in both: the four diagonal neighbours average to the parent quad's value
            // at this very point, which is the bilinear surface the coarse ring draws.
            coarse = 0.25f * (TerrainHeight(xz + float2(-cellStep, -cellStep)) +
                              TerrainHeight(xz + float2(cellStep, -cellStep)) +
                              TerrainHeight(xz + float2(-cellStep, cellStep)) +
                              TerrainHeight(xz + float2(cellStep, cellStep)));
        }
        else if (oddX)
        {
            coarse = 0.5f * (TerrainHeight(xz + float2(-cellStep, 0.0f)) +
                             TerrainHeight(xz + float2(cellStep, 0.0f)));
        }
        else if (oddZ)
        {
            coarse = 0.5f * (TerrainHeight(xz + float2(0.0f, -cellStep)) +
                             TerrainHeight(xz + float2(0.0f, cellStep)));
        }

        height = lerp(height, coarse, morph);
    }
    // Anything left on a stitched edge is an even vertex: a node of the coarse grid,
    // already exact, never touched.

    // The CPU clip rounds out to the rectangle's own cell, so a vertex can sit past the
    // field's border by up to one cell of its ring. Pull that last overhang back onto the
    // border: every rim vertex lands on exactly +/-kHalfExtent, the perimeter is a clean
    // line from outside the map, and no triangle hangs over it to open a sub-pixel gap
    // onto the clear colour. The height was sampled through the CLAMP sampler, so a
    // vertex moved this way keeps the rim's own height.
    xz = clamp(xz, -kHalfExtent, kHalfExtent);

    // The skirt drops straight down from the edge it shares with the surface: deep
    // enough to swallow any disagreement a seam can still carry (the hard stitch makes
    // that sub-pixel, so four metres is a wall, not a bandage), and never shallower
    // than half of the cell this rectangle is drawn at - the coarser the ring, the
    // wider the cracks it has to hide. The curtain's top was kept bit-identical to
    // the surface's edge above (same cell, same morph, same stitch), so nothing can
    // open between the two, and a corner - skirt on both axes - drops exactly once.
    if (skirtX || skirtZ)
    {
        height -= max(4.0f, cellStep * 0.5f);
    }

    // The one line that makes this camera-relative: the rectangle is expressed in
    // world metres, the matrix' eye is the origin, so the camera position is
    // subtracted here (in f32, after the subtraction the numbers are small again).
    const float3 world = float3(xz.x, height, xz.y);
    const float3 relative = world - g_Frame.CameraPosition.xyz;

    VsOutput output;
    output.Position = mul(g_Frame.ViewProjection, float4(relative, 1.0f));
    output.World = world;
    return output;
}
