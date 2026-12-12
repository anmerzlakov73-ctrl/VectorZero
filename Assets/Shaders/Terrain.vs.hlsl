// -----------------------------------------------------------------------------
// Terrain.vs.hlsl - one clipmap rectangle, generated entirely from SV_VertexID.
//
// No vertex buffer, no index buffer, no input layout: one rectangle of the ground is
// described by four numbers - OriginX/Z, QuadsX/Z and CellSize - and enumerated by the
// vertex shader. The one input it does read is the world height field (a texture at t1,
// see below); everything else about the ground is arithmetic. That keeps the terrain the
// cheapest possible proof of the pull-vertex pipeline - if this draws, the root
// signature, the camera-relative convention and the winding order are all right, with
// nothing else in the way.
//
// One draw per rectangle: the CPU builds seven concentric rings around a solid block under
// the camera - 57 rectangles at most, 40..50 in practice because the 4 km field clips the
// outer ones - and writes each one's grid and cell size (2/4/8/16/32/64/128/256 m, shifted
// up by the altitude bias) into the root constants. Nothing here branches on the level: the
// same arithmetic places a coarser grid, so all eight levels and both fill modes re-use this
// one compiled shader and one pipeline state per fill mode.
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
// Seams: a ring's outer square is the next ring's inner square, so at every ring boundary
// this rectangle has twice as many vertices along the shared edge as its coarser
// neighbour has, and the odd ones are T-junctions - they hang off the neighbour's segment
// and the height field lifts them off it, which is a crack. StitchMask names the edges where that
// is true, and for every odd vertex on one the height is replaced by the average of its
// two even neighbours' heights: the odd vertex keeps its place on the segment (it is
// exactly the midpoint in x and z) and gets the height that keeps it on the straight
// line, so both rectangles describe the same edge and nothing is missing. Because the
// rings are fixed, the mask is a property of the ring, not a search over neighbours.
//
//   vertexId -> quad = vertexId / 6, corner = vertexId % 6
//   quad     -> (cellX, cellZ) = (quad % QuadsX, quad / QuadsX)
//
// 6 vertices per quad is what "no index buffer" costs: the four shared corners are
// submitted twice. A whole frame of rings is ~6 000 quads at most - 36 000 vertices for
// 4 km of ground, a clipmap being cheaper than the 64-patch grid it replaced - which is a
// rounding error
// next to the indirect draws of the streamed world, and it buys ground that cannot be
// corrupted by a stale buffer or a wrong stride.
//
// Clipping: the CPU has already clipped every rectangle to the field [-2048, +2048], so
// there is no clamp here. Clamping in the shader would fold the parts of a ring that hang
// over the edge onto the border line and leave the finer ring's collapsed edge beside the
// coarser ring's edge - a crack along the field border. Clipping on the CPU keeps every
// vertex on its own ring's grid: the clip rounds out to the rectangle's own cell size.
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
// TerrainPass::DrawConstants; the runtime passes the grid it drew and the shader
// places the vertices with it, so the two can never disagree about the extent.
struct TerrainConstants
{
    uint  QuadsX;           // cells along X of *this* rectangle: 8, 12, 16, 32 ...
    uint  QuadsZ;           // cells along Z (not always equal: a ring's middles are 16 x 8)
    uint  VertexCount;      // 6 * QuadsX * QuadsZ
    uint  FillMode;         // 0 solid, 1 wireframe (the PSO decides; this is the tint)
    float CellSize;         // metres between neighbours: 2, 4, 8 or 16
    float OriginX;          // world metres of the rectangle's minimum corner
    float OriginZ;
    uint  StitchMask;       // 1: +Z coarser, 2: -Z coarser, 4: +X coarser, 8: -X coarser
};

// Mirrors TerrainDetail in TerrainPass.h. The name is the direction of the neighbour
// that is coarser than this rectangle is.
static const uint kStitchPositiveZ = 1u;
static const uint kStitchNegativeZ = 2u;
static const uint kStitchPositiveX = 4u;
static const uint kStitchNegativeX = 8u;

// b1: root CBV, written into the upload ring every frame.
struct TerrainFrame
{
    row_major float4x4 ViewProjection;  // camera at the origin, so no rebasing here
    float4 CameraPosition;              // absolute world position, w = 1
    float4 BaseColor;                   // the patch's one colour, rgb + a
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
// required in a vertex shader (no gradients), and it keeps the four rings' shared edges
// sampling identically: two vertices at the same xz get the same bits, which is what
// makes the stitch below land exactly on the coarse neighbour's segment.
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
    // Absolute world height, for the pixel shader's height bands. Not the camera-relative
    // one: the bands are 0 m, 15 m, 120 m and 150 m of *world* Y, which is the one number
    // that does not change when the camera moves.
    float  Height   : TEXCOORD0;
};

VsOutput VSMain(uint vertexId : SV_VertexID)
{
    const uint quadsX = max(g_Terrain.QuadsX, 1u);
    const uint quadsZ = max(g_Terrain.QuadsZ, 1u);
    const uint quadCount = quadsX * quadsZ;

    // Clamped, not trusted: the draw's vertex count comes from the same constants,
    // but a shader that would read outside its own grid is a bug that shows up as
    // geometry in the wrong place, and a clamp turns it into a degenerate triangle.
    const uint quad = min(vertexId / 6u, quadCount - 1u);
    const uint corner = vertexId % 6u;

    uint dx = 0u;
    uint dz = 0u;
    CornerOffset(corner, dx, dz);

    const uint cellX = min((quad % quadsX) + dx, quadsX);
    const uint cellZ = min((quad / quadsX) + dz, quadsZ);

    // Grid space -> world metres. Cell 0 is the rectangle's minimum corner and cell
    // QuadsX/Z its maximum one, whatever the level: CellSize doubles as the ring doubles,
    // so a rectangle keeps the span the CPU clipped for it and only the spacing inside it
    // changes. The CPU has already clipped to the field, so no clamp is needed here - and
    // deliberately so, see the header.
    const float step = g_Terrain.CellSize;
    const float2 xz = float2(g_Terrain.OriginX, g_Terrain.OriginZ) +
                      float2((float)cellX, (float)cellZ) * step;

    float height = TerrainHeight(xz);

    // ---- the seam -----------------------------------------------------------------
    //
    // Only the odd vertices of a stitched edge are T-junctions; corners are even (every
    // level's edge has an even number of cells), so a corner never takes this branch.
    // The odd vertex is already the midpoint in x and z, so putting its height halfway
    // between its two even neighbours puts it on the coarser neighbour's segment, in
    // three dimensions, exactly.
    const uint  mask = g_Terrain.StitchMask;
    if (((mask & kStitchPositiveZ) != 0u) && (cellZ == quadsZ) && ((cellX & 1u) != 0u))
    {
        height = 0.5f * (TerrainHeight(xz + float2(-step, 0.0f)) + TerrainHeight(xz + float2(step, 0.0f)));
    }
    else if (((mask & kStitchNegativeZ) != 0u) && (cellZ == 0u) && ((cellX & 1u) != 0u))
    {
        height = 0.5f * (TerrainHeight(xz + float2(-step, 0.0f)) + TerrainHeight(xz + float2(step, 0.0f)));
    }
    else if (((mask & kStitchPositiveX) != 0u) && (cellX == quadsX) && ((cellZ & 1u) != 0u))
    {
        height = 0.5f * (TerrainHeight(xz + float2(0.0f, -step)) + TerrainHeight(xz + float2(0.0f, step)));
    }
    else if (((mask & kStitchNegativeX) != 0u) && (cellX == 0u) && ((cellZ & 1u) != 0u))
    {
        height = 0.5f * (TerrainHeight(xz + float2(0.0f, -step)) + TerrainHeight(xz + float2(0.0f, step)));
    }

    // The one line that makes this camera-relative: the rectangle is expressed in
    // world metres, the matrix' eye is the origin, so the camera position is
    // subtracted here (in f32, after the subtraction the numbers are small again).
    const float3 relative = float3(xz.x, height, xz.y) - g_Frame.CameraPosition.xyz;

    VsOutput output;
    output.Position = mul(g_Frame.ViewProjection, float4(relative, 1.0f));
    output.Height = height;
    return output;
}
