// -----------------------------------------------------------------------------
// Terrain.vs.hlsl - the terrain patch, generated entirely from SV_VertexID.
//
// No vertex buffer, no index buffer, no input layout, no bindless slot: one patch of
// the ground is described by four numbers - PatchOriginX/Z, GridResolution and
// CellSize - and enumerated by the vertex shader. That makes the terrain MVP the
// cheapest possible proof of the pull-vertex pipeline - if this draws, the root
// signature, the camera-relative convention and the winding order are all right, with
// nothing else in the way.
//
// One draw per patch: the CPU picks a level per patch from the distance to the camera,
// writes that level's GridResolution (16/8/4/2 quads) and CellSize (2/4/8/16 m) into
// the root constants and draws 6 * GridResolution^2 vertices. Nothing here branches on
// the level: the same arithmetic places a coarser grid, so all four levels and both
// fill modes re-use this one compiled shader and one pipeline state per fill mode.
//
// Seams: where a neighbour is one level coarser, this patch has twice as many vertices
// along the shared edge as the neighbour has, and the odd ones are T-junctions - they
// hang off the neighbour's segment and the wave lifts them off it, which is a crack.
// StitchMask names those edges, and for every odd vertex on one the height is replaced
// by the average of its two even neighbours' heights: the odd vertex keeps its place on
// the segment (it is exactly the midpoint in x and z) and gets the height that keeps it
// on the straight line, so both patches describe the same edge and nothing is missing.
//
//   vertexId -> quad = vertexId / 6, corner = vertexId % 6
//   quad     -> (x, z) cell index;  corner -> one of the two triangles
//
// 6 vertices per quad (1 536 for a patch at LOD 0, 24 at LOD 3) is what "no index
// buffer" costs: the four shared corners are submitted twice. Even 64 patches at the
// finest level - 98 304 vertices - are a rounding error next to the indirect draws of
// the streamed world, and it buys ground that cannot be corrupted by a stale buffer or
// a wrong stride.
//
// Winding: clockwise as seen from above, i.e. the right-hand-rule normal
// (v1 - v0) x (v2 - v0) points up - the same rule the unit cube is proven against
// at compile time (01_Core/Geometry/UnitCube.h) and the only one that survives
// D3D12_CULL_MODE_BACK with FrontCounterClockwise = FALSE. TerrainPass.h repeats
// the corner order and static_asserts the two triangles' normals, so a change to
// this table fails the build instead of making the ground disappear.
//
// Camera-relative: the patch is placed in absolute world coordinates and the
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
    uint  GridResolution;   // quads along each axis of *this* patch: 16, 8, 4 or 2
    uint  VertexCount;      // 6 * GridResolution^2: 1 536 / 384 / 96 / 24
    uint  FillMode;         // 0 solid, 1 wireframe (the PSO decides; this is the tint)
    float CellSize;         // metres between neighbours: 2, 4, 8 or 16
    float PatchOriginX;     // world metres of the patch's minimum corner
    float PatchOriginZ;     //   (8 x 8 patches of 32 m over [-128, +128])
    uint  StitchMask;       // 1: +Z coarser, 2: -Z coarser, 4: +X coarser, 8: -X coarser
};

// Mirrors TerrainDetail in TerrainPass.h. The name is the direction of the neighbour
// that is coarser than this patch is.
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
    float4 WaveParams;                  // x = amplitude, y = frequency x, z = frequency z,
                                        // w = amplitude of the diagonal ripple
};

ConstantBuffer<TerrainConstants> g_Terrain : register(b0);
ConstantBuffer<TerrainFrame>     g_Frame   : register(b1);

// The height field. Deliberately analytic and small: sin/cos of two frequencies
// plus one diagonal ripple, amplitude of a couple of metres, so the patch reads as
// rolling ground from the demo camera without ever needing a heightmap or a
// collision query. Wavelengths are far longer than the 2 m step, otherwise the
// grid would sample the wave into a moire pattern rather than a shape.
float TerrainHeight(float2 xz)
{
    const float amplitude = g_Frame.WaveParams.x;
    const float frequencyX = g_Frame.WaveParams.y;
    const float frequencyZ = g_Frame.WaveParams.z;
    const float diagonal = g_Frame.WaveParams.w;

    return amplitude * sin(xz.x * frequencyX) * cos(xz.y * frequencyZ) +
           diagonal * sin((xz.x + xz.y) * (frequencyX * 2.0f));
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
};

VsOutput VSMain(uint vertexId : SV_VertexID)
{
    const uint quadsPerSide = max(g_Terrain.GridResolution, 1u);
    const uint quadCount = quadsPerSide * quadsPerSide;

    // Clamped, not trusted: the draw's vertex count comes from the same constants,
    // but a shader that would read outside its own grid is a bug that shows up as
    // geometry in the wrong place, and a clamp turns it into a degenerate triangle.
    const uint quad = min(vertexId / 6u, quadCount - 1u);
    const uint corner = vertexId % 6u;

    uint dx = 0u;
    uint dz = 0u;
    CornerOffset(corner, dx, dz);

    const uint cellX = min((quad % quadsPerSide) + dx, quadsPerSide);
    const uint cellZ = min((quad / quadsPerSide) + dz, quadsPerSide);

    // Grid space -> world metres. Cell 0 is the patch's minimum corner and cell
    // GridResolution its maximum one, whatever the level: CellSize doubles as
    // GridResolution halves, so the patch keeps its 32 m and only the spacing inside it
    // changes.
    const float2 xz = float2(g_Terrain.PatchOriginX, g_Terrain.PatchOriginZ) +
                      float2((float)cellX, (float)cellZ) * g_Terrain.CellSize;

    float height = TerrainHeight(xz);

    // ---- the seam -----------------------------------------------------------------
    //
    // Only the odd vertices of a stitched edge are T-junctions; corners are even (every
    // level's edge has an even number of quads), so a corner never takes this branch.
    // The odd vertex is already the midpoint in x and z, so putting its height halfway
    // between its two even neighbours puts it on the coarser neighbour's segment, in
    // three dimensions, exactly.
    const float step = g_Terrain.CellSize;
    const uint  mask = g_Terrain.StitchMask;
    if (((mask & kStitchPositiveZ) != 0u) && (cellZ == quadsPerSide) && ((cellX & 1u) != 0u))
    {
        height = 0.5f * (TerrainHeight(xz + float2(-step, 0.0f)) + TerrainHeight(xz + float2(step, 0.0f)));
    }
    else if (((mask & kStitchNegativeZ) != 0u) && (cellZ == 0u) && ((cellX & 1u) != 0u))
    {
        height = 0.5f * (TerrainHeight(xz + float2(-step, 0.0f)) + TerrainHeight(xz + float2(step, 0.0f)));
    }
    else if (((mask & kStitchPositiveX) != 0u) && (cellX == quadsPerSide) && ((cellZ & 1u) != 0u))
    {
        height = 0.5f * (TerrainHeight(xz + float2(0.0f, -step)) + TerrainHeight(xz + float2(0.0f, step)));
    }
    else if (((mask & kStitchNegativeX) != 0u) && (cellX == 0u) && ((cellZ & 1u) != 0u))
    {
        height = 0.5f * (TerrainHeight(xz + float2(0.0f, -step)) + TerrainHeight(xz + float2(0.0f, step)));
    }

    // The one line that makes this camera-relative: the patch is expressed in
    // world metres, the matrix' eye is the origin, so the camera position is
    // subtracted here (in f32, after the subtraction the numbers are small again).
    const float3 relative = float3(xz.x, height, xz.y) - g_Frame.CameraPosition.xyz;

    VsOutput output;
    output.Position = mul(g_Frame.ViewProjection, float4(relative, 1.0f));
    return output;
}
