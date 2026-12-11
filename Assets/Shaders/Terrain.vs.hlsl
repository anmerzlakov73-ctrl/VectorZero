// -----------------------------------------------------------------------------
// Terrain.vs.hlsl - the terrain patch, generated entirely from SV_VertexID.
//
// No vertex buffer, no index buffer, no input layout, no bindless slot: a regular
// 256 m x 256 m patch centred on the origin is described by two numbers -
// GridResolution and CellSize - and enumerated by the vertex shader. That makes the
// terrain MVP the cheapest possible proof of the pull-vertex pipeline - if this
// draws, the root signature, the camera-relative convention and the winding order
// are all right, with nothing else in the way.
//
// Levels of detail: the patch is always 256 m across, so GridResolution * CellSize is
// 256 at every level. LOD 0 is 128 quads of 2 m, and each step halves the resolution
// and doubles the cell (64 x 4 m, 32 x 8 m, 16 x 16 m). Nothing here branches on the
// level: the same arithmetic places a coarser grid, which is why switching levels
// re-uses this one compiled shader and one pipeline state.
//
//   vertexId -> quad = vertexId / 6, corner = vertexId % 6
//   quad     -> (x, z) cell index;  corner -> one of the two triangles
//
// 6 vertices per quad (98 304 at LOD 0, 1 536 at LOD 3) is what "no index buffer"
// costs: the four shared corners are submitted twice. Even the finest draw is a
// rounding error next to the indirect draws of the streamed world, and it buys a
// patch that cannot be corrupted by a stale buffer or a wrong stride.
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
    uint  GridResolution;   // quads along each axis: 128, 64, 32 or 16
    uint  VertexCount;      // 6 * GridResolution^2: 98 304 / 24 576 / 6 144 / 1 536
    uint  FillMode;         // 0 solid, 1 wireframe (the PSO decides; this is the tint)
    float CellSize;         // metres between neighbours: 2, 4, 8 or 16
    float HalfExtent;       // 128.0 m at every level: the patch spans [-128, +128]
    uint  Reserved0;
    uint  Reserved1;
    uint  Reserved2;
};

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

    // Grid space -> metres. cell 0 sits at -HalfExtent and cell GridResolution at
    // +HalfExtent, whatever the level: CellSize shrinks as GridResolution grows, so the
    // patch keeps its 256 m and only the spacing inside it changes.
    const float2 xz = float2((float)cellX, (float)cellZ) * g_Terrain.CellSize -
                      g_Terrain.HalfExtent;

    // The one line that makes this camera-relative: the patch is expressed in
    // world metres, the matrix' eye is the origin, so the camera position is
    // subtracted here (in f32, after the subtraction the numbers are small again).
    const float3 relative = float3(xz.x, TerrainHeight(xz), xz.y) - g_Frame.CameraPosition.xyz;

    VsOutput output;
    output.Position = mul(g_Frame.ViewProjection, float4(relative, 1.0f));
    return output;
}
