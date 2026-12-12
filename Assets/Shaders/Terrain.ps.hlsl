// -----------------------------------------------------------------------------
// Terrain.ps.hlsl - one flat colour, and nothing else.
//
// The terrain MVP exists to prove the pass, not to look like a landscape: no
// texture, no normal map, no lighting model, no sky. Both terrain pipelines render
// through this shader, which means the solid fill and the wireframe differ in
// exactly one place - D3D12_RASTERIZER_DESC.FillMode in the PSO - and a picture
// that changes when 'G' is pressed is a picture of the same geometry.
//
// The only branch in here reads the fill mode the CPU put in the root constants
// and brightens the line colour, because a wireframe drawn in the fill colour on
// the clear background is hard to read. One colour, one shade of it.
// -----------------------------------------------------------------------------

// b0: the same eight values the vertex shader is handed, in the same order. The pixel
// shader needs one of them (the fill mode) and reads it at its x86-side offset, so the
// two structs have to agree or the tint follows the wrong DWORD. Kept field-for-field
// with TerrainConstants in Terrain.vs.hlsl, which is what TerrainPass::DrawConstants is
// static_asserted against.
struct TerrainConstants
{
    uint  QuadsX;       // cells along X of this rectangle
    uint  QuadsZ;       // cells along Z
    uint  VertexCount;  // 6 * QuadsX * QuadsZ
    uint  FillMode;     // 0 solid, 1 wireframe
    float CellSize;     // metres between neighbours
    float OriginX;      // world metres of the rectangle's minimum corner
    float OriginZ;
    uint  StitchMask;   // ring seam bits, unused here
};

struct TerrainFrame
{
    row_major float4x4 ViewProjection;
    float4 CameraPosition;
    float4 BaseColor;   // the ground's one colour - and the last field there is: the
                        // ground's *shape* is a texture at t1 in the vertex shader, not a
                        // constant, so this block is 96 bytes and the two shaders agree
                        // on it (TerrainPass::FrameConstants static_asserts the same size)
};

ConstantBuffer<TerrainConstants> g_Terrain : register(b0);
ConstantBuffer<TerrainFrame>     g_Frame   : register(b1);

// No parameters at all: the vertex shader's only output is SV_Position, which is not
// an interpolant, so there is nothing for the pixel shader to take. A flat colour
// needs nothing from the fragment either.
float4 PSMain() : SV_Target
{
    const float3 tint = (g_Terrain.FillMode != 0u) ? (g_Frame.BaseColor.rgb * 1.6f)
                                                   : g_Frame.BaseColor.rgb;
    return float4(tint, 1.0f);
}
