// -----------------------------------------------------------------------------
// Terrain.ps.hlsl - a technical height ramp, and nothing else.
//
// The terrain MVP exists to prove the pass, not to look like a holiday brochure: no
// texture, no normal map, no lighting model, no sky, no water plane. What it does have is
// one thing the geometry needs in order to be *read* - a monochrome ramp by altitude - so
// that on a 4 km archipelago the shape of the coasts, the terraced plateaus and the
// ridged peaks is legible without a sun and without art:
//
//      y < 0 m            the sea floor: near-black, darker the deeper it goes
//      0 .. 15 m          the shore: light, warm sand, the brightest band on purpose
//      15 .. 120 m        the plateaus and hills: matte mid grey, the terraces visible as
//                         bands of one shade, with a soft vertical gradient so a plateau
//                         edge against a slope still reads
//      120 .. 150 m       the climb out of the plateau band into rock
//      y >= 150 m         the volcanic peaks: the lightest rock, almost white
//
// Both terrain pipelines render through this shader, so the solid fill and the wireframe
// differ in exactly one place - D3D12_RASTERIZER_DESC.FillMode in the PSO - and the
// wireframe also differs *here*, deliberately: a wireframe drawn in the fill colours is
// unreadable against the ground behind it, so it keeps the one bright line colour from
// the frame constants. A picture that changes when 'G' is pressed is a picture of the same
// geometry either way.
//
// Everything is a function of one interpolant, the absolute world height from the vertex
// shader. No derivatives, no branches on the rectangle, no per-level tint: the same height
// gets the same colour whichever ring happened to draw it, which is what keeps the seams
// invisible - a band that followed the *level* would draw a line at every ring boundary.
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
    float4 BaseColor;   // the wireframe's one line colour - and the last field there is: the
                        // ground's *shape* is a texture at t1 in the vertex shader and its
                        // *colour* is the height ramp below, so this block is 96 bytes and
                        // the two shaders agree on it (TerrainPass::FrameConstants
                        // static_asserts the same size)
};

ConstantBuffer<TerrainConstants> g_Terrain : register(b0);
ConstantBuffer<TerrainFrame>     g_Frame   : register(b1);

struct PsInput
{
    float4 Position : SV_Position;
    float  Height   : TEXCOORD0;    // absolute world Y in metres
};

float3 MixColour(float3 low, float3 high, float t)
{
    return low + (high - low) * saturate(t);
}

// The ramp. The stops are the request's bands (0, 15, 120, 150 m) with the water split at
// -22 and -6 m so the deep straits and the shallow lagoons are different darks, which is
// what makes the coastline legible from the air.
float3 HeightColour(float y)
{
    const float3 abyss   = float3(0.045f, 0.055f, 0.075f);   // -36 m and below
    const float3 shelf   = float3(0.10f, 0.13f, 0.17f);      // -22 .. -6 m
    const float3 lagoon  = float3(0.17f, 0.24f, 0.28f);      // -6 .. -1 m
    const float3 sand    = float3(0.62f, 0.58f, 0.44f);      // the shore, 0 .. 15 m
    const float3 plain   = float3(0.34f, 0.38f, 0.26f);      // terraced plateau, 15 .. 120 m
    const float3 hills   = float3(0.26f, 0.31f, 0.21f);      // the same band, higher and darker
    const float3 rock    = float3(0.74f, 0.74f, 0.72f);      // 150 m and up

    float3 colour = abyss;
    colour = MixColour(colour, shelf,  (y + 22.0f) * (1.0f / 16.0f));   // -22 .. -6
    colour = MixColour(colour, lagoon, (y + 6.0f) * (1.0f / 5.0f));      //  -6 .. -1
    colour = MixColour(colour, sand,   (y + 1.0f) * (1.0f / 4.0f));      //  -1 ..  3
    colour = MixColour(colour, plain,  (y - 3.0f) * (1.0f / 15.0f));     //   3 .. 18
    colour = MixColour(colour, hills,  (y - 18.0f) * (1.0f / 102.0f));   //  18 .. 120
    colour = MixColour(colour, rock,   (y - 120.0f) * (1.0f / 30.0f));   // 120 .. 150

    // One per cent per metre of a very slight vertical gradient above the shore, so a
    // plateau's edge against the slope below it still separates where both are "plain".
    const float lift = saturate((y - 15.0f) * (1.0f / 400.0f)) * 0.06f;
    return colour + lift;
}

float4 PSMain(PsInput input) : SV_Target
{
    // The wireframe keeps the one bright line colour: it is drawn to be followed, and a
    // 2 m cell on a 4 km field is thin enough already.
    if (g_Terrain.FillMode != 0u)
    {
        return float4(saturate(g_Frame.BaseColor.rgb * 1.6f), 1.0f);
    }

    return float4(HeightColour(input.Height), 1.0f);
}
