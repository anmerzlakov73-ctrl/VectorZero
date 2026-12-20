// -----------------------------------------------------------------------------
// TerrainLandmarks.hlsl - the scale references on 'B', and nothing else.
//
// The archipelago is 4 km across and nothing in it has a known size, so on a GPU the eye
// has no way to tell a 20 m cliff from a 200 m one. 'B' drops up to 64 references on the
// islands: trees with a 12..18 m trunk and a 4 x 4 m crown, and 4 x 4 m blocks. They are
// placed by the CPU (TerrainPass::CollectLandmarks: a jittered 16 x 16 lattice, land above
// 2 m, slope under 0.34), so this file only has to draw one box.
//
// One box, from SV_VertexID, with no vertex buffer and no instance buffer: the draw is
// 72 vertices for a tree (trunk then crown) or 36 for a block, and b0 carries the eight
// numbers that describe it. The root signature, b1 and t1 are the terrain's, unchanged -
// which is why the scale references cost two shader blobs and no new state at all.
//
// Culling is off for this pipeline (see TerrainPass::Initialize): a box seen from inside
// is a box whose far faces are drawn and then lose the depth test, which is exactly right,
// where back-face culling would turn a camera standing at the foot of a tree into a hole.
// -----------------------------------------------------------------------------

// b0, *not* the rectangle TerrainConstants describes: the same sixteen DWORDs, read as
// one landmark. TerrainPass::LandmarkConstants is the other half of this struct.
struct LandmarkConstants
{
    float CentreX;          // world metres
    float CentreZ;
    float GroundY;          // the ground under the landmark: the box stands on it
    float TrunkHeight;      // 12 .. 18 m for a tree, 4 m for a block
    float CrownRadius;      // 2 m: half of the 4 x 4 m crown
    float CrownHeight;      // 4 m
    float BlockSide;        // tree: the trunk's 0.35 m half-width; block: 2 m (half of 4)
    uint  Kind;             // 0 tree (trunk + crown), 1 block (one box)
    uint  VertexCount;      // 72 for a tree, 36 for a block
    uint  FillMode;         // 0 solid, 1 wireframe
    uint  Index;            // which landmark of the field, for the trace
    uint  Pad0;             // written, so the block never carries stale bytes
    uint  Pad1;             // the terrain's b0 is sixteen DWORDs; this block has to be too
    uint  Pad2;
    uint  Pad3;
    uint  Pad4;
};

// The terrain's frame block, field for field: the light and the camera. Kept in both files
// the way TerrainConstants already is, because TerrainPass::FrameConstants is the one
// definition and it is static_asserted at 176 bytes.
struct TerrainFrame
{
    row_major float4x4 ViewProjection;
    float4 CameraPosition;
    float4 BaseColor;
    float4 SunDirection;
    float4 SunColour;
    float4 AmbientSky;
    float4 AmbientGround;
    float4 HazeColour;
};

ConstantBuffer<LandmarkConstants> g_Landmark : register(b0);
ConstantBuffer<TerrainFrame>      g_Frame    : register(b1);

struct LandmarkVsOutput
{
    float4 Position : SV_Position;
    float3 World    : TEXCOORD0;
    float3 Normal   : TEXCOORD1;
};

// Which axis a face is perpendicular to, and which side of it: face 0..5 is -X +X -Y +Y
// -Z +Z, so the normal is a unit basis vector and the two coordinates in the face's plane
// come from the corner.
void FaceCorner(uint face, uint corner, out float3 position, out float3 normal)
{
    // A C B | B C D, the same six corners as the ground's quads.
    const uint u = ((corner == 2u) || (corner == 3u) || (corner == 4u)) ? 1u : 0u;
    const uint v = ((corner == 1u) || (corner == 4u) || (corner == 5u)) ? 1u : 0u;

    const uint axis = face / 2u;
    const uint side = face % 2u;
    const float s = (side == 0u) ? -1.0f : 1.0f;

    float3 local;
    if (axis == 0u)      local = float3(s, (float)u * 2.0f - 1.0f, (float)v * 2.0f - 1.0f);
    else if (axis == 1u) local = float3((float)u * 2.0f - 1.0f, s, (float)v * 2.0f - 1.0f);
    else                 local = float3((float)u * 2.0f - 1.0f, (float)v * 2.0f - 1.0f, s);

    normal = float3((axis == 0u) ? s : 0.0f,
                    (axis == 1u) ? s : 0.0f,
                    (axis == 2u) ? s : 0.0f);
    position = local;
}

LandmarkVsOutput LandmarkVS(uint vertexId : SV_VertexID)
{
    const uint boxVertex = vertexId % 36u;
    const uint boxIndex = (g_Landmark.Kind == 0u) ? (vertexId / 36u) : 0u;

    const uint face = boxVertex / 6u;
    const uint corner = boxVertex % 6u;

    float3 unit;
    float3 normal;
    FaceCorner(face, corner, unit, normal);

    // Which box, and how big: a tree is a trunk and a crown, a block is one cube.
    float3 centre;
    float3 halfExtent;
    if (g_Landmark.Kind == 0u && boxIndex == 0u)
    {
        centre = float3(g_Landmark.CentreX,
                        g_Landmark.GroundY + (g_Landmark.TrunkHeight * 0.5f),
                        g_Landmark.CentreZ);
        halfExtent = float3(g_Landmark.BlockSide,
                            g_Landmark.TrunkHeight * 0.5f,
                            g_Landmark.BlockSide);
    }
    else if (g_Landmark.Kind == 0u)
    {
        centre = float3(g_Landmark.CentreX,
                        g_Landmark.GroundY + g_Landmark.TrunkHeight +
                            (g_Landmark.CrownHeight * 0.5f),
                        g_Landmark.CentreZ);
        halfExtent = float3(g_Landmark.CrownRadius,
                            g_Landmark.CrownHeight * 0.5f,
                            g_Landmark.CrownRadius);
    }
    else
    {
        centre = float3(g_Landmark.CentreX,
                        g_Landmark.GroundY + g_Landmark.BlockSide,
                        g_Landmark.CentreZ);
        halfExtent = float3(g_Landmark.BlockSide, g_Landmark.BlockSide, g_Landmark.BlockSide);
    }

    const float3 world = centre + unit * halfExtent;
    const float3 relative = world - g_Frame.CameraPosition.xyz;

    LandmarkVsOutput output;
    output.Position = mul(g_Frame.ViewProjection, float4(relative, 1.0f));
    output.World = world;
    output.Normal = normal;
    return output;
}

// A trunk is brown, a crown is the green of the hills it stands on, a block is the grey of
// a survey marker. Lit by the same sun and sky the ground uses, so a tree that is meant to
// be 15 m tall casts the same kind of shadow-free contrast as the slope behind it.
float4 LandmarkPS(LandmarkVsOutput input) : SV_Target
{
    const float3 trunkColour = float3(0.230f, 0.165f, 0.105f);
    const float3 crownColour = float3(0.135f, 0.260f, 0.120f);
    const float3 blockColour = float3(0.560f, 0.560f, 0.575f);

    float3 albedo = blockColour;
    if (g_Landmark.Kind == 0u)
    {
        // One compare on world Y tells the two boxes of the same draw apart: the crown's
        // lowest vertex is the top of the trunk, exactly.
        albedo = (input.World.y >= (g_Landmark.GroundY + g_Landmark.TrunkHeight))
                     ? crownColour
                     : trunkColour;
    }

    const float3 normal = normalize(input.Normal);
    const float3 sunDirection = normalize(g_Frame.SunDirection.xyz);
    const float lambert = saturate(dot(normal, sunDirection));
    const float3 ambient = lerp(g_Frame.AmbientGround.rgb, g_Frame.AmbientSky.rgb,
                                saturate((normal.y * 0.5f) + 0.5f));

    const float3 colour = albedo * ((g_Frame.SunColour.rgb * lambert) + ambient);
    return float4(saturate(colour), 1.0f);
}
