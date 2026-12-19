// -----------------------------------------------------------------------------
// MeshTable.hlsl - the portable twin of Mesh.hlsl.
//
// Same GPU-driven path (one ExecuteIndirect draw, SV_InstanceID indexes the
// visible list, vertex pulling, camera-relative object centres, the 8-byte vertex
// and the 16-byte object record), but the buffers are reached through an unbounded
// SRV descriptor table at t0/space0 instead of ResourceDescriptorHeap[], and the
// shader model is 6.0.
//
// That keeps the renderer usable on devices and runtimes without SM 6.6 heap
// indexing: the CPU-side data and the draw call are identical, only the
// descriptor plumbing differs (see 02_RHI/RootSignature.h,
// BindingMode::DescriptorTable). The slot numbers mean the same thing in both
// modes, because the table spans the whole bindless heap.
// -----------------------------------------------------------------------------

struct GpuObject
{
    float3 Center;      // camera-relative position, metres (f32: the double math already happened)
    uint   Packed;      // [31:16] scale, UNORM16 over [0, 64] m | [15:0] colour, RGB565
};

static const float kObjectScaleRange = 64.0f;

float ObjectScale(GpuObject object)
{
    return (float)(object.Packed >> 16u) * (kObjectScaleRange / 65535.0f);
}

// The bounding sphere of a scaled unit cube. sqrt(3) with a hair of slack: the
// radius only ever makes a rejection *harder*, and the packed scale is quantised
// to about a millimetre, so the derived radius must never come out smaller than
// the one the CPU used to compute. The 1.15 margin over the half-diagonal is the
// agreed value - every mirror of this formula carries it, bit for bit.
float ObjectRadius(GpuObject object)
{
    return ObjectScale(object) * 1.9918584f;
}

float3 ObjectColor(GpuObject object)
{
    const uint packed = object.Packed & 0xFFFFu;
    return float3((float)((packed >> 11u) & 31u) * (1.0f / 31.0f),
                  (float)((packed >> 5u) & 63u) * (1.0f / 63.0f),
                  (float)(packed & 31u) * (1.0f / 31.0f));
}

struct CubeVertex
{
    float3 Position;    // SNORM16 corners of the unit cube: exact
    uint   Normal;      // octahedral 8.8 word (see FaceIndexOf)
};

float DecodeSnorm16(uint raw)
{
    // Sign-extend the low 16 bits and divide: -32767..32767 -> -1..+1.
    return (float)(asint(raw << 16u) >> 16) / 32767.0f;
}

float3 DecodeOctahedral(uint oct)
{
    const float2 e = (float2((oct >> 8u) & 255u, oct & 255u) - 128.0f) * (1.0f / 127.0f);
    float3 n = float3(e, 1.0f - abs(e.x) - abs(e.y));
    if (n.z < 0.0f)
    {
        n.xy = (1.0f - abs(n.yx)) * float2((n.x >= 0.0f) ? 1.0f : -1.0f,
                                           (n.y >= 0.0f) ? 1.0f : -1.0f);
    }
    return normalize(n);
}

// Which palette entry (Geometry::kCubeFaceColor: +X, -X, +Y, -Y, +Z, -Z) a normal
// names. The cube's normals are axis-aligned, so the dominant component is exact
// even after the 8-bit quantisation.
uint FaceIndexOf(float3 n)
{
    const float3 a = abs(n);
    if ((a.x >= a.y) && (a.x >= a.z)) return (n.x >= 0.0f) ? 0u : 1u;
    if (a.y >= a.z) return (n.y >= 0.0f) ? 2u : 3u;
    return (n.z >= 0.0f) ? 4u : 5u;
}

// word 0: [15:0] x, [31:16] y      word 1: [15:0] z, [31:16] normal
CubeVertex DecodeCubeVertex(uint2 words)
{
    CubeVertex vertex;
    vertex.Position = float3(DecodeSnorm16(words.x), DecodeSnorm16(words.x >> 16u),
                             DecodeSnorm16(words.y));
    vertex.Normal = words.y >> 16u;
    return vertex;
}

// b0: 32-bit root constants, copied while the command list is recorded.
struct DrawConstants
{
    uint VertexSlot;    // bindless slot of the unit-cube vertex data
    uint VisibleSlot;   // bindless slot of the compacted visible object indices
    uint ObjectSlot;    // bindless slot of the camera-relative object array
    uint VertexCount;   // 36
    uint TriangleSlot;  // bindless slot of the compacted triangle stream
    uint VertexShift;   // 8: a stream entry is (object << 8) | vertex
    uint MeshletSlot;   // bindless slot of the cooked cluster table (unused here)
    uint ObjectCount;   // object records in the instance buffer, for the clamp below
};

// b1: root CBV, written into the upload ring every frame.
struct FrameConstants
{
    row_major float4x4 ViewProjection;   // camera at the origin, so no rebasing here
    float4 FaceColor[6];                 // the cube face palette, in face order
};

ConstantBuffer<FrameConstants> g_Frame : register(b1);
ConstantBuffer<DrawConstants>  g_Draw  : register(b0);

// The unbounded array: descriptor index == bindless slot index.
ByteAddressBuffer g_Buffers[] : register(t0, space0);

struct VsOutput
{
    float4 Position : SV_Position;
    float3 Color    : COLOR;
    float3 WorldPos : WORLDPOS;
};

VsOutput VSMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    ByteAddressBuffer vertices = g_Buffers[g_Draw.VertexSlot];
    ByteAddressBuffer visible  = g_Buffers[g_Draw.VisibleSlot];
    ByteAddressBuffer objects  = g_Buffers[g_Draw.ObjectSlot];

    // visible[instanceId] -> object index -> one 16-byte object record. Clamped, not
    // trusted: see the note in Mesh.hlsl - an out-of-range load is a device removal.
    const uint objectIndex = min(visible.Load(instanceId * 4u), g_Draw.ObjectCount - 1u);
    const float4 centerAndPacked = asfloat(objects.Load4(objectIndex * 16u));

    GpuObject object;
    object.Center = centerAndPacked.xyz;
    object.Packed = asuint(centerAndPacked.w);

    const CubeVertex vertex = DecodeCubeVertex(vertices.Load2(vertexId * 8u));

    const float4 worldPosition = float4((vertex.Position * ObjectScale(object)) + object.Center, 1.0f);

    VsOutput output;
    output.Position = mul(g_Frame.ViewProjection, worldPosition);
    // The cube is baked per face: the vertex names its face, the palette gives it
    // the colour that face always had. The object colour tints the result.
    output.Color = g_Frame.FaceColor[FaceIndexOf(DecodeOctahedral(vertex.Normal))].rgb *
                   ObjectColor(object);
    output.WorldPos = worldPosition.xyz;
    return output;
}

// -----------------------------------------------------------------------------
// VSMainTriangles - the same geometry, driven by the triangle stream.
//
// One ExecuteIndirect draw covers every triangle the two culling levels let
// through: the draw is a plain (non-indexed) draw of 3 * triangles vertices with
// triangle-list topology, and SV_VertexID is the position in the compact stream.
// Each entry is a packed (object, mesh-local vertex) pair written by the compute
// pass, so there is no index buffer, no input layout and nothing for the CPU to
// know. Vertices are not shared between triangles here: the stream is a list of
// triangles, which is what makes compaction possible in the first place.
// -----------------------------------------------------------------------------
VsOutput VSMainTriangles(uint vertexId : SV_VertexID)
{
    ByteAddressBuffer triangles = g_Buffers[g_Draw.TriangleSlot];
    ByteAddressBuffer objects   = g_Buffers[g_Draw.ObjectSlot];
    ByteAddressBuffer vertices  = g_Buffers[g_Draw.VertexSlot];

    const uint packed = triangles.Load(vertexId * 4u);
    const uint objectIndex = min(packed >> g_Draw.VertexShift, g_Draw.ObjectCount - 1u);
    const uint localVertex = min(packed & ((1u << g_Draw.VertexShift) - 1u), g_Draw.VertexCount - 1u);

    const float4 centerAndPacked = asfloat(objects.Load4(objectIndex * 16u));

    GpuObject object;
    object.Center = centerAndPacked.xyz;
    object.Packed = asuint(centerAndPacked.w);

    const CubeVertex vertex = DecodeCubeVertex(vertices.Load2(localVertex * 8u));

    const float4 worldPosition = float4((vertex.Position * ObjectScale(object)) + object.Center, 1.0f);

    VsOutput output;
    output.Position = mul(g_Frame.ViewProjection, worldPosition);
    output.Color = g_Frame.FaceColor[FaceIndexOf(DecodeOctahedral(vertex.Normal))].rgb *
                   ObjectColor(object);
    output.WorldPos = worldPosition.xyz;
    return output;
}

float4 PSMain(VsOutput input) : SV_Target
{
    // Flat shading from screen-space derivatives: no normals are needed for
    // lighting, and the cube's faces are planar, so the reconstructed normal is
    // exact. The stored normal is used for one thing only - naming the face whose
    // colour this vertex carries.
    const float3 normal = normalize(cross(ddx(input.WorldPos), ddy(input.WorldPos)));
    const float3 lightDirection = normalize(float3(0.45f, 0.80f, -0.40f));

    const float lambert = abs(dot(normal, lightDirection));
    const float3 shaded = input.Color * (0.30f + 0.70f * lambert);

    return float4(shaded, 1.0f);
}
