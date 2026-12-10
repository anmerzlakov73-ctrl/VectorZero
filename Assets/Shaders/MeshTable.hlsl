// -----------------------------------------------------------------------------
// MeshTable.hlsl - the portable twin of Mesh.hlsl.
//
// Same GPU-driven path (one ExecuteIndirect draw, SV_InstanceID indexes the
// visible list, vertex pulling, camera-relative object centres), but the buffers
// are reached through an unbounded SRV descriptor table at t0/space0 instead of
// ResourceDescriptorHeap[], and the shader model is 6.0.
//
// That keeps the renderer usable on devices and runtimes without SM 6.6 heap
// indexing: the CPU-side data and the draw call are identical, only the
// descriptor plumbing differs (see 02_RHI/RootSignature.h,
// BindingMode::DescriptorTable). The slot numbers mean the same thing in both
// modes, because the table spans the whole bindless heap.
// -----------------------------------------------------------------------------

struct GpuObject
{
    float3 Center;      // camera-relative position, metres
    float  Radius;
    float3 Color;
    float  Scale;
};

struct DrawConstants
{
    uint VertexSlot;
    uint VisibleSlot;
    uint ObjectSlot;
    uint VertexCount;
    uint TriangleSlot;
    uint VertexShift;
    uint MeshletSlot;
    uint Reserved;
};

struct FrameConstants
{
    row_major float4x4 ViewProjection;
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

    const uint objectIndex = visible.Load(instanceId * 4u);
    const uint objectOffset = objectIndex * 32u;
    const float4 centerRadius = asfloat(objects.Load4(objectOffset));
    const float4 colorScale = asfloat(objects.Load4(objectOffset + 16u));

    const uint vertexOffset = vertexId * 24u;
    const float3 localPosition = asfloat(vertices.Load3(vertexOffset));
    const float3 localColor    = asfloat(vertices.Load3(vertexOffset + 12u));

    const float4 worldPosition = float4((localPosition * colorScale.w) + centerRadius.xyz, 1.0f);

    VsOutput output;
    output.Position = mul(g_Frame.ViewProjection, worldPosition);
    output.Color = localColor * colorScale.rgb;
    output.WorldPos = worldPosition.xyz;
    return output;
}

// The triangle-stream variant of VSMain (see Mesh.hlsl for the reasoning): the
// stream entry is pulled by SV_VertexID, the object record and the mesh vertex by
// the fields it packs. Identical maths, portable descriptor table instead of
// ResourceDescriptorHeap[].
VsOutput VSMainTriangles(uint vertexId : SV_VertexID)
{
    ByteAddressBuffer triangles = g_Buffers[g_Draw.TriangleSlot];
    ByteAddressBuffer objects   = g_Buffers[g_Draw.ObjectSlot];
    ByteAddressBuffer vertices  = g_Buffers[g_Draw.VertexSlot];

    const uint packed = triangles.Load(vertexId * 4u);
    const uint objectIndex = packed >> g_Draw.VertexShift;
    const uint localVertex = packed & ((1u << g_Draw.VertexShift) - 1u);

    const uint objectOffset = objectIndex * 32u;
    const float4 centerRadius = asfloat(objects.Load4(objectOffset));
    const float4 colorScale = asfloat(objects.Load4(objectOffset + 16u));

    const uint vertexOffset = localVertex * 24u;
    const float3 localPosition = asfloat(vertices.Load3(vertexOffset));
    const float3 localColor    = asfloat(vertices.Load3(vertexOffset + 12u));

    const float4 worldPosition = float4((localPosition * colorScale.w) + centerRadius.xyz, 1.0f);

    VsOutput output;
    output.Position = mul(g_Frame.ViewProjection, worldPosition);
    output.Color = localColor * colorScale.rgb;
    output.WorldPos = worldPosition.xyz;
    return output;
}

float4 PSMain(VsOutput input) : SV_Target
{
    const float3 normal = normalize(cross(ddx(input.WorldPos), ddy(input.WorldPos)));
    const float3 lightDirection = normalize(float3(0.45f, 0.80f, -0.40f));

    const float lambert = abs(dot(normal, lightDirection));
    const float3 shaded = input.Color * (0.30f + 0.70f * lambert);

    return float4(shaded, 1.0f);
}
