// -----------------------------------------------------------------------------
// CubeTable.hlsl - the portable twin of Cube.hlsl.
//
// Same vertex pulling, same flat-shaded cube, same root parameters. The single
// difference is how the vertex buffer is reached:
//
//   Cube.hlsl        ResourceDescriptorHeap[slot]        (Shader Model 6.6, tier 3)
//   CubeTable.hlsl   g_Vertices[slot]                    (unbounded SRV array, tier 2+)
//
// `g_Vertices` is an unbounded descriptor array bound at t0/space0 through a
// D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE with
// D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE - the classic bindless layout
// that every Direct3D 12 part supports, so the demo still draws on hardware (or a
// runtime) that cannot do SM 6.6 heap indexing.
//
// Only the shader model differs between the two files; the CPU side is identical
// because the slot number and the DrawConstants block are the same.
// Compiled as vs_6_0/ps_6_0 by Tools/CompileShaders.cmd.
// -----------------------------------------------------------------------------

// b1: per-frame matrices, written into UploadRingBuffer by the CPU each frame.
struct FrameMatrices
{
    row_major float4x4 ViewProjection;   // world -> clip
    row_major float4x4 World;            // model -> world
};

// b0: 32-bit root constants (must stay in sync with DemoRenderer::kRootConstantCount).
struct DrawConstants
{
    uint VertexHeapSlot;                 // descriptor index inside the SRV table
    uint VertexStride;                   // bytes per vertex (24)
    uint VertexCount;                    // vertices in the buffer (36)
    uint Padding;                        // keeps the block a multiple of 16 bytes
};

ConstantBuffer<FrameMatrices> g_Matrices : register(b1);
ConstantBuffer<DrawConstants> g_Draw     : register(b0);

// The unbounded array: descriptor index == bindless slot index.
ByteAddressBuffer g_Vertices[] : register(t0, space0);

struct VsOutput
{
    float4 Position : SV_Position;
    float3 Color    : COLOR;
    float3 WorldPos : WORLDPOS;
};

VsOutput VSMain(uint vertexId : SV_VertexID)
{
    // Descriptor-table "bindless" fetch: dynamic index into the SRV array.
    ByteAddressBuffer vertices = g_Vertices[g_Draw.VertexHeapSlot];

    const uint baseOffset = vertexId * g_Draw.VertexStride;
    const float3 localPosition = asfloat(vertices.Load3(baseOffset));
    const float3 color         = asfloat(vertices.Load3(baseOffset + 12u));

    const float4 worldPosition = mul(g_Matrices.World, float4(localPosition, 1.0f));

    VsOutput output;
    output.Position = mul(g_Matrices.ViewProjection, worldPosition);
    output.Color = color;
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
