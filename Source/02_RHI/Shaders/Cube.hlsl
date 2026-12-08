// -----------------------------------------------------------------------------
// Cube.hlsl - the first real 3D pipeline of the engine.
//
// Two techniques are on display here, both enabled by Shader Model 6.6:
//
//   * Vertex pulling: there is no input layout and no vertex buffer binding.
//     The vertex shader receives SV_VertexID and reads positions/colours out of
//     a raw ByteAddressBuffer itself, so the pipeline state has an empty
//     input-layout and the IA never touches a buffer.
//
//   * Bindless resources: that ByteAddressBuffer is reached through
//     ResourceDescriptorHeap[slot], where the slot comes from the bindless heap
//     of 02_RHI. There is no descriptor table in the root signature at all -
//     the only root parameter is a block of 32-bit root constants.
//
// Bindings (see RootSignature.h):
//   b0 - 32-bit root constants, copied while the command list is recorded: the
//        bindless slot and the layout of the vertex data;
//   b1 - a root CBV pointing into the upload ring: the two matrices, which have
//        to live in GPU memory because the GPU reads them at execution time.
//
// `row_major` matches the engine's Mat4 layout (row-major storage, column
// vectors), so the CPU uploads the matrices byte-for-byte.
//
// Compiled offline by dxc (Shader Model 6.6 is required for
// ResourceDescriptorHeap); see Tools/CompileShaders.cmd and ShaderLibrary.cpp.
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
    uint VertexHeapSlot;                 // bindless slot of the vertex buffer
    uint VertexStride;                   // bytes per vertex (24)
    uint VertexCount;                    // vertices in the buffer (36)
    uint Padding;                        // keeps the block a multiple of 16 bytes
};

ConstantBuffer<FrameMatrices> g_Matrices : register(b1);
ConstantBuffer<DrawConstants> g_Draw     : register(b0);

struct VsOutput
{
    float4 Position : SV_Position;
    float3 Color    : COLOR;
    float3 WorldPos : WORLDPOS;
};

VsOutput VSMain(uint vertexId : SV_VertexID)
{
    // Bindless fetch: the heap slot is a plain 32-bit root constant.
    ByteAddressBuffer vertices = ResourceDescriptorHeap[g_Draw.VertexHeapSlot];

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
    // Screen-space derivatives give a flat per-face normal without shipping one
    // in the vertex data - enough to make the flat-shaded cube read as solid.
    const float3 normal = normalize(cross(ddx(input.WorldPos), ddy(input.WorldPos)));
    const float3 lightDirection = normalize(float3(0.45f, 0.80f, -0.40f));

    // abs(): the derivative normal's sign depends on winding, so use it as an
    // orientation-free key light instead of a signed N.L term.
    const float lambert = abs(dot(normal, lightDirection));
    const float3 shaded = input.Color * (0.30f + 0.70f * lambert);

    return float4(shaded, 1.0f);
}
