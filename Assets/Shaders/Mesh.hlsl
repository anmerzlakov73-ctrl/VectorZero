// -----------------------------------------------------------------------------
// Mesh.hlsl - GPU-driven, vertex-pulling mesh shading (Shader Model 6.6).
//
// One ExecuteIndirect draw covers the whole visible scene. There is no vertex
// buffer description and no input layout: the vertex shader works out everything
// from two numbers the runtime never has to supply -
//
//   SV_VertexID   -> which corner of the unit cube (36 vertices, 24 bytes each)
//   SV_InstanceID -> the position in the compacted list the culling pass wrote
//
// so the visible set never travels to the CPU. The instance id indexes the
// visible-index buffer, which holds object indices; those index the object array
// whose centres are already camera-relative (see GpuScene::WriteRelativeObjects),
// which is what keeps a cube ten kilometres away from jittering.
//
// All three buffers are raw (ByteAddressBuffer) and are addressed through the
// bindless heap by slot: ResourceDescriptorHeap[slot]. MeshTable.hlsl is the same
// shader for the portable unbounded-descriptor-table path; keep the two in step.
//
// Layouts are mirrored by 03_Renderer/GpuScene.h; keep them in sync.
// -----------------------------------------------------------------------------

struct GpuObject
{
    float3 Center;      // camera-relative position, metres
    float  Radius;      // bounding sphere radius (used by the culling pass)
    float3 Color;
    float  Scale;       // half-extent of the cube
};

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
    uint Reserved;
};

// b1: root CBV, written into the upload ring every frame.
struct FrameConstants
{
    row_major float4x4 ViewProjection;   // camera at the origin, so no rebasing here
};

ConstantBuffer<FrameConstants> g_Frame : register(b1);
ConstantBuffer<DrawConstants>  g_Draw  : register(b0);

struct VsOutput
{
    float4 Position : SV_Position;
    float3 Color    : COLOR;
    float3 WorldPos : WORLDPOS;
};

VsOutput VSMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    ByteAddressBuffer vertices = ResourceDescriptorHeap[g_Draw.VertexSlot];
    ByteAddressBuffer visible  = ResourceDescriptorHeap[g_Draw.VisibleSlot];
    ByteAddressBuffer objects  = ResourceDescriptorHeap[g_Draw.ObjectSlot];

    // visible[instanceId] -> object index -> 32-byte object record (two float4s).
    const uint objectIndex = visible.Load(instanceId * 4u);
    const uint objectOffset = objectIndex * 32u;
    const float4 centerRadius = asfloat(objects.Load4(objectOffset));
    const float4 colorScale = asfloat(objects.Load4(objectOffset + 16u));

    // The cube is baked per face colour; the object colour tints it.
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
    ByteAddressBuffer triangles = ResourceDescriptorHeap[g_Draw.TriangleSlot];
    ByteAddressBuffer objects   = ResourceDescriptorHeap[g_Draw.ObjectSlot];
    ByteAddressBuffer vertices  = ResourceDescriptorHeap[g_Draw.VertexSlot];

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
    // Flat shading from screen-space derivatives: no normals are stored, and the
    // cube's faces are planar, so the reconstructed normal is exact.
    const float3 normal = normalize(cross(ddx(input.WorldPos), ddy(input.WorldPos)));
    const float3 lightDirection = normalize(float3(0.45f, 0.80f, -0.40f));

    const float lambert = abs(dot(normal, lightDirection));
    const float3 shaded = input.Color * (0.30f + 0.70f * lambert);

    return float4(shaded, 1.0f);
}
