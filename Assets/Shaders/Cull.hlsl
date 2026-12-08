// -----------------------------------------------------------------------------
// Cull.hlsl - GPU frustum culling for the whole scene, in one dispatch.
//
// 10 000 objects live in a structured array of camera-relative records. Each
// thread tests one object's bounding sphere against the six frustum planes, and a
// survivor atomically appends its index to the visible list.
//
// BuildArguments then turns the counter into D3D12_DRAW_ARGUMENTS for the mesh
// pass: VertexCountPerInstance = 36 (the unit cube), InstanceCount = the number of
// objects that survived. The runtime hands that memory straight to ExecuteIndirect,
// so the CPU never learns how many objects are visible: one dispatch in, one
// indirect draw out, no readback, no stall.
//
// Bindings are root descriptors, not heap slots: a compute pass that lives
// entirely in the cull pipeline needs no descriptor heap at all, and root
// descriptors work from resource binding tier 1 upwards with any shader model.
// That is what lets the same culling shader serve both bindless variants of the
// mesh pass.
//
// Both entry points are compiled from this file by 05_AssetCooker into
// Assets/Cooked/Shaders/Cull.cs.dxil and CullArgs.cs.dxil, both as cs_6_0.
//
// Why 6.0 and not 6.6: nothing in this file needs more. Root descriptors and root
// constants are a D3D12 feature, not a shader-model one, there are no wave
// intrinsics and no ResourceDescriptorHeap[] access. Targeting 6.0 keeps the blob
// acceptable to every D3D12 runtime; a cs_6_6 blob is refused outright by a
// device (or OS) that tops out lower, and the refusal is E_INVALIDARG - the same
// code as a genuinely broken pipeline, which is a bad diagnostic to leave lying
// around for a pass that gains nothing from it.
//
// Layouts are mirrored by 03_Renderer/GpuScene.h and 03_Renderer/CullPipeline.h;
// keep them in sync.
// -----------------------------------------------------------------------------

struct GpuObject
{
    float3 Center;      // camera-relative position, metres
    float  Radius;      // bounding sphere radius
    float3 Color;
    float  Scale;
};

struct DrawArguments
{
    uint VertexCountPerInstance;
    uint InstanceCount;
    uint StartVertexLocation;
    uint StartInstanceLocation;
};

// b0: 32-bit root constants (see CullPipeline::CullConstants).
//   6 planes * 4 floats = 24 DWORDs, plus four scalars = 28, well inside the
//   D3D12 limit of 64 DWORDs per root parameter.
struct CullConstants
{
    float4 FrustumPlanes[6];    // xyz = inward normal, w = distance
    uint   ObjectCount;
    uint   VertexCount;         // vertices per object (36)
    uint   VisibleCapacity;     // size of the visible list, as a safety clamp
    uint   Reserved;
};

ConstantBuffer<CullConstants> g_Cull : register(b0);

StructuredBuffer<GpuObject> g_Objects  : register(t0);   // camera-relative input

RWStructuredBuffer<uint>    g_Visible  : register(u0);   // compacted object indices
RWStructuredBuffer<uint>    g_Counter  : register(u1);   // [0] = last visible count, [1] = append index
RWStructuredBuffer<DrawArguments> g_Args : register(u2); // what ExecuteIndirect consumes

// A sphere is outside the plane when its centre is deeper than one radius behind
// it. Planes arrive normalised, so `radius` can be added directly.
bool SphereInsidePlane(float4 plane, float3 center, float radius)
{
    return (dot(plane.xyz, center) + plane.w + radius) >= 0.0f;
}

[numthreads(64, 1, 1)]
void CSMain(uint3 threadId : SV_DispatchThreadID)
{
    if (threadId.x >= g_Cull.ObjectCount) return;

    const GpuObject object = g_Objects[threadId.x];

    // Reject as soon as one plane proves the sphere is outside: the common case
    // for a camera looking at a small part of a ten-kilometre field is failing on
    // the first or second plane, so the early out matters.
    [unroll]
    for (uint planeIndex = 0; planeIndex < 6u; ++planeIndex)
    {
        if (!SphereInsidePlane(g_Cull.FrustumPlanes[planeIndex], object.Center, object.Radius))
        {
            return;
        }
    }

    // Atomic append: the slot in the compacted list becomes SV_InstanceID.
    uint slot;
    InterlockedAdd(g_Counter[1], 1u, slot);
    if (slot < g_Cull.VisibleCapacity)
    {
        g_Visible[slot] = threadId.x;
    }
}

// A separate dispatch, so every culling thread has already finished: the draw
// arguments are derived from the final counter value, not from a race.
[numthreads(1, 1, 1)]
void BuildArguments(uint3 threadId : SV_DispatchThreadID)
{
    if ((threadId.x != 0u) || (threadId.y != 0u) || (threadId.z != 0u)) return;

    const uint visibleCount = min(g_Counter[1], g_Cull.VisibleCapacity);

    DrawArguments output;
    output.VertexCountPerInstance = g_Cull.VertexCount;
    output.InstanceCount = visibleCount;      // everything the culling pass kept
    output.StartVertexLocation = 0;
    output.StartInstanceLocation = 0;
    g_Args[0] = output;

    // Hand the count to the telemetry readback, and reset the append index so the
    // next frame starts from an empty list without a second CPU-side clear.
    g_Counter[0] = visibleCount;
    g_Counter[1] = 0u;
}
