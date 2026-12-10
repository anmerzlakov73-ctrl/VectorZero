// -----------------------------------------------------------------------------
// TriangleCull.hlsl - two-level geometry culling: cluster cones, then triangles.
//
// The instance culling pass (Cull.hlsl) answers "which objects are visible". This
// file answers the next question - "which *triangles* of those objects are worth
// submitting" - and it is where the framebuffer stops being handed geometry that
// cannot possibly contribute:
//
//   Level 1 (ConeCull): one thread per (visible instance, meshlet). The meshlet's
//     normal cone is tested against the direction from the camera to the cluster.
//     A cluster whose whole cone points away is rejected with one dot product,
//     before a single vertex is transformed, and every triangle it owns is
//     accounted for in one InterlockedAdd.
//
//   Level 2 (TriangleCull): one thread per (surviving cluster, triangle). The three
//     vertices are pulled, transformed to clip space here, and the triangle is
//     tested in screen space: back-facing (signed 2D area), outside the frustum
//     (all three corners beyond one clip plane), and sub-pixel (its screen-space
//     bounding box contains no pixel centre). Survivors are appended to a compact
//     stream of packed (instance, vertex) pairs.
//
//   BuildTriangleArguments: turns the stream's length into D3D12_DRAW_ARGUMENTS.
//     A separate dispatch, because the count is only final once every culling
//     thread has finished.
//
// Why the survivors are a *vertex* stream and not an index buffer: the draw reads
// this buffer through SV_VertexID (one entry per vertex of the draw, three per
// triangle, triangle-list topology), and the vertex shader decodes
// (instance, vertex) from it. That is vertex pulling all the way down - no
// IASetIndexBuffer, no IA vertex buffer, no input layout - and it keeps the whole
// visible set on the GPU: the CPU never learns how many triangles survived, it
// only issues the ExecuteIndirect that reads the arguments written here.
//
// Sign conventions, because both are easy to get backwards and both fail quietly:
//
//   * Front face. D3D12_CULL_MODE_BACK with FrontCounterClockwise = FALSE calls a
//     triangle front-facing when its vertices run clockwise in *render-target*
//     space (x right, y down). In that space the signed area
//         a = (p1 - p0) x (p2 - p0)
//     is positive for a front face, so a back face is a <= 0.
//   * Cone. The meshlet stores the axis (mean outward normal, mesh-local, and the
//     instances are unscaled cubes, so it stays valid after scaling) and the sine
//     of the cone's half-angle. With `u` the camera-to-cluster direction, a
//     cluster is provably back-facing when
//         dot(u, axis) >= sin(halfAngle) + radius / distance
//     The two extra terms are the conservatism: a cluster whose own extent still
//     reaches in front of the camera is never culled, no matter what its normals
//     say. Objects close to the camera therefore fall through to level 2, which
//     is exactly the division of labour the two levels exist for.
//
// Everything is cs_6_0: root constants, root descriptors and atomics, nothing a
// 6.0 target cannot express, so the pass runs on any D3D12 runtime.
//
// Layouts are mirrored by 01_Core/Geometry/Meshlets.h and 03_Renderer/SceneRenderer.h.
// -----------------------------------------------------------------------------

struct GpuObject
{
    float3 Center;      // camera-relative position, metres
    float  Radius;
    float3 Color;
    float  Scale;       // half-extent of the unit cube
};

struct Meshlet
{
    float3 Center;          // bounding sphere centre, mesh-local
    float  Radius;
    float3 ConeAxis;        // normalised mean normal, mesh-local
    float  ConeCutoff;      // sine of the cone half-angle
    uint   FirstTriangle;   // first triangle of the cluster in g_Indices
    uint   TriangleCount;
    uint   VertexCount;
    uint   Reserved;
};

struct DrawArguments
{
    uint VertexCountPerInstance;
    uint InstanceCount;
    uint StartVertexLocation;
    uint StartInstanceLocation;
};

// b0: root constants (see TriangleCullPipeline::Constants).
struct TriangleConstants
{
    uint VisibleCapacity;           // size of the phase's visible list
    uint ClusterCapacity;           // size of the phase's cluster list
    uint MaxTrianglesPerCluster;    // dispatch sizing: the mesh's widest cluster
    uint StreamCapacity;            // in u32 entries (3 per triangle)
    uint MeshletCount;              // clusters in the mesh (== clusters per instance)
    uint PhaseCountIndex;           // which counter holds this phase's visible count
    uint VertexShift;               // packed index: (object << shift) | vertex
    uint VertexStride;              // bytes per pulled vertex (24)
    uint ClusterAppendIndex;        // this phase's cluster-list append counter
    uint StreamAppendIndex;         // this phase's stream append counter
    uint Reserved0;
    uint Reserved1;
};

// b1: root CBV, rewritten every frame.
struct TriangleFrame
{
    row_major float4x4 ViewProjection;
    float4 Screen;                  // xy = extent in pixels
};

ConstantBuffer<TriangleConstants> g_Cull  : register(b0);
ConstantBuffer<TriangleFrame>     g_Frame : register(b1);

StructuredBuffer<GpuObject>  g_Objects   : register(t0);   // camera-relative input
StructuredBuffer<uint>       g_Visible   : register(t1);   // this phase's instance list
StructuredBuffer<uint>       g_Indices   : register(t2);   // 3 per triangle, mesh-local vertices
ByteAddressBuffer            g_Vertices  : register(t3);   // position(3) + colour(3), 24 bytes
StructuredBuffer<Meshlet>    g_Meshlets  : register(t4);   // cooked cluster table

RWStructuredBuffer<uint>            g_ClusterList : register(u0);  // packed (slot, cluster)
RWStructuredBuffer<uint>            g_Stream      : register(u1);  // packed (instance, vertex)
RWStructuredBuffer<uint>            g_Counters    : register(u2);  // shared with Cull.hlsl
RWStructuredBuffer<DrawArguments>   g_Args        : register(u3);

// Counter indices, mirrored by CullPipeline::CullCounter.
static const uint kCounterClustersTested      = 11u;
static const uint kCounterClustersConeCulled  = 12u;
static const uint kCounterTrianglesConeCulled = 13u;
static const uint kCounterTrianglesTested     = 14u;
static const uint kCounterTrianglesBackface   = 15u;
static const uint kCounterTrianglesFrustum    = 16u;
static const uint kCounterTrianglesSubpixel   = 17u;
static const uint kCounterTrianglesEmitted    = 18u;
static const uint kCounterTrianglesDrawn      = 19u;
// The append counters are per phase (the two phases must not share a cursor), so
// they are addressed through the constants rather than by a fixed index.

// One bit per clip plane: 0..4 are x, y, z (min and max) and the near plane.
uint OutsideMask(float4 clip)
{
    uint mask = 0u;
    if (clip.x < -clip.w) mask |= 1u;          // left  (-w <= x)
    if (clip.x > clip.w) mask |= 2u;           // right
    if (clip.y < -clip.w) mask |= 4u;          // bottom
    if (clip.y > clip.w) mask |= 8u;           // top
    if (clip.z < 0.0f) mask |= 16u;            // near (0 <= z)
    if (clip.z > clip.w) mask |= 32u;          // far
    return mask;
}

// Render-target space: x to the right, y downwards, both in pixels. This is the
// space the rasterizer's winding rule is defined in, which is why the back-face
// test is done here and not in NDC.
float2 ToScreen(float4 clip)
{
    const float2 ndc = clip.xy / clip.w;
    return float2((ndc.x * 0.5f + 0.5f) * g_Frame.Screen.x,
                  (0.5f - ndc.y * 0.5f) * g_Frame.Screen.y);
}

void AppendTriangle(uint objectIndex, uint3 corners)
{
    uint base;
    InterlockedAdd(g_Counters[g_Cull.StreamAppendIndex], 3u, base);
    if ((base + 3u) <= g_Cull.StreamCapacity)
    {
        g_Stream[base + 0u] = (objectIndex << g_Cull.VertexShift) | corners.x;
        g_Stream[base + 1u] = (objectIndex << g_Cull.VertexShift) | corners.y;
        g_Stream[base + 2u] = (objectIndex << g_Cull.VertexShift) | corners.z;
    }
    InterlockedAdd(g_Counters[kCounterTrianglesEmitted], 1u);
}

// ---- level 1: the normal cone ------------------------------------------------
[numthreads(64, 1, 1)]
void ConeCull(uint3 threadId : SV_DispatchThreadID)
{
    const uint flat = threadId.x;
    const uint slot = flat / g_Cull.MeshletCount;
    const uint clusterIndex = flat - (slot * g_Cull.MeshletCount);

    const uint visibleCount = min(g_Counters[g_Cull.PhaseCountIndex], g_Cull.VisibleCapacity);
    if (slot >= visibleCount) return;
    if (clusterIndex >= g_Cull.MeshletCount) return;

    const uint objectIndex = g_Visible[slot];
    const GpuObject object = g_Objects[objectIndex];
    const Meshlet cluster = g_Meshlets[clusterIndex];

    // The camera sits at the origin (all object centres are camera-relative), so
    // the camera-to-cluster vector is the cluster's own position.
    const float3 center = object.Center + (cluster.Center * object.Scale);
    const float distance = length(center);
    const float invDistance = 1.0f / max(distance, 1.0e-4f);
    const float3 viewDirection = center * invDistance;

    InterlockedAdd(g_Counters[kCounterClustersTested], 1u);

    // Conservative cutoff: the cone's own angular width plus the cluster's angular
    // radius as seen from the camera. A cluster that reaches in front of the camera
    // can never be rejected here, and a cluster seen from behind always is.
    const float radius = cluster.Radius * object.Scale;
    const float cutoff = cluster.ConeCutoff + (radius * invDistance);

    if (dot(viewDirection, cluster.ConeAxis) >= cutoff)
    {
        InterlockedAdd(g_Counters[kCounterClustersConeCulled], 1u);
        InterlockedAdd(g_Counters[kCounterTrianglesConeCulled], cluster.TriangleCount);
        return;
    }

    // Survives as a unit: the triangles are enumerated in level 2.
    uint entry;
    InterlockedAdd(g_Counters[g_Cull.ClusterAppendIndex], 1u, entry);
    if (entry < g_Cull.ClusterCapacity)
    {
        // slot < 2^24 and clusterIndex < 256 (see MeshletBuildOutput::MeshletCount).
        g_ClusterList[entry] = (slot << 8u) | clusterIndex;
    }
}

// ---- level 2: the triangles of a surviving cluster ---------------------------
[numthreads(64, 1, 1)]
void TriangleCull(uint3 threadId : SV_DispatchThreadID)
{
    const uint maxTriangles = max(g_Cull.MaxTrianglesPerCluster, 1u);
    const uint entry = threadId.x / maxTriangles;
    const uint localIndex = threadId.x - (entry * maxTriangles);

    const uint clusterCount = min(g_Counters[g_Cull.ClusterAppendIndex], g_Cull.ClusterCapacity);
    if (entry >= clusterCount) return;

    const uint packedCluster = g_ClusterList[entry];
    const uint slot = packedCluster >> 8u;
    const uint clusterIndex = packedCluster & 255u;

    const Meshlet cluster = g_Meshlets[clusterIndex];
    if (localIndex >= cluster.TriangleCount) return;

    const uint objectIndex = g_Visible[slot];
    const GpuObject object = g_Objects[objectIndex];

    // `triangle` is a reserved word in HLSL (the geometry-shader primitive type),
    // which is why this index is called triangleIndex and not triangle.
    const uint triangleIndex = cluster.FirstTriangle + localIndex;
    const uint3 corners = uint3(g_Indices[(triangleIndex * 3u) + 0u],
                                g_Indices[(triangleIndex * 3u) + 1u],
                                g_Indices[(triangleIndex * 3u) + 2u]);

    // Vertex pulling: the same 24-byte records the mesh pass reads, scaled and
    // rebased by the instance, then transformed to clip space *here* so the
    // triangle can be tested before the vertex shader ever runs for it.
    float4 clip[3];
    [unroll]
    for (uint corner = 0u; corner < 3u; ++corner)
    {
        const float3 local3 = asfloat(g_Vertices.Load3(corners[corner] * g_Cull.VertexStride));
        const float3 world = (local3 * object.Scale) + object.Center;
        clip[corner] = mul(g_Frame.ViewProjection, float4(world, 1.0f));
    }

    InterlockedAdd(g_Counters[kCounterTrianglesTested], 1u);

    // Frustum: reject only when every corner is beyond the *same* plane. A partial
    // overlap must survive - the rasterizer clips it.
    const uint outside = OutsideMask(clip[0]) & OutsideMask(clip[1]) & OutsideMask(clip[2]);
    if (outside != 0u)
    {
        InterlockedAdd(g_Counters[kCounterTrianglesFrustum], 1u);
        return;
    }

    // A corner at or behind the eye has no screen position: the 2D tests below are
    // undefined for it, so the triangle is kept for the clipper. (It is rare - the
    // frustum test above has already removed everything wholly behind the camera.)
    if (min(min(clip[0].w, clip[1].w), clip[2].w) <= 1.0e-6f)
    {
        AppendTriangle(objectIndex, corners);
        return;
    }

    const float2 p0 = ToScreen(clip[0]);
    const float2 p1 = ToScreen(clip[1]);
    const float2 p2 = ToScreen(clip[2]);

    // Back face: the winding of a front face is clockwise in render-target space,
    // which is a positive signed area there.
    const float2 edge1 = p1 - p0;
    const float2 edge2 = p2 - p0;
    const float area = (edge1.x * edge2.y) - (edge2.x * edge1.y);
    if (area <= 0.0f)
    {
        InterlockedAdd(g_Counters[kCounterTrianglesBackface], 1u);
        return;
    }

    // Sub-pixel: a triangle can only cover a pixel centre if one lies inside its
    // screen-space bounding box, and pixel (i, j) has its centre at i+0.5, j+0.5.
    // An empty integer range therefore means "covers nothing" - exactly, not
    // approximately - and it costs two floor/ceil pairs.
    const float2 low = min(p0, min(p1, p2));
    const float2 high = max(p0, max(p1, p2));
    if ((ceil(low.x - 0.5f) > floor(high.x - 0.5f)) || (ceil(low.y - 0.5f) > floor(high.y - 0.5f)))
    {
        InterlockedAdd(g_Counters[kCounterTrianglesSubpixel], 1u);
        return;
    }

    AppendTriangle(objectIndex, corners);
}

// ---- the draw arguments ------------------------------------------------------
[numthreads(1, 1, 1)]
void BuildTriangleArguments(uint3 threadId : SV_DispatchThreadID)
{
    if ((threadId.x != 0u) || (threadId.y != 0u) || (threadId.z != 0u)) return;

    // Whole triangles only. The append counter is a multiple of three by
    // construction (every reservation reserves three entries) and the capacity is a
    // multiple of three too, so this clamp cannot split a triangle.
    const uint appended = min(g_Counters[g_Cull.StreamAppendIndex], g_Cull.StreamCapacity);
    const uint vertices = appended - (appended % 3u);

    DrawArguments arguments;
    arguments.VertexCountPerInstance = vertices;
    arguments.InstanceCount = (vertices != 0u) ? 1u : 0u;
    arguments.StartVertexLocation = 0u;
    arguments.StartInstanceLocation = 0u;
    g_Args[0] = arguments;

    // Both phases append here: a store would let phase 2 erase phase 1's number.
    InterlockedAdd(g_Counters[kCounterTrianglesDrawn], vertices / 3u);
}
