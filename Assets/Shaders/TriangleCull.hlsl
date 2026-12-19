// -----------------------------------------------------------------------------
// TriangleCull.hlsl - two-level geometry culling, and the only place in the frame
// that decides which *triangles* reach the rasterizer.
//
// Level 1 (ConeCull) runs one thread per (visible instance, meshlet): the cluster's
// bounding sphere and normal cone are tested against the camera with a single dot
// product, and a cluster that faces away leaves the pass as a unit - no vertex, no
// triangle, no work.
//
// Level 2 (TriangleCull) runs one thread per triangle of the clusters that
// survived: three vertices are pulled, scaled by the instance, transformed to clip
// space *here* (in compute, before any vertex shader runs for them), then tested
// for the frustum, for back-facing winding in render-target space, and for a
// screen-space bounding box that cannot contain a pixel centre. Survivors are
// appended to a compact stream of packed (object, vertex) pairs.
//
// BuildTriangleArguments turns the stream length into D3D12_DRAW_ARGUMENTS, which
// the frame hands to ExecuteIndirect: no IASetIndexBuffer, no IA vertex buffer, no
// input layout - and it keeps the whole visible set on the GPU: the CPU never
// learns how many triangles survived, it only issues the draw.
//
// ---- wave intrinsics, and why every append goes through them -----------------
//
// Both levels used one InterlockedAdd per thread on a global counter. At the
// dispatch sizes this pass runs at (every visible instance times six clusters, then
// times up to 124 triangles) that is tens of thousands of atomics per frame all
// hammering the *same* two dwords - the counter slots are the most contended memory
// in the frame, and the contention shows up as a fixed cost that scales with the
// scene rather than with the picture.
//
// Now each wave resolves its own writes in registers: WaveActiveCountBits() sizes
// the wave's reservation, WavePrefixCountBits() gives every lane its offset inside
// it, WaveIsFirstLane() elects the single lane that performs the one
// InterlockedAdd, and WaveReadLaneFirst() hands the reserved base back to the
// other lanes. The funnel counters are aggregated the same way (WaveActiveSum for
// the variable-sized one), so a 64-thread group costs a handful of atomics instead
// of a hundred and ninety-two.
//
// None of this assumes a wave size: 32 lanes (NVIDIA) and 64 (AMD) both work,
// because the code only ever asks the wave about itself. cs_6_0 is still enough -
// these are SM 6.0 intrinsics, not 6.6 ones.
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
// Layouts are mirrored by 01_Core/Geometry/Meshlets.h, 01_Core/Geometry/UnitCube.h,
// 03_Renderer/GpuScene.h and 03_Renderer/SceneRenderer.h.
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

// word 0: [15:0] x, [31:16] y      word 1: [15:0] z, [31:16] normal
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

struct CubeVertex
{
    float3 Position;    // SNORM16 corners of the unit cube: exact
    uint   Normal;      // octahedral 8.8 word
};

CubeVertex DecodeCubeVertex(uint2 words)
{
    CubeVertex vertex;
    vertex.Position = float3(DecodeSnorm16(words.x), DecodeSnorm16(words.x >> 16u),
                             DecodeSnorm16(words.y));
    vertex.Normal = words.y >> 16u;
    return vertex;
}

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
    uint VertexStride;              // bytes per pulled vertex (8)
    uint ClusterAppendIndex;        // this phase's cluster-list append counter
    uint StreamAppendIndex;         // this phase's stream append counter
    uint ObjectCount;               // object records in this frame's instance buffer
    uint MeshTriangleCount;         // triangles in g_Indices (three indices each)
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
ByteAddressBuffer            g_Vertices  : register(t3);   // 8 bytes: SNORM16 position + normal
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

// Clamps an index into [0, count-1]. Loads through a root SRV, a structured buffer
// or a byte-address buffer carry no bounds for the hardware to fault against, so an
// out-of-range index is not a wrong pixel - it is a page fault, which the runtime
// reports as 0x887A0006 DXGI_ERROR_DEVICE_HUNG and the driver answers by removing
// the device. Every index this pass takes out of a GPU-written list goes through
// here before it is used, including the ones that were also checked for validity:
// a branch decides whether an entry is *used*, this decides whether reading it can
// fault, and a compiler is free to hoist the load above the branch.
uint ClampIndex(uint index, uint count)
{
    return min(index, max(count, 1u) - 1u);
}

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

// ---- level 1: the normal cone ------------------------------------------------
[numthreads(64, 1, 1)]
void ConeCull(uint3 threadId : SV_DispatchThreadID)
{
    const uint flat = threadId.x;
    const uint slot = flat / g_Cull.MeshletCount;
    const uint clusterIndex = flat - (slot * g_Cull.MeshletCount);

    const uint visibleCount = min(g_Counters[g_Cull.PhaseCountIndex], g_Cull.VisibleCapacity);
    // Uniform flow: the wave intrinsics below are evaluated by the whole wave.
    const bool firstLane = WaveIsFirstLane();

    // Every branch below sets a flag instead of returning: the wave aggregation at
    // the end counts *active* lanes, and a lane that has already left the shader
    // cannot be counted - which is exactly how a compacted append would lose
    // triangles.
    bool tested = false;
    bool coneCulled = false;
    bool survived = false;
    uint packedCluster = 0u;
    uint culledTriangles = 0u;

    if ((slot < visibleCount) && (clusterIndex < g_Cull.MeshletCount))
    {
        tested = true;

        // The instance index comes out of a GPU-written list, so it is clamped to the
        // object table before it is used: in a healthy frame the list holds exactly
        // what the cull pass put there, and a stale one then costs a wrong object
        // instead of an out-of-range load (see ClampIndex).
        const uint objectIndex = ClampIndex(g_Visible[slot], g_Cull.ObjectCount);
        const GpuObject object = g_Objects[objectIndex];
        const Meshlet cluster = g_Meshlets[clusterIndex];
        const float scale = ObjectScale(object);

        // The camera sits at the origin (all object centres are camera-relative), so
        // the camera-to-cluster vector is the cluster's own position.
        const float3 center = object.Center + (cluster.Center * scale);
        const float distance = length(center);
        const float invDistance = 1.0f / max(distance, 1.0e-4f);
        const float3 viewDirection = center * invDistance;

        // Conservative cutoff: the cone's own angular width plus the cluster's
        // angular radius as seen from the camera. A cluster that reaches in front of
        // the camera can never be rejected here, and a cluster seen from behind
        // always is.
        const float radius = cluster.Radius * scale;
        const float cutoff = cluster.ConeCutoff + (radius * invDistance);

        if (dot(viewDirection, cluster.ConeAxis) >= cutoff)
        {
            coneCulled = true;
            culledTriangles = cluster.TriangleCount;
        }
        else
        {
            survived = true;
            // slot < 2^24 and clusterIndex < 256 (see MeshletBuildOutput::MeshletCount).
            packedCluster = (slot << 8u) | clusterIndex;
        }
    }

    // ---- one atomic per wave ------------------------------------------------
    //
    // The reservation is clamped to what the list can still hold *before* the lanes
    // use it, so the append counter can never describe an entry the buffer does not
    // have: whatever the draw arguments are built from is then exactly the region
    // this frame wrote. The clamp is wave-uniform (count and base both are), so the
    // branch that writes the entries stays uniform as well.
    const uint survivorCount = WaveActiveCountBits(survived);
    uint clusterBase = 0u;
    if ((survivorCount != 0u) && firstLane)
    {
        InterlockedAdd(g_Counters[g_Cull.ClusterAppendIndex], survivorCount, clusterBase);
    }
    clusterBase = WaveReadLaneFirst(clusterBase);

    uint reserved = 0u;
    if (clusterBase < g_Cull.ClusterCapacity)
    {
        reserved = min(survivorCount, g_Cull.ClusterCapacity - clusterBase);
    }

    const uint survivorOffset = WavePrefixCountBits(survived);
    // Two clauses, and both are wanted: the first says the wave's lane has a slot inside
    // what it reserved, the second says that slot is inside the buffer. The reservation
    // above makes the second redundant today - which is exactly why it is spelled out:
    // it is the invariant, not the arithmetic, and a future change to the reservation
    // must not be able to turn this write into an out-of-range one.
    if (survived &&
        (survivorOffset < reserved) &&
        ((clusterBase + survivorOffset) < g_Cull.ClusterCapacity))
    {
        g_ClusterList[clusterBase + survivorOffset] = packedCluster;
    }

    // The funnel counters are aggregated the same way: the variable-sized one needs
    // a sum, the other two a population count.
    const uint testedCount = WaveActiveCountBits(tested);
    const uint culledClusterCount = WaveActiveCountBits(coneCulled);
    const uint culledTriangleCount = WaveActiveSum(culledTriangles);
    if (firstLane)
    {
        if (testedCount != 0u) InterlockedAdd(g_Counters[kCounterClustersTested], testedCount);
        if (culledClusterCount != 0u) InterlockedAdd(g_Counters[kCounterClustersConeCulled], culledClusterCount);
        if (culledTriangleCount != 0u) InterlockedAdd(g_Counters[kCounterTrianglesConeCulled], culledTriangleCount);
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
    const uint visibleCount = min(g_Counters[g_Cull.PhaseCountIndex], g_Cull.VisibleCapacity);
    const bool firstLane = WaveIsFirstLane();

    // Flags, not early returns: see the note in ConeCull. `owned` separates "this
    // thread has a triangle" from "this triangle survived", so the funnel identity
    // tested == back-facing + off-screen + sub-pixel + emitted still holds.
    bool owned = false;
    bool backFacing = false;
    bool offScreen = false;
    bool subPixel = false;
    bool keep = false;
    uint objectIndex = 0u;
    uint3 corners = uint3(0u, 0u, 0u);

    if (entry < clusterCount)
    {
        const uint packedCluster = g_ClusterList[entry];
        const uint slot = packedCluster >> 8u;
        const uint clusterIndex = packedCluster & 255u;

        // Validated before anything is dereferenced with it. The cluster list is this
        // pass's own input, but a stale entry - a counter that outlived its frame, a
        // list from a frame with more objects - used to reach g_Meshlets[clusterIndex]
        // with clusterIndex up to 255 on a six-entry table, and from there an index
        // load at cluster.FirstTriangle + localIndex: an out-of-range read of a root
        // SRV, which hardware answers with a page fault (0x887A0006,
        // DXGI_ERROR_DEVICE_HUNG) rather than with a wrong pixel. Checked, the worst
        // case is one triangle that does not get drawn.
        const bool entryValid = (clusterIndex < g_Cull.MeshletCount) && (slot < visibleCount);

        // Every load below is clamped rather than guarded, because a guarded load is
        // not a safe load: `entryValid` decides whether the entry is *used*, and these
        // clamps decide whether reading it can fault.
        const Meshlet cluster = g_Meshlets[ClampIndex(clusterIndex, g_Cull.MeshletCount)];
        const uint candidate = ClampIndex(g_Visible[ClampIndex(slot, visibleCount)], g_Cull.ObjectCount);
        const uint triangleIndex = ClampIndex(cluster.FirstTriangle + localIndex, g_Cull.MeshTriangleCount);

        if (entryValid && (localIndex < cluster.TriangleCount) &&
            ((cluster.FirstTriangle + localIndex) < g_Cull.MeshTriangleCount))
        {
            owned = true;
            objectIndex = candidate;

            const GpuObject object = g_Objects[objectIndex];
            const float scale = ObjectScale(object);

            corners = uint3(g_Indices[(triangleIndex * 3u) + 0u],
                            g_Indices[(triangleIndex * 3u) + 1u],
                            g_Indices[(triangleIndex * 3u) + 2u]);

            // Vertex pulling: the same 8-byte records the mesh pass reads, scaled and
            // rebased by the instance, then transformed to clip space *here* so the
            // triangle can be tested before the vertex shader ever runs for it.
            float4 clip[3];
            [unroll]
            for (uint corner = 0u; corner < 3u; ++corner)
            {
                const CubeVertex vertex = DecodeCubeVertex(g_Vertices.Load2(corners[corner] * g_Cull.VertexStride));
                const float3 world = (vertex.Position * scale) + object.Center;
                clip[corner] = mul(g_Frame.ViewProjection, float4(world, 1.0f));
            }

            // Frustum: reject only when every corner is beyond the *same* plane. A
            // partial overlap must survive - the rasterizer clips it.
            const uint outside = OutsideMask(clip[0]) & OutsideMask(clip[1]) & OutsideMask(clip[2]);

            if (outside != 0u)
            {
                offScreen = true;
            }
            else if (min(min(clip[0].w, clip[1].w), clip[2].w) <= 1.0e-6f)
            {
                // A corner at or behind the eye has no screen position: the 2D tests
                // below are undefined for it, so the triangle is kept for the clipper.
                keep = true;
            }
            else
            {
                const float2 p0 = ToScreen(clip[0]);
                const float2 p1 = ToScreen(clip[1]);
                const float2 p2 = ToScreen(clip[2]);

                // Back face: the winding of a front face is clockwise in render-target
                // space, which is a positive signed area there.
                const float2 edge1 = p1 - p0;
                const float2 edge2 = p2 - p0;
                const float area = (edge1.x * edge2.y) - (edge2.x * edge1.y);

                if (area <= 0.0f)
                {
                    backFacing = true;
                }
                else
                {
                    // Sub-pixel: a triangle can only cover a pixel centre if one lies
                    // inside its screen-space bounding box, and pixel (i, j) has its
                    // centre at i+0.5, j+0.5. An empty integer range therefore means
                    // "covers nothing" - exactly, not approximately.
                    const float2 low = min(p0, min(p1, p2));
                    const float2 high = max(p0, max(p1, p2));
                    subPixel = (ceil(low.x - 0.5f) > floor(high.x - 0.5f)) ||
                               (ceil(low.y - 0.5f) > floor(high.y - 0.5f));
                    keep = !subPixel;
                }
            }
        }
    }

    // ---- one atomic per wave for the whole stream append --------------------
    const uint emittedCount = WaveActiveCountBits(keep);
    uint streamBase = 0u;
    if ((emittedCount != 0u) && firstLane)
    {
        InterlockedAdd(g_Counters[g_Cull.StreamAppendIndex], emittedCount * 3u, streamBase);
    }
    streamBase = WaveReadLaneFirst(streamBase);

    // Both of these must be evaluated by every lane of the wave, before any of them
    // diverges on `keep`: the prefix is what makes the reservation a compaction.
    const uint keepOffset = WavePrefixCountBits(keep);

    // Clamped to whole triangles that still fit, so a wave never writes a partial
    // triangle and the stream never ends on an entry this frame did not write: the
    // draw arguments are built straight out of this counter.
    const uint limit = g_Cull.StreamCapacity - (g_Cull.StreamCapacity % 3u);
    const uint reserved = (streamBase < limit) ? min(emittedCount * 3u, limit - streamBase) : 0u;

    if (keep &&
        ((keepOffset * 3u) < reserved) &&
        (((streamBase + (keepOffset * 3u)) + 3u) <= limit))
    {
        const uint offset = streamBase + (keepOffset * 3u);
        g_Stream[offset + 0u] = (objectIndex << g_Cull.VertexShift) | corners.x;
        g_Stream[offset + 1u] = (objectIndex << g_Cull.VertexShift) | corners.y;
        g_Stream[offset + 2u] = (objectIndex << g_Cull.VertexShift) | corners.z;
    }

    const uint testedCount = WaveActiveCountBits(owned);
    const uint backCount = WaveActiveCountBits(backFacing);
    const uint offCount = WaveActiveCountBits(offScreen);
    const uint tinyCount = WaveActiveCountBits(subPixel);
    if (firstLane)
    {
        if (testedCount != 0u) InterlockedAdd(g_Counters[kCounterTrianglesTested], testedCount);
        if (backCount != 0u) InterlockedAdd(g_Counters[kCounterTrianglesBackface], backCount);
        if (offCount != 0u) InterlockedAdd(g_Counters[kCounterTrianglesFrustum], offCount);
        if (tinyCount != 0u) InterlockedAdd(g_Counters[kCounterTrianglesSubpixel], tinyCount);
        if (emittedCount != 0u) InterlockedAdd(g_Counters[kCounterTrianglesEmitted], emittedCount);
    }
}

// ---- the draw arguments ------------------------------------------------------
[numthreads(1, 1, 1)]
void BuildTriangleArguments(uint3 threadId : SV_DispatchThreadID)
{
    if ((threadId.x != 0u) || (threadId.y != 0u) || (threadId.z != 0u)) return;

    // min(streamCount, MaxCapacity), and whole triangles only: the append counter is a
    // multiple of three by construction (every reservation reserves three entries) and
    // the capacity is a multiple of three too, so this clamp can never split a triangle
    // and can never describe two thirds of one. Whatever the pass counted, the draw is
    // built from a number the buffer actually holds - the reservation above and this
    // clamp are the same number, arrived at twice.
    const uint limit = g_Cull.StreamCapacity - (g_Cull.StreamCapacity % 3u);
    const uint appended = min(g_Counters[g_Cull.StreamAppendIndex], limit);

    DrawArguments arguments;
    arguments.VertexCountPerInstance = appended;
    arguments.InstanceCount = (appended != 0u) ? 1u : 0u;
    arguments.StartVertexLocation = 0u;
    arguments.StartInstanceLocation = 0u;
    g_Args[0] = arguments;

    // Both phases append here: a store would let phase 2 erase phase 1's number.
    if (appended != 0u)
    {
        InterlockedAdd(g_Counters[kCounterTrianglesDrawn], appended / 3u);
    }
}
