// -----------------------------------------------------------------------------
// Cull.hlsl - GPU frustum and hierarchical-depth occlusion culling, two phases.
//
// Phase 1 (CullPhase1) runs against the *previous* frame's depth pyramid and the
// previous frame's view-projection. Every object is tested against the six
// frustum planes first; a survivor that the pyramid proves to be behind already
// drawn geometry is parked in the candidate list instead of the visible list.
// BuildArgumentsPhase1 turns the phase-1 count into D3D12_DRAW_ARGUMENTS.
//
// The frame then draws the phase-1 list, rebuilds the pyramid from the depth it
// just wrote (BuildHiZ.hlsl), and phase 2 (CullPhase2) re-tests *only the
// candidates* against that new pyramid with the current view-projection. Anything
// that turned out to be visible after all is appended to the phase-2 list and
// drawn by the second ExecuteIndirect. That is what removes the classic Hi-Z
// artefact: an object that pops out from behind a wall during a fast camera turn
// is drawn in the same frame, one dispatch later, instead of one frame late.
//
// Why the two phases need two different matrices, which is the part that is easy
// to get wrong:
//
//   phase 1 sees the pyramid of frame N-1, so it must test with frame N-1's
//   view-projection - the one the depth was rasterised with. Testing it with the
//   current matrix would compare a point against a projection it was never
//   rendered under, and objects would disappear at the screen edges.
//
//   the point itself also has to be in frame N-1's *space*: centres arrive
//   camera-relative, rebased to frame N's eye every frame, so phase 1 adds
//   g_Cull.CameraDelta (eye N minus eye N-1, world metres) before the previous
//   matrix sees them. Without that correction any translation between the frames
//   slides the reprojection sideways and the pyramid rejects what is on screen.
//
//   phase 2 sees the pyramid built from frame N's own depth, so it uses frame N's
//   matrix. Both are passed in one constant buffer (CullFrameConstants).
//
// Bindings: b0 root constants (scalars), b1 a root CBV (matrices + pyramid
// metadata), one one-descriptor table at t0 for the pyramid (a texture cannot be
// reached through a root descriptor), and root SRV/UAV descriptors for the
// buffers - the same model the frustum-only pass used, so this shader runs on
// both the direct-heap and the descriptor-table variants of the mesh pass.
//
// Counters (RWStructuredBuffer at u3) - the layout is mirrored by
// CullPipeline::CounterIndex and read back by the smoke test's telemetry:
//
//   [0]  visible, phase 1 + phase 2   (what the mesh pass draws)
//   [1]  phase-1 append index         [2]  objects that passed the frustum
//   [3]  objects the pyramid rejected [4]  candidate append index
//   [5]  phase-2 append index         [6]  phase-1 count, resolved
//   [11..23] the triangle funnel (see TriangleCull.hlsl and CullPipeline.h): the
//            instance culling does not touch them, but they live in the same block
//            so one readback describes the whole frame.
//
// All four entry points are compiled from this file by 05_AssetCooker as cs_6_0.
// That is still enough for the wave intrinsics this pass now uses to aggregate its
// atomics (WaveActiveCountBits / WavePrefixCountBits / WaveActiveSum are SM 6.0),
// and it keeps the blobs acceptable to every D3D12 runtime; nothing here assumes a
// wave size, so 32-lane and 64-lane hardware run the same code.
//
// Layouts are mirrored by 03_Renderer/CullPipeline.h and GpuScene.h; keep them in
// sync.
// -----------------------------------------------------------------------------

// 16 bytes, not 32: see 03_Renderer/GpuScene.h. The camera-relative centre stays
// f32 (the double subtraction already happened on the CPU, which is the whole
// point of camera-relative rendering); the scale is UNORM16 over [0, 64] m and the
// colour is RGB565, packed into one word. The bounding radius is *derived* - it is
// sqrt(3) * 1.15 times the scale (half the space diagonal, plus the margin the
// edge-of-screen sphere test leans on), so storing it was eight redundant bytes
// per object.
struct GpuObject
{
    float3 Center;      // camera-relative position, metres
    uint   Packed;      // [31:16] scale, UNORM16 over [0, 64] m | [15:0] colour, RGB565
};

static const float kObjectScaleRange = 64.0f;

float ObjectScale(GpuObject object)
{
    return (float)(object.Packed >> 16u) * (kObjectScaleRange / 65535.0f);
}

// Never smaller than the radius the CPU used (RenderExtraction::RadiusFor), because
// a smaller radius would reject an object that is still on screen. The margin over
// the bare half-diagonal is what keeps the screen-edge footprint honest - see the
// straddle guard in OccludedByHiZ - so the constant is shared, bit for bit, by
// every mirror of this formula on both sides of the fence.
float ObjectRadius(GpuObject object)
{
    return ObjectScale(object) * 1.9918584f;
}

struct DrawArguments
{
    uint VertexCountPerInstance;
    uint InstanceCount;
    uint StartVertexLocation;
    uint StartInstanceLocation;
};

// b0: 32-bit root constants (see CullPipeline::CullConstants).
//   6 planes * 4 floats = 24 DWORDs, eight scalars, the three-float camera
//   delta and a pad DWORD: 36 in total - a multiple of 16, so neither side can
//   round the block differently from the other.
struct CullConstants
{
    float4 FrustumPlanes[6];    // xyz = inward normal, w = distance
    uint   ObjectCount;
    uint   VertexCount;         // vertices per object (36)
    uint   Phase1Capacity;      // size of the phase-1 visible list
    uint   Phase2Capacity;      // size of the phase-2 visible list
    uint   CandidateCapacity;   // size of the candidate list
    uint   Flags;               // bit 0: occlusion culling enabled
    uint   Reserved0;
    uint   Reserved1;
    // eye(this frame) - eye(the frame the pyramid was built with), world metres.
    // Phase 1 adds it to a camera-relative centre before the previous matrix
    // sees it; see the header's two-matrices note. float3: twelve bytes at
    // DWORDs 32..34, then the pad that ends the block at a 16-byte boundary.
    float3 CameraDelta;
    float  Reserved2;
};

static const uint kFlagOcclusion = 1u;

// b1: root CBV, rewritten every frame (see CullPipeline::CullFrameConstants).
struct CullFrame
{
    row_major float4x4 PrevViewProjection;  // the matrix the pyramid was built with
    row_major float4x4 ViewProjection;      // this frame's matrix
    float4 HiZ;                             // xy = mip 0 extent, z = mip count, w = unused
};

ConstantBuffer<CullConstants> g_Cull  : register(b0);
ConstantBuffer<CullFrame>     g_Frame : register(b1);

Texture2D<float>            g_HiZ       : register(t0);   // one table descriptor, all mips
StructuredBuffer<GpuObject> g_Objects   : register(t1);   // camera-relative input

RWStructuredBuffer<uint>    g_Visible1  : register(u0);   // phase-1 survivors
RWStructuredBuffer<uint>    g_Candidates: register(u1);   // occluded, worth a second look
RWStructuredBuffer<uint>    g_Visible2  : register(u2);   // rescued by phase 2
RWStructuredBuffer<uint>    g_Counters  : register(u3);   // see the header
RWStructuredBuffer<DrawArguments> g_Args1 : register(u4);
RWStructuredBuffer<DrawArguments> g_Args2 : register(u5);

static const uint kCounterVisible      = 0u;
static const uint kCounterAppend1      = 1u;
static const uint kCounterFrustum      = 2u;
static const uint kCounterOccluded     = 3u;
static const uint kCounterCandidates   = 4u;
static const uint kCounterAppend2      = 5u;
static const uint kCounterPhase1Count  = 6u;
// Diagnostic pair, read back with the rest when telemetry is requested. They exist
// because "nothing was occluded" has two very different causes: the pyramid holds
// no depth in these rectangles (the build or the depth buffer is wrong), or it
// does and the object is still not behind it. Guessing between them cost several
// CI runs; two counters answer it in one.
static const uint kCounterHiZFarRects   = 7u;   // footprints that reached the far plane
static const uint kCounterHiZBehind     = 8u;   // objects deeper than their footprint
// Sums in millionths, divided by the object count on the CPU: the mean depth of
// what the footprints see versus the mean depth of the objects themselves. If the
// two are the same the geometry is simply not hiding anything; if the footprints
// see the far plane the pyramid is being sampled wrong.
static const uint kCounterHiZNearestSum = 9u;
static const uint kCounterHiZFarthestSum = 10u;

// Slack that makes a rejection harder, never easier - expressed in *metres*, then
// converted to the depth units the pyramid stores.
//
// The first version used a constant 2e-4 of the depth range, which sounds tiny and
// is in fact enormous: with near 0.1 m and far 12 km, depth = m22 + m23 / w, so
// the whole range between 2 km and 2.1 km is about 2.4e-6. A 2e-4 bias therefore
// demanded eight kilometres of separation, and the test rejected nothing at all -
// the counts read 0 occluded on every frame while the pyramid was in fact correct.
//
// Two metres of slack keeps the float32 noise at the far plane from turning a tie
// into a rejection, and is small enough that a building behind a 60 m wall is
// still culled. The floor of 1e-7 is about two depth quanta near 1.0.
static const float kOcclusionSlackMeters = 2.0f;
static const float kOcclusionDepthFloor = 1.0e-7f;

// A sphere is outside the plane when its centre is deeper than one radius behind
// it. Planes arrive normalised, so `radius` can be added directly.
bool SphereInsidePlane(float4 plane, float3 center, float radius)
{
    return (dot(plane.xyz, center) + plane.w + radius) >= 0.0f;
}

bool FrustumVisible(const GpuObject object, float radius)
{
    // Reject as soon as one plane proves the sphere is outside: the common case
    // for a camera looking at a small part of a ten-kilometre field is failing on
    // the first or second plane, so the early out matters.
    [unroll]
    for (uint planeIndex = 0; planeIndex < 6u; ++planeIndex)
    {
        if (!SphereInsidePlane(g_Cull.FrustumPlanes[planeIndex], object.Center, radius))
        {
            return false;
        }
    }
    return true;
}

// True when the pyramid proves the sphere is completely behind what was drawn.
//
// The test is conservative by construction: it takes the *farthest* surface over
// the whole screen rectangle the sphere covers (four taps at a mip whose texel is
// about that size), and rejects only when the sphere's *nearest* depth is still
// beyond it. A false "visible" costs one draw; a false "occluded" would be a hole
// in the picture, so every approximation in this function leans that way.
bool OccludedByHiZ(float3 center, float radius, float4x4 viewProjection,
                   out float farthestOut, out float nearestOut)
{
    farthestOut = -1.0f;
    nearestOut = -1.0f;

    const float4 clip = mul(viewProjection, float4(center, 1.0f));
    if (clip.w <= 0.0f) return false;                     // at or behind the camera

    const float nearDistance = clip.w - radius;
    if (nearDistance <= 1.0f) return false;               // touches the near plane

    // A standard perspective matrix gives clip.z = A * w + B with the view-space
    // distance w in clip.w, so ndc.z = A + B / w. Both constants have to come out of
    // the matrix, because the near/far pair is the camera's business and duplicating
    // it here is how the two drift apart.
    //
    // B is row 2, column 3 of the view-projection: the view matrix is affine, so it
    // leaves the constant column alone. A is *not* row 2, column 2 - that element is
    // A multiplied by the view's z row (row 3), which is 1 only while the camera
    // looks straight down the world axis. A pitched camera folds cos(pitch) into it:
    // the previous version read 0.9439 where the depth range needed 1.0000 and
    // compared objects at depth 0.9999 against it, so nothing was ever occluded and
    // the whole pass silently did nothing. Row 2 is exactly A times row 3 for the
    // rotated matrix, so projecting one onto the other recovers A for any camera.
    const float3 depthRow = float3(viewProjection._m20, viewProjection._m21, viewProjection._m22);
    const float3 wRow = float3(viewProjection._m30, viewProjection._m31, viewProjection._m32);
    const float wRowLengthSquared = dot(wRow, wRow);
    const float depthScale = (wRowLengthSquared > 1.0e-12f)
                                 ? (dot(depthRow, wRow) / wRowLengthSquared)
                                 : viewProjection._m22;
    const float depthBias = viewProjection._m23;
    const float nearestDepth = depthScale + (depthBias / nearDistance);
    if (nearestDepth <= 0.0f) return false;               // in front of the near plane

    const float2 ndc = clip.xy / clip.w;
    const float2 radiusNdc = float2(abs(radius * viewProjection._m00),
                                    abs(radius * viewProjection._m11)) / clip.w;

    const float2 minNdc = ndc - radiusNdc;
    const float2 maxNdc = ndc + radiusNdc;
    if ((maxNdc.x < -1.0f) || (minNdc.x > 1.0f) || (maxNdc.y < -1.0f) || (minNdc.y > 1.0f))
    {
        return false;                                     // off screen: not ours to cull
    }

    // Straddling any edge: skip the pyramid test entirely. The footprint below is
    // folded into [0, 1], so an object that crosses the border would have its
    // off-screen half clamped onto the screen edge - the corner taps then read the
    // border texels (a near wall hugging the edge, duplicated outward by the clamp)
    // and can reject an object that is right there on screen. The pyramid simply
    // does not describe what is outside the frame, and this test exists to be
    // conservative: "possibly visible" costs one draw, a hole costs the picture.
    if ((minNdc.x <= -1.0f) || (minNdc.y <= -1.0f) || (maxNdc.x >= 1.0f) || (maxNdc.y >= 1.0f))
    {
        return false;
    }

    // NDC y grows upwards; texture row 0 is the *top* row. Mirroring y is what makes
    // the footprint land on the object instead of on the sky above it - the first
    // version forgot, and every tap was taken from the wrong half of the screen, so
    // the maximum was almost always the far plane and nothing was ever culled.
    const float2 baseExtent = g_Frame.HiZ.xy;
    const float2 uvMin = float2(saturate(minNdc.x * 0.5f + 0.5f), saturate(0.5f - maxNdc.y * 0.5f));
    const float2 uvMax = float2(saturate(maxNdc.x * 0.5f + 0.5f), saturate(0.5f - minNdc.y * 0.5f));
    const float2 rectMin = uvMin * baseExtent;
    const float2 rectMax = uvMax * baseExtent;

    // Pick the mip whose texel is about as large as the rectangle: one tap then
    // covers everything the sphere can touch, and the tap is already a maximum.
    const float2 rectSize = max(rectMax - rectMin, float2(1.0f, 1.0f));
    const float mipLevel = clamp(ceil(log2(max(rectSize.x, rectSize.y))), 0.0f,
                                 max(g_Frame.HiZ.z - 1.0f, 0.0f));
    const uint mip = (uint)mipLevel;

    const float2 mipScale = exp2(-mipLevel);
    const int2 mipExtent = int2(max(int2(baseExtent * mipScale), int2(1, 1)));
    const int maxX = mipExtent.x - 1;
    const int maxY = mipExtent.y - 1;

    const int2 low = clamp(int2(floor(rectMin * mipScale)), int2(0, 0), int2(maxX, maxY));
    const int2 high = clamp(int2(ceil(rectMax * mipScale)) - 1, int2(0, 0), int2(maxX, maxY));

    float farthest = g_HiZ.Load(int3(low.x, low.y, mip));
    farthest = max(farthest, g_HiZ.Load(int3(high.x, low.y, mip)));
    farthest = max(farthest, g_HiZ.Load(int3(low.x, high.y, mip)));
    farthest = max(farthest, g_HiZ.Load(int3(high.x, high.y, mip)));

    // Depth per metre at this distance: d(depth)/dw = -m23 / w^2, evaluated at the
    // sphere's near point so the slack can only grow with distance, never shrink.
    const float depthPerMeter = abs(depthBias) / (nearDistance * nearDistance);
    const float slack = max(depthPerMeter * kOcclusionSlackMeters, kOcclusionDepthFloor);

    farthestOut = farthest;
    nearestOut = nearestDepth;

    return nearestDepth > (farthest + slack);
}

// ---- phase 1 ----------------------------------------------------------------
//
// Every "reject" is a flag rather than a return, and every append goes through one
// InterlockedAdd per *wave*: WaveActiveCountBits() sizes the reservation,
// WavePrefixCountBits() hands each lane its slot inside it, and only the first lane
// touches the global counter. With 20 000 objects and one counter slot, that is the
// difference between twenty thousand serialised atomics and six hundred.
//
// A lane that has already returned cannot be counted by a wave intrinsic, which is
// exactly why nothing returns any more.
[numthreads(64, 1, 1)]
void CullPhase1(uint3 threadId : SV_DispatchThreadID)
{
    // Every wave intrinsic below is evaluated by the whole wave, so none of them sits
    // inside a branch: the flags are computed in uniform control flow and only the
    // *use* of them is predicated. `firstLane` is the one lane that will talk to the
    // global counters.
    const bool inRange = threadId.x < g_Cull.ObjectCount;
    const bool occlusionEnabled = (g_Cull.Flags & kFlagOcclusion) != 0u;
    const bool firstLane = WaveIsFirstLane();

    GpuObject object;
    object.Center = float3(0.0f, 0.0f, 0.0f);
    object.Packed = 0u;

    bool frustumPassed = false;
    bool occluded = false;
    bool farRect = false;
    bool behind = false;
    uint nearestMicro = 0u;
    uint farthestMicro = 0u;
    uint objectIndex = 0u;

    if (inRange)
    {
        objectIndex = threadId.x;
        object = g_Objects[objectIndex];

        const float radius = ObjectRadius(object);
        frustumPassed = FrustumVisible(object, radius);

        if (frustumPassed && occlusionEnabled)
        {
            // The centre is relative to this frame's eye; the pyramid and the
            // previous matrix belong to the frame they were built in. Adding the
            // eye delta carries the centre back across the camera's motion, which
            // is what makes "the same point, one frame earlier" exact for static
            // geometry. The frustum test above keeps the current-space centre:
            // those planes are this frame's, and the delta is a previous-frame
            // quantity - mixing them is how a correct correction turns into a
            // new bug.
            const float3 centreInPrevFrame = object.Center + g_Cull.CameraDelta;

            float farthest = -1.0f;
            float nearest = -1.0f;
            occluded = OccludedByHiZ(centreInPrevFrame, radius, g_Frame.PrevViewProjection,
                                     farthest, nearest);

            farRect = farthest >= 0.99999f;
            behind = (farthest >= 0.0f) && (nearest > farthest);
            if (nearest > 0.0f)
            {
                nearestMicro = (uint)(nearest * 1000000.0f);
                farthestMicro = (uint)(max(farthest, 0.0f) * 1000000.0f);
            }
        }
    }

    // ---- counters, one atomic each per wave --------------------------------
    const uint frustumCount = WaveActiveCountBits(frustumPassed);
    const uint occludedCount = WaveActiveCountBits(occluded);
    const uint farRectCount = WaveActiveCountBits(farRect);
    const uint behindCount = WaveActiveCountBits(behind);
    const bool counted = frustumPassed && (nearestMicro != 0u);
    const uint nearestSum = WaveActiveSum(counted ? nearestMicro : 0u);
    const uint farthestSum = WaveActiveSum(counted ? farthestMicro : 0u);

    if (firstLane)
    {
        if (frustumCount != 0u) InterlockedAdd(g_Counters[kCounterFrustum], frustumCount);
        if (occludedCount != 0u) InterlockedAdd(g_Counters[kCounterOccluded], occludedCount);
        if (farRectCount != 0u) InterlockedAdd(g_Counters[kCounterHiZFarRects], farRectCount);
        if (behindCount != 0u) InterlockedAdd(g_Counters[kCounterHiZBehind], behindCount);
        if (nearestSum != 0u) InterlockedAdd(g_Counters[kCounterHiZNearestSum], nearestSum);
        if (farthestSum != 0u) InterlockedAdd(g_Counters[kCounterHiZFarthestSum], farthestSum);
    }

    // ---- the candidate list (occluded, worth a second look) ----------------
    const uint candidateCount = WaveActiveCountBits(occluded);
    uint candidateBase = 0u;
    if ((candidateCount != 0u) && firstLane)
    {
        InterlockedAdd(g_Counters[kCounterCandidates], candidateCount, candidateBase);
    }
    candidateBase = WaveReadLaneFirst(candidateBase);

    const uint candidateOffset = WavePrefixCountBits(occluded);
    // The reservation is clamped to what the list still holds before any lane writes,
    // so the append counter never names an entry the buffer does not have.
    const uint candidateReserved = (candidateBase < g_Cull.CandidateCapacity)
                                       ? min(candidateCount, g_Cull.CandidateCapacity - candidateBase)
                                       : 0u;
    if (occluded && (candidateOffset < candidateReserved))
    {
        g_Candidates[candidateBase + candidateOffset] = objectIndex;
    }

    // ---- the visible list (the slot becomes SV_InstanceID) -----------------
    const bool visible = frustumPassed && !occluded;
    const uint visibleCount = WaveActiveCountBits(visible);
    uint visibleBase = 0u;
    if ((visibleCount != 0u) && firstLane)
    {
        InterlockedAdd(g_Counters[kCounterAppend1], visibleCount, visibleBase);
    }
    visibleBase = WaveReadLaneFirst(visibleBase);

    const uint visibleOffset = WavePrefixCountBits(visible);
    const uint visibleReserved = (visibleBase < g_Cull.Phase1Capacity)
                                     ? min(visibleCount, g_Cull.Phase1Capacity - visibleBase)
                                     : 0u;
    if (visible && (visibleOffset < visibleReserved))
    {
        g_Visible1[visibleBase + visibleOffset] = objectIndex;
    }
}

// A separate dispatch, so every culling thread has already finished: the draw
// arguments are derived from the final counter value, not from a race.
[numthreads(1, 1, 1)]
void BuildArgumentsPhase1(uint3 threadId : SV_DispatchThreadID)
{
    if ((threadId.x != 0u) || (threadId.y != 0u) || (threadId.z != 0u)) return;

    const uint count = min(g_Counters[kCounterAppend1], g_Cull.Phase1Capacity);
    g_Counters[kCounterPhase1Count] = count;

    DrawArguments output;
    output.VertexCountPerInstance = g_Cull.VertexCount;
    output.InstanceCount = count;
    output.StartVertexLocation = 0;
    output.StartInstanceLocation = 0;
    g_Args1[0] = output;
}

// ---- phase 2 ----------------------------------------------------------------
[numthreads(64, 1, 1)]
void CullPhase2(uint3 threadId : SV_DispatchThreadID)
{
    const uint candidateCount = min(g_Counters[kCounterCandidates], g_Cull.CandidateCapacity);
    const bool firstLane = WaveIsFirstLane();

    bool rescued = false;
    uint objectIndex = 0u;

    if (threadId.x < candidateCount)
    {
        objectIndex = g_Candidates[threadId.x];

        // Checked before the dereference, exactly as in ConeCull: the candidate list is
        // phase 1's output, but a stale entry would otherwise index the object table
        // out of range - a page fault on hardware, not a wrong pixel.
        if (objectIndex >= g_Cull.ObjectCount) objectIndex = 0u;

        const GpuObject object = g_Objects[objectIndex];

        // Same test, new pyramid, current matrix: only what is *still* hidden stays
        // hidden, and everything else is drawn later in this very frame.
        float farthest = -1.0f;
        float nearest = -1.0f;
        const bool stillHidden =
            OccludedByHiZ(object.Center, ObjectRadius(object), g_Frame.ViewProjection,
                          farthest, nearest);
        rescued = !stillHidden;
    }

    const uint rescuedCount = WaveActiveCountBits(rescued);
    uint base = 0u;
    if ((rescuedCount != 0u) && firstLane)
    {
        InterlockedAdd(g_Counters[kCounterAppend2], rescuedCount, base);
    }
    base = WaveReadLaneFirst(base);

    const uint offset = WavePrefixCountBits(rescued);
    const uint reserved = (base < g_Cull.Phase2Capacity)
                              ? min(rescuedCount, g_Cull.Phase2Capacity - base)
                              : 0u;
    if (rescued && (offset < reserved))
    {
        g_Visible2[base + offset] = objectIndex;
    }
}

[numthreads(1, 1, 1)]
void BuildArgumentsPhase2(uint3 threadId : SV_DispatchThreadID)
{
    if ((threadId.x != 0u) || (threadId.y != 0u) || (threadId.z != 0u)) return;

    const uint count = min(g_Counters[kCounterAppend2], g_Cull.Phase2Capacity);

    DrawArguments output;
    output.VertexCountPerInstance = g_Cull.VertexCount;
    output.InstanceCount = count;
    output.StartVertexLocation = 0;
    output.StartInstanceLocation = 0;
    g_Args2[0] = output;

    // The number the telemetry readback reports: everything the two draws cover.
    g_Counters[kCounterVisible] = g_Counters[kCounterPhase1Count] + count;
}
