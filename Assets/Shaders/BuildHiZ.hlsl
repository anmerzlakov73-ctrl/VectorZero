// -----------------------------------------------------------------------------
// BuildHiZ.hlsl - the hierarchical depth pyramid behind two-phase occlusion.
//
// The pyramid is one R32_FLOAT texture whose mip 0 is a power-of-two max-reduction
// of the frame's depth buffer and whose mip n is the max of mip n-1's 2x2 blocks.
// Depth here is 0 at the near plane and 1 at the far plane (D3D convention), so
// "max" is "the farthest surface in this region" - which is exactly the value a
// culling test needs: an object whose *nearest* point is still farther than that
// number is behind everything already drawn in this area, and can be skipped.
//
// Two entry points, one per kind of source:
//
//   CopyDepth      mip 0 <- the depth buffer (t0, an SRV over the real DSV).
//                  A Hi-Z texel can cover more than one depth texel when the
//                  client area is not a power of two, so the footprint is walked
//                  and the maximum is taken. The footprint is clamped to 4x4
//                  taps: past that the client is more than 4x wider than the
//                  pyramid base, which the CPU side refuses at creation, so the
//                  clamp can never silently lose a farther surface.
//
//   DownsampleMip  mip n <- mip n-1 (u1, read through a UAV).
//                  Reading through a UAV rather than an SRV is deliberate: it
//                  keeps the whole pyramid in UNORDERED_ACCESS for the duration
//                  of the build, so the pass needs no per-mip state transitions
//                  and cannot deadlock the debug layer's state validation.
//
// Both are cs_6_0. Nothing here needs more: no wave intrinsics, no heap
// indexing, only typed loads and stores on an R32_FLOAT target.
//
// Layouts are mirrored by 03_Renderer/HiZPyramid.h; keep them in sync.
// -----------------------------------------------------------------------------

struct HiZBuildConstants
{
    uint SrcWidth;      // source extent in texels
    uint SrcHeight;
    uint DstWidth;      // destination extent in texels
    uint DstHeight;
};

ConstantBuffer<HiZBuildConstants> g_Build : register(b0);

Texture2D<float>   g_Depth : register(t0);   // CopyDepth: the frame's depth buffer
RWTexture2D<float> g_Dst   : register(u0);   // the mip being written
RWTexture2D<float> g_Src   : register(u1);   // DownsampleMip: the mip below it

// Largest footprint walked by CopyDepth, per axis. See the header comment.
static const uint kMaxFootprintTaps = 4u;

[numthreads(8, 8, 1)]
void CopyDepth(uint3 threadId : SV_DispatchThreadID)
{
    if ((threadId.x >= g_Build.DstWidth) || (threadId.y >= g_Build.DstHeight)) return;

    // The destination texel owns the source rectangle it was magnified from.
    const float scaleX = static_cast<float>(g_Build.SrcWidth) / static_cast<float>(g_Build.DstWidth);
    const float scaleY = static_cast<float>(g_Build.SrcHeight) / static_cast<float>(g_Build.DstHeight);

    const uint x0 = static_cast<uint>(floor(static_cast<float>(threadId.x) * scaleX));
    const uint y0 = static_cast<uint>(floor(static_cast<float>(threadId.y) * scaleY));

    uint x1 = static_cast<uint>(ceil(static_cast<float>(threadId.x + 1u) * scaleX));
    uint y1 = static_cast<uint>(ceil(static_cast<float>(threadId.y + 1u) * scaleY));

    // At least one texel, never past the source, never more than the tap budget.
    x1 = min(min(max(x1, x0 + 1u), x0 + kMaxFootprintTaps), g_Build.SrcWidth);
    y1 = min(min(max(y1, y0 + 1u), y0 + kMaxFootprintTaps), g_Build.SrcHeight);

    float farthest = 0.0f;
    [loop]
    for (uint y = y0; y < y1; ++y)
    {
        [loop]
        for (uint x = x0; x < x1; ++x)
        {
            farthest = max(farthest, g_Depth.Load(int3(static_cast<int>(x), static_cast<int>(y), 0)));
        }
    }

    g_Dst[threadId.xy] = farthest;
}

[numthreads(8, 8, 1)]
void DownsampleMip(uint3 threadId : SV_DispatchThreadID)
{
    if ((threadId.x >= g_Build.DstWidth) || (threadId.y >= g_Build.DstHeight)) return;

    const uint sourceX = threadId.x * 2u;
    const uint sourceY = threadId.y * 2u;

    // The source extent is odd on the way down, so the last column/row of a mip
    // can be a single texel wide; clamping keeps the read inside the mip.
    const uint x1 = min(sourceX + 1u, g_Build.SrcWidth - 1u);
    const uint y1 = min(sourceY + 1u, g_Build.SrcHeight - 1u);

    float farthest = g_Src[uint2(sourceX, sourceY)];
    farthest = max(farthest, g_Src[uint2(x1, sourceY)]);
    farthest = max(farthest, g_Src[uint2(sourceX, y1)]);
    farthest = max(farthest, g_Src[uint2(x1, y1)]);

    g_Dst[threadId.xy] = farthest;
}
