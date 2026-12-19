#pragma once

#include "01_Core/Geometry/UnitCube.h"
#include "01_Core/Math/Matrix.h"
#include "02_RHI/BarrierBatch.h"
#include "02_RHI/BindlessHeap.h"
#include "02_RHI/GpuBuffer.h"
#include "02_RHI/PipelineState.h"
#include "02_RHI/RootSignature.h"
#include "02_RHI/UploadRingBuffer.h"
#include "03_Renderer/CullPipeline.h"
#include "03_Renderer/GpuScene.h"
#include "03_Renderer/HiZPyramid.h"
#include "03_Renderer/MeshletAsset.h"
#include "03_Renderer/RenderCamera.h"
#include "03_Renderer/ShaderCache.h"
#include "03_Renderer/TerrainPass.h"
#include "03_Renderer/TriangleCullPipeline.h"

//
// SceneRenderer.h - the GPU-driven frame.
//
// What one frame does, in order, all of it on the GPU after the CPU has written
// one object array:
//
//   1. The object array reaches the upload ring: either 04_World's camera-relative
//      records (one memcpy) or GpuScene's own rebasing pass.
//   2. CullPhase1 tests every object against the six frustum planes and then, with
//      the depth pyramid left over from the previous frame, against what is
//      already on screen. Survivors go to the phase-1 list, provably hidden
//      objects to the candidate list. BuildArgumentsPhase1 fills the draw
//      arguments.
//   3. ExecuteIndirect draws the phase-1 list: a unit cube instanced once per
//      surviving object, with the vertex shader pulling its vertex data and its
//      per-object transform out of raw buffers by index.
//   4. The depth those draws produced is reduced into a fresh pyramid
//      (BuildHiZ.hlsl), and CullPhase2 re-tests *only the candidates* against it
//      with the current view-projection. Whatever opened up during this frame is
//      appended to the phase-2 list and drawn by a second ExecuteIndirect - so a
//      fast camera turn cannot leave a hole or pop an object in one frame late.
//
// The CPU never learns how many objects are visible, never loops over objects per
// draw and never touches an argument buffer. That is the point of the exercise:
// the cost of a frame is four tiny dispatches, a depth reduction and two draws.
//
// Bindless still has two implementations, chosen from the device's own report and
// overridable with --descriptor-table (see 02_RHI/RootSignature.h):
//
//   * DirectHeapIndexing - ResourceDescriptorHeap[] in the shaders, SM 6.6;
//   * DescriptorTable    - one unbounded SRV table, SM 6.0, every D3D12 part.
//
// Both use the same slot numbers, because the table spans the whole heap, so the
// CPU-side code is identical and the fallback is exercised by CI on every run.
//

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration is fine, so this
    // header stays self-contained).
    using i8  = std::int8_t;
    using u8  = std::uint8_t;
    using i16 = std::int16_t;
    using u16 = std::uint16_t;
    using i32 = std::int32_t;
    using u32 = std::uint32_t;
    using i64 = std::int64_t;
    using u64 = std::uint64_t;
    using f32 = float;
    using f64 = double;
    using usize = std::size_t;

    namespace Rhi
    {
        class RhiDevice;
        class RhiSwapChain;
    }

    class SceneRenderer
    {
    public:
        // Which initialization step failed. Reported by the caller as exit code
        // 50 + stage, so a headless run pinpoints the offending call.
        // The stage numbers are part of the contract: the launcher reports
        // 50 + stage as its exit code, and the CI hint table maps those codes to
        // the failing call.
        enum class InitStage : u32
        {
            Shaders = 0,        // 50: cooked .dxil missing (05_AssetCooker did not run)
            BindlessHeap,       // 51: descriptor heap creation
            RootSignature,      // 52: mesh root signature
            PipelineState,      // 53: mesh pipeline state (SM 6.6 / table support?)
            UploadRing,         // 54: upload-heap ring
            VertexBuffer,       // 55: committed unit-cube resource
            VertexUpload,       // 56: staged copy of the cube
            Descriptor,         // 57: bindless SRV slots
            Scene,              // 58: object generation
            CullPipeline,       // 59: culling root signature + compute pipeline states
            CullBuffers,        // 60: visible list, counter, draw arguments, signature
            Count
        };

        static constexpr u32 kInitFailureExitCode = 50;

        // b0 of the mesh pass (see DrawConstants in Mesh.hlsl): the four buffers the
        // draw can pull from, plus the packing shift of the triangle stream.
        static constexpr u32 kRootConstantCount = 8;

        // Root parameter index of the unbounded SRV table (descriptor-table mode):
        // [0] = b0 constants, [1] = b1 CBV, [2] = the table.
        static constexpr u32 kDescriptorTableRootParameter = 2;

        // Vertex layout of the pulled data: three SNORM16 position components and one
        // octahedral 8.8 word - 8 bytes, a third of the old float3 + float3 table.
        //
        // The colour left the vertex entirely: a cube face has one flat colour, so it
        // is six palette entries in the frame constants (see FrameConstants in
        // Mesh.hlsl) and the vertex supplies only the normal that indexes them.
        static constexpr u32 kVertexStride = 8;
        static constexpr u32 kVertexCount = 36;         // 6 faces * 2 triangles * 3
        static constexpr u32 kVertexBufferSize = kVertexCount * kVertexStride;

        // Ceiling on what one frame may submit. 04_World streams 49 chunks of
        // 200-400 entities, i.e. at most 19 600, so the buffers are sized for
        // 20 000 and the frame loop hands over whatever is alive right now.
        // Capacity, not a count: the count changes every time a chunk loads.
        static constexpr u32 kMaxFrameObjects = 20000;

        // One 32-bit index per object, three lists: phase-1 survivors, the
        // candidates that were occluded in the previous frame, and the phase-2
        // rescues. All three are sized for the ceiling, so a listing can never be
        // silently truncated.
        static constexpr u32 kVisibleBufferBytes = kMaxFrameObjects * 4u;

        // The shared counter block (see CullPipeline::CullCounter):
        // [0] visible total, [1] phase-1 append index, [2] frustum-passed,
        // [3] occluded, [4] candidate append, [5] phase-2 append,
        // [6] resolved phase-1 count, [7..10] Hi-Z diagnostics,
        // [11..19] the triangle funnel, [20..23] the per-phase append cursors.
        static constexpr u32 kCounterCount = static_cast<u32>(CullCounter::Count);
        static constexpr u32 kCounterBytes = kCounterCount * 4u;

        // The first entries of the phase-1 list, copied out with the counters when
        // telemetry is requested. Eight indices answer "is the list real?" - a
        // list full of zeros draws object 0 once per instance, which looks like a
        // solid-colour frame and nothing like a culling bug.
        static constexpr u32 kVisibleProbeEntries = 8u;
        static constexpr u32 kVisibleProbeBytes = kVisibleProbeEntries * 4u;

        // Depth probe, copied with the same telemetry request: one row of sixteen
        // texels from pyramid mip 0 and the same row from the depth buffer. It is
        // the only way to tell "the pyramid has no depth" from "the depth buffer
        // has no depth" - both look like a culling pass that rejects nothing.
        static constexpr u32 kProbeTexels = 16u;
        static constexpr u32 kProbeRowPitch = 256u;         // texture rows are 256-aligned
        static constexpr u32 kProbeOffset = 512u;           // placement alignment
        static constexpr u32 kProbePyramidOffset = kProbeOffset;
        static constexpr u32 kProbeDepthOffset = kProbeOffset + kProbeRowPitch;
        static constexpr u32 kStatsBytes = kProbeDepthOffset + kProbeRowPitch;

        // The pyramid's shadow for the terrain's occlusion test: one coarse mip copied
        // into a readback slot on every frame that rebuilds the pyramid, so the CPU can
        // ask "was that outer rectangle already behind nearer ground" without ever
        // waiting on the GPU. The slot rides the swap chain's frame index, so the frame
        // that maps a slot is the first whose BeginFrame has proven the frame that
        // wrote it retired - three frames of age on this triple-buffered queue, which
        // is exactly what the terrain's camera-motion slack pays for. Mip 5 of the
        // 2048x1024 base is 64x32 texels; a 256-byte row pitch is both the D3D12
        // placement alignment and 64 texels, so the slot needs no padding.
        static constexpr u32 kHiZReadbackMip = 5u;
        static constexpr u32 kHiZReadbackWidth = HiZPyramid::kBaseWidth >> kHiZReadbackMip;
        static constexpr u32 kHiZReadbackHeight = HiZPyramid::kBaseHeight >> kHiZReadbackMip;
        static constexpr u32 kHiZReadbackRowPitch = 256u;
        static constexpr u32 kHiZReadbackSlotBytes = kHiZReadbackRowPitch * kHiZReadbackHeight;
        static constexpr u32 kHiZReadbackSlots = Rhi::UploadRingBuffer::kFramesInFlight;
        static constexpr u32 kHiZReadbackBytes = kHiZReadbackSlotBytes * kHiZReadbackSlots;

        // D3D12_DRAW_ARGUMENTS is four 32-bit fields.
        static constexpr u32 kArgumentBytes = 16u;

        // ---- two-level geometry culling --------------------------------------
        //
        // The cooked meshlet table decides the real numbers at load time; these are
        // the ceilings the buffers are allocated with, and the reason a frame cannot
        // silently truncate a list.
        //
        // Clusters per object: the cooked cube has six (one per face), and the
        // dispatch bound needs an upper limit before the asset is loaded. Eight
        // leaves room for a mesh that splits a little finer without recompiling the
        // renderer - a meshlet list longer than this is refused at load time rather
        // than clipped at draw time.
        static constexpr u32 kMaxClustersPerObject = 8;

        // A stream entry is one packed (instance, vertex) pair; three per triangle,
        // and an instance can contribute at most the whole mesh.
        static constexpr u32 kStreamEntriesPerTriangle = 3u;

        // One vertex as the GPU sees it; mirrored by Mesh.hlsl.
        struct Vertex
        {
            f32 Position[3];
            f32 Color[3];
        };

        // b1 payload: written into the upload ring every frame.
        //
        // The palette travels here instead of in the vertex buffer: a face's colour
        // is a property of the face, and the vertex only carries the normal that
        // names it. Six float4s cost 96 bytes per *frame*; copying the same colour
        // into the 36 vertices cost 432 bytes per *draw* and a third of the vertex
        // stride.
        struct FrameConstants
        {
            f32 ViewProjection[16];
            f32 FaceColor[Geometry::kUnitCubeFaceCount][4];
        };

        static_assert(sizeof(FrameConstants) == (64u + (Geometry::kUnitCubeFaceCount * 16u)),
                      "FrameConstants must match Mesh.hlsl: float4x4 then float4[6]");

        // b0 payload: tiny per-draw scalars, copied at record time.
        struct DrawConstants
        {
            u32 VertexSlot = Rhi::BindlessHeap::kInvalidSlot;
            u32 VisibleSlot = Rhi::BindlessHeap::kInvalidSlot;
            u32 ObjectSlot = Rhi::BindlessHeap::kInvalidSlot;
            u32 VertexCount = kVertexCount;
            u32 TriangleSlot = Rhi::BindlessHeap::kInvalidSlot;
            u32 VertexShift = 8;                 // packed (object << 8) | vertex
            u32 MeshletSlot = Rhi::BindlessHeap::kInvalidSlot;
            // Objects in this frame's instance buffer. The vertex shaders clamp every
            // index they pull against it: a bindless load has no bounds of its own, so
            // an out-of-range one is a device removal (0x887A0006), not a bad pixel.
            u32 ObjectCount = 1;
        };

        static_assert(sizeof(DrawConstants) == (kRootConstantCount * 4u),
                      "DrawConstants must stay one 32-bit value per root constant");

        // ObjectCount(), never zero: the vertex shaders clamp with `count - 1`, so a
        // zero here would wrap the bound instead of tightening it.
        u32 FrameObjectCount() const noexcept
        {
            const u32 count = ObjectCount();
            return (count != 0u) ? count : 1u;
        }

        SceneRenderer() noexcept = default;
        ~SceneRenderer() noexcept { Shutdown(); }

        SceneRenderer(const SceneRenderer&) = delete;
        SceneRenderer& operator=(const SceneRenderer&) = delete;

        // `forceDescriptorTable` skips the direct-heap path, which is how the
        // fallback is exercised on hardware that supports both.
        bool Initialize(Rhi::RhiDevice& device,
                        Rhi::RhiSwapChain& swapChain,
                        bool forceDescriptorTable = false) noexcept;
        // Every frame in flight needs its own object-table descriptor: the loop is the
        // bound, so a change to kFramesInFlight cannot leave a slot out (or read one
        // past the array).
        bool ObjectSlotsValid() const noexcept
        {
            for (u32 slotIndex = 0; slotIndex < Rhi::UploadRingBuffer::kFramesInFlight; ++slotIndex)
            {
                if (m_ObjectSlots[slotIndex] == Rhi::BindlessHeap::kInvalidSlot) return false;
            }
            return true;
        }

        void Shutdown() noexcept;

        bool IsValid() const noexcept
        {
            // The triangle half is part of the contract, not an optional extra: a
            // frame recorded without it would draw the fallback path while the
            // telemetry claimed compute culling. m_TrianglePipelineState is only
            // valid once CreateMeshPipeline() built it, and CreateMeshletResources()
            // has run by the time the renderer reports itself ready.
            return (m_VertexSlot != Rhi::BindlessHeap::kInvalidSlot) &&
                   (m_VisibleSlot != Rhi::BindlessHeap::kInvalidSlot) &&
                   ObjectSlotsValid() &&
                   (m_TriangleStreamSlot1 != Rhi::BindlessHeap::kInvalidSlot) &&
                   (m_TriangleStreamSlot2 != Rhi::BindlessHeap::kInvalidSlot) &&
                   m_PipelineState.IsValid() && m_CullPipeline.IsValid() &&
                   m_TrianglePipelineState.IsValid() && m_TriangleCull.IsValid() &&
                   m_Terrain.IsValid() && m_MeshletAsset.IsLoaded();
        }

        // Barrier accounting for the last recorded frame: how many transitions went
        // out and in how many ResourceBarrier calls. The gap between the two is what
        // the batching bought, and it is reported rather than asserted on.
        u64 BarriersSubmitted() const noexcept { return m_Barriers.SubmittedBarriers(); }
        u64 BarrierCalls() const noexcept { return m_Barriers.Submissions(); }

        InitStage LastStage() const noexcept { return m_LastStage; }
        u32 LastExitCode() const noexcept { return kInitFailureExitCode + static_cast<u32>(m_LastStage); }

        // Records one frame's culling and drawing into `commandList`, which must
        // already be recording with the render target and depth buffer bound.
        // `completedFenceValue` recycles the upload-ring segment the GPU finished.
        bool RecordFrame(ID3D12GraphicsCommandList* commandList,
                         const RenderCamera& camera,
                         f32 aspect,
                         u64 completedFenceValue) noexcept;

        // The upload ring's fence wait, as a plain function pointer: the ring belongs to
        // the RHI, the fence belongs to the swap chain, and the renderer is the only
        // place that knows both. A member of this class rather than a lambda so the ring
        // can keep its header free of any dependency on the renderer.
        static bool WaitForUploadWindow(void* context, u64 fenceValue) noexcept;

        // Called once EndFrame() signalled: tells the ring which segment is live.
        void EndFrame(u64 fenceValueForCurrentFrame) noexcept;

        // ---- the objects of this frame --------------------------------------
        //
        // 04_World fills a camera-relative array itself and hands it over here; the
        // renderer then only copies it into the upload ring. The records must have
        // exactly the layout of GpuObject (16 bytes, 16-byte aligned) - the frame
        // loop pins that with static_asserts where the two types meet.
        //
        // `count > kMaxFrameObjects` is refused (returns false) instead of clipped:
        // a truncated array is a silently wrong world, not a slow one.
        //
        // `count == 0` with a real array is a *legitimate* frame - a world with nothing in
        // it, which is the default one: the terrain needs no entities, so the streamed
        // world is never brought up and the frame has no instances to draw. The cull chain
        // still runs (it always does), reads GpuObjectCount = 0 and touches no record.
        //
        // Passing a null array restores the built-in GpuScene, which is what the
        // world-less paths (and the shader tests) use.
        bool SetFrameObjects(const GpuObject* objects, u32 count) noexcept
        {
            if ((objects == nullptr) || (count > kMaxFrameObjects))
            {
                m_FrameObjects = nullptr;
                m_FrameObjectCount = 0;
                return false;
            }
            m_FrameObjects = objects;
            m_FrameObjectCount = count;
            return true;
        }

        // What the last RecordFrame() submitted: the world's live count when an
        // external array is set, the built-in scene otherwise.
        u32 ObjectCount() const noexcept
        {
            return (m_FrameObjects != nullptr) ? m_FrameObjectCount : GpuScene::kObjectCount;
        }

        // Bytes one frame's object array needs, at the current ceiling.
        static constexpr u64 FrameObjectBufferBytes() noexcept
        {
            return static_cast<u64>(kMaxFrameObjects) * static_cast<u64>(sizeof(GpuObject));
        }

        // ---- occlusion culling controls --------------------------------------
        //
        // Runtime toggles, both for the demo keys and for the headless runs. They
        // only choose which dispatches are recorded; no buffer is reallocated, so
        // flipping them cannot fail and cannot hitch.
        void SetOcclusionEnabled(bool enabled) noexcept { m_OcclusionEnabled = enabled; }
        bool OcclusionEnabled() const noexcept { return m_OcclusionEnabled; }
        bool ToggleOcclusion() noexcept
        {
            m_OcclusionEnabled = !m_OcclusionEnabled;
            return m_OcclusionEnabled;
        }

        // ---- two cameras, not one ---------------------------------------------
        //
        // Recording a frame takes a *render* camera: the one the meshes are drawn
        // with, the one the player flies, the one that always follows the mouse.
        //
        // The culling passes get a second one, the *cull* camera. Every frame that
        // nothing is frozen it is simply a copy of the render camera, so the two are
        // indistinguishable and the two-phase logic behaves exactly as before. A debug
        // freeze (the 'F' key) stops only this second one: its view-projection, its
        // copy of the instance array, the pyramid it culled against and the matrix
        // that pyramid was rasterised with all stay at the moment of the freeze, while
        // the render camera keeps flying.
        //
        // That split is the whole point of the freeze. Freezing the *render* camera
        // instead - which is what an earlier version effectively did by handing the
        // draw the frozen, camera-relative instance array - glued the world to the
        // screen: the picture was pixel-identical no matter where you flew, and the
        // culled geometry was never visible from the side. Now the decision is stuck
        // in the past and the picture is not, so flying around a frozen decision shows
        // exactly which objects it threw away.
        void SetCullFrozen(bool frozen) noexcept
        {
            if (m_CullFrozen && !frozen) m_CullHistoryDirty = true;
            m_CullFrozen = frozen;
        }
        bool CullFrozen() const noexcept { return m_CullFrozen; }

        // Stop the cull camera where the caller stands. The anchor is needed here and
        // not on the first frozen frame, because the streaming world has to be pinned
        // to it from this frame on - the frozen index lists name objects by position in
        // an array that must not be renumbered underneath them.
        void FreezeCullingHere(const Vec3d& worldPosition) noexcept
        {
            m_CullAnchor = worldPosition;
            SetCullFrozen(true);
        }

        // Where the cull camera stopped, in world metres. Valid while frozen: it is
        // the anchor the streaming world has to be pinned to, so the instance array
        // the frozen index list points into keeps the same objects in the same order.
        const Vec3d& CullAnchor() const noexcept { return m_CullAnchor; }
        u32 FrozenObjectCount() const noexcept { return m_FrozenObjectCount; }

        // ---- telemetry -------------------------------------------------------
        // Two ExecuteIndirect calls now: the phase-1 list and the phase-2 rescues.
        u32 IndirectDrawCount() const noexcept { return 2; }

        // Last frame's culling numbers (valid once ResolveStats() succeeded).
        u32 FrustumPassedCount() const noexcept { return m_FrustumCount; }
        u32 OccludedCount() const noexcept { return m_OccludedCount; }
        u32 RescuedCount() const noexcept { return m_RescuedCount; }
        u32 HiZDepthRectCount() const noexcept { return m_HiZDepthRects; }
        u32 HiZBehindCount() const noexcept { return m_HiZBehind; }
        u32 HiZNearestSum() const noexcept { return m_HiZNearestSum; }
        u32 HiZFarthestSum() const noexcept { return m_HiZFarthestSum; }

        // Culling flags the last recorded frame ran with. Bit 0 is the occlusion
        // test: reading it back separately is what separates "the test never ran"
        // from "the test ran and found nothing hidden".
        u32 LastCullFlags() const noexcept { return m_LastCullFlags; }
        const HiZPyramid& HiZ() const noexcept { return m_HiZ; }

        // Visible count of the last frame that was read back (0 until a capture
        // completed). The renderer never reads this to draw - it exists only for
        // the window title and the CI trace.
        u32 VisibleCount() const noexcept { return m_VisibleCount; }
        // Values of the two probe rows (depth in [0,1]); -1 means "not read".
        const f32* PyramidProbe() const noexcept { return m_PyramidProbe; }
        const f32* DepthProbe() const noexcept { return m_DepthProbe; }

        // GPU list contents from the last ResolveStats(), for the smoke report only.
        const u32* VisibleProbe() const noexcept { return m_VisibleProbe; }
        bool StatsAvailable() const noexcept { return m_StatsAvailable; }

        // The terrain's cull split as of the last ResolveStats(): snapped with the GPU
        // counters so the cull line describes one frame's worth of one frame, rather
        // than whatever the live pass decided between the copy and the print.
        u32 StatsTerrainFrustumCulledRects() const noexcept { return m_StatsTerrainFrustumCulled; }
        u32 StatsTerrainHiZCulledRects() const noexcept { return m_StatsTerrainHiZCulled; }

        // ---- the triangle funnel (last frame that was read back) --------------
        //
        // Level 1: clusters of the visible instances that the normal cone tested, and
        // how many of them were rejected as a unit.
        u32 ClustersTested() const noexcept { return m_ClustersTested; }
        u32 ClustersConeCulled() const noexcept { return m_ClustersConeCulled; }
        // Triangles owned by those rejected clusters: they never reached level 2.
        u32 TrianglesConeCulled() const noexcept { return m_TrianglesConeCulled; }
        // Level 2: triangles of the surviving clusters, and where each one went. The
        // four outcomes add up to the tested count exactly - that identity is what
        // the CI gate checks, because a funnel that does not close is a culling pass
        // that is quietly dropping geometry.
        u32 TrianglesTested() const noexcept { return m_TrianglesTested; }
        u32 TrianglesBackface() const noexcept { return m_TrianglesBackface; }
        u32 TrianglesFrustum() const noexcept { return m_TrianglesFrustum; }
        u32 TrianglesSubpixel() const noexcept { return m_TrianglesSubpixel; }
        u32 TrianglesEmitted() const noexcept { return m_TrianglesEmitted; }
        u32 TrianglesDrawn() const noexcept { return m_TrianglesDrawn; }

        // ---- meshlet data the draw is driven by --------------------------------
        u32 MeshletCount() const noexcept { return m_MeshletCount; }
        u32 MeshTriangleCount() const noexcept { return m_MeshTriangleCount; }
        u32 MaxTrianglesPerCluster() const noexcept { return m_MaxTrianglesPerCluster; }

        // Off for an A/B: the draws fall back to one instance per visible object with
        // 36 vertices and the rasterizer's own back-face test, which is what the
        // renderer did before the triangle pipeline existed.
        void SetTriangleCullingEnabled(bool enabled) noexcept { m_TriangleCullingEnabled = enabled; }
        bool TriangleCullingEnabled() const noexcept { return m_TriangleCullingEnabled; }

        // ---- terrain MVP (see TerrainPass.h) ---------------------------------
        //
        // 'G' flips between the solid-fill PSO and the wireframe one. Both exist from
        // initialization, so this only chooses which is bound - no pipeline is built
        // on a key press, and an automated run can start in either mode.
        bool ToggleTerrainWireframe() noexcept { return m_Terrain.ToggleWireframe(); }
        void SetTerrainWireframe(bool wireframe) noexcept { m_Terrain.SetWireframe(wireframe); }
        bool TerrainWireframe() const noexcept { return m_Terrain.Wireframe(); }
        bool TerrainEnabled() const noexcept { return m_Terrain.Enabled(); }
        // ---- the streamed cubes ------------------------------------------------
        //
        // Off by default: the two cube draws are skipped and the frame is the clipmap,
        // so the rings, the level of detail and the wireframe are what the picture is
        // about. --with-cubes turns them back on, and every culling and geometry gate in
        // CI runs with that flag, so the numbers those gates read are still produced by
        // the path they were written for.
        //
        // The culling dispatches, the Hi-Z pyramid and the statistics run either way:
        // the decision is what the counters report, and a run that stopped computing it
        // would be a different run, not a quieter one.
        void SetWorldDrawn(bool drawn) noexcept { m_WorldDrawn = drawn; }
        bool WorldDrawn() const noexcept { return m_WorldDrawn; }
        void SetTerrainEnabled(bool enabled) noexcept { m_Terrain.SetEnabled(enabled); }
        u32 TerrainVertexCount() const noexcept { return m_Terrain.VertexCount(); }

        // ---- the clipmap rings (see TerrainPass.h) ------------------------------
        //
        // Auto is the default and it is the rings: nine nested squares around the camera,
        // each snapped to 2 of its own cells, rebuilt from one centre per ring every frame.
        // '1'..'4' pin one level over the whole field (one rectangle, no seams), 'L' goes
        // back to the rings. Neither a level nor a mode rebuilds a PSO or touches a
        // resource: the rectangle list is CPU state and the draws read it.
        bool SetTerrainLod(u32 lod) noexcept { return m_Terrain.SetLod(lod); }

        // 'B': the scale references. They are not part of the clipmap - they are what the
        // clipmap is *measured* against - so they have their own switch and their own count.
        bool ToggleTerrainLandmarks() noexcept { return m_Terrain.ToggleLandmarks(); }
        void SetTerrainLandmarks(bool enabled) noexcept { m_Terrain.SetLandmarks(enabled); }
        bool TerrainLandmarks() const noexcept { return m_Terrain.Landmarks(); }
        u32 TerrainLandmarkCount() const noexcept { return m_Terrain.LandmarkCount(); }
        void SetTerrainAutoLod(bool autoLod) noexcept { m_Terrain.SetAutoLod(autoLod); }
        bool TerrainAutoLod() const noexcept { return m_Terrain.AutoLod(); }
        u32 TerrainPinnedLod() const noexcept { return m_Terrain.PinnedLod(); }
        u32 TerrainRectCount() const noexcept { return m_Terrain.RectCount(); }
        u32 TerrainRectsAtLod(u32 lod) const noexcept { return m_Terrain.RectanglesAtLod(lod); }
        u32 TerrainQuadsAtLod(u32 lod) const noexcept { return m_Terrain.QuadsAtLod(lod); }
        u32 TerrainStitchedEdgeCount() const noexcept { return m_Terrain.StitchedEdgeCount(); }

        // The terrain's two cull tests, apart: what the frustum threw away and what the
        // previous frame's pyramid proved hidden. CulledRectCount stays their sum - the
        // number the drawn pair adds up to - and these are the split the summary prints.
        u32 TerrainFrustumCulledRectCount() const noexcept { return m_Terrain.FrustumCulledRectCount(); }
        u32 TerrainHiZCulledRectCount() const noexcept { return m_Terrain.HiZCulledRectCount(); }
        u32 TerrainFrustumCulledTriangleCount() const noexcept { return m_Terrain.FrustumCulledTriangleCount(); }
        u32 TerrainHiZCulledTriangleCount() const noexcept { return m_Terrain.HiZCulledTriangleCount(); }

        // How the altitude bias resolved this frame: the level the block under the camera is
        // drawn at (0..5), and the two numbers it came from - the camera's height above the
        // ground under it, and that ground height. Printed as one line so "the camera is high
        // and the ground got cheaper" is readable in the trace next to the triangle count.
        u32 TerrainBaseLodOffset() const noexcept { return m_Terrain.BaseLodOffset(); }
        f32 TerrainAltitudeMetres() const noexcept { return m_Terrain.AltitudeMetres(); }
        f32 TerrainGroundMetres() const noexcept { return m_Terrain.GroundMetres(); }

        // The snapped centre the rings are built around, in world metres.
        f32 TerrainCentreX() const noexcept { return m_Terrain.CentreX(); }
        f32 TerrainCentreZ() const noexcept { return m_Terrain.CentreZ(); }
        bool TerrainCameraOverCentreBlock() const noexcept { return m_Terrain.CameraOverCentreBlock(); }

        // The camera the last frame's rings were computed from (RenderCamera::WorldPosition
        // at the moment RecordFrame ran). Printed next to the level map so a picture that
        // does not follow the player can be diagnosed from the trace alone.
        f32 TerrainLodCameraX() const noexcept { return m_Terrain.LodCameraX(); }
        f32 TerrainLodCameraY() const noexcept { return m_Terrain.LodCameraY(); }
        f32 TerrainLodCameraZ() const noexcept { return m_Terrain.LodCameraZ(); }

        // The level of the ground as eight rows of eight digits, south row first
        // ("66666666 ..."): each digit is the level that covers the centre of that block,
        // i.e. the coverage the rectangles tile. Two maps, because one grid cannot be both
        // wide enough for a 4 km field and fine enough to show the block under the player:
        //
        //   TerrainLevelGrid  64 blocks of 512 m over the whole field - where the coarse
        //                     rings are, and that they moved with the camera;
        //   TerrainNearGrid   64 blocks of 32 m over the camera's own window - the finest
        //                     ring sitting under it.
        //
        // 71 characters each, and the only form in which "the high-detail block sits under
        // the camera" is a string comparison rather than an opinion about a screenshot.
        u32 TerrainLevelGrid(wchar_t* buffer, u32 capacity) const noexcept;
        u32 TerrainNearGrid(wchar_t* buffer, u32 capacity) const noexcept;

        u32 TerrainTriangleCount() const noexcept { return m_Terrain.TriangleCount(); }

        // "clipmap 58 rect(s) (0:4096 1:3072 ... 8:96 quads) 50624 tris" or
        // "clipmap LOD 2 base fixed, rings kept 38336 tris" - one formatter for the title and for the
        // trace, so the two cannot describe different decisions for the same frame.
        // Returns the length written.
        u32 TerrainSummary(wchar_t* buffer, u32 capacity) const noexcept;

        // Asks the next RecordFrame() to copy the counter into a readback buffer.
        void RequestStats() noexcept { m_StatsRequested = true; }
        bool StatsPending() const noexcept { return m_StatsRequested; }

        // Maps the readback buffer; call only after the GPU finished the frame
        // (RhiSwapChain::WaitForGpu). Returns false when nothing was requested.
        bool ResolveStats() noexcept;

        // ---- introspection ---------------------------------------------------
        Rhi::RootSignature::BindingMode Binding() const noexcept { return m_RootSignature.Mode(); }
        bool UsingDescriptorTable() const noexcept
        {
            return m_RootSignature.Mode() == Rhi::RootSignature::BindingMode::DescriptorTable;
        }
        u64 UploadRingCapacity() const noexcept { return m_UploadRing.Capacity(); }

        // Per-frame ring window and how much of it the last frame used. The previous
        // ring died by filling up silently; these two numbers make the next one
        // obvious in the log instead of in a bug report.
        u64 UploadRingFrameWindowBytes() const noexcept { return m_UploadRing.FrameWindowBytes(); }
        u64 UploadRingFrameUsedBytes() const noexcept { return m_UploadRing.FrameUsedBytes(); }

        // How often the ring had to block on a window's own fence, and how often it
        // refused a frame because it could not prove the window was free. The first is
        // the measurement that the guarantee engaged (a run without vsync, where the
        // CPU is ahead of the GPU, must not report zero); the second is a bug if it is
        // ever non-zero, because a refused frame means the device outlived its own
        // bookkeeping by exactly one frame.
        u32 UploadRingWindowWaits() const noexcept { return m_UploadRing.WindowWaits(); }
        u32 UploadRingWindowRejects() const noexcept { return m_UploadRing.WindowRejects(); }
        const ShaderCache& Shaders() const noexcept { return m_Shaders; }
        const GpuScene& Scene() const noexcept { return m_Scene; }

        // Plain-ASCII explanation of the last initialization failure.
        const char* LastDiagnostic() const noexcept { return m_Diagnostic; }

        // ---- debug layer accounting -------------------------------------------
        //
        // Drains every message the D3D12 debug layer stored since the previous call
        // into the startup trace and keeps running counts. A frame that trips a
        // validation rule is otherwise silent: the layer prints to the debugger
        // output, which a headless run never reads, and the frame renders anyway -
        // which is exactly how #646 and #953 survived until someone ran it under a
        // debugger. No-op (counts stay 0) when the layer is not enabled.
        void DrainDebugLayerErrors() noexcept;
        u32 DebugLayerErrorCount() const noexcept { return m_DebugLayerErrors; }
        u32 DebugLayerMessageCount() const noexcept { return m_DebugLayerMessages; }

    private:
        static constexpr u32 kDiagnosticCapacity = 1024;      // see CullPipeline::kMaxErrorText

        // Which binding mode to build, and which stage refused it.
        bool CreateMeshPipeline(Rhi::RhiDevice& device,
                                Rhi::RhiSwapChain& swapChain,
                                Rhi::RootSignature::BindingMode mode,
                                InitStage& stage) noexcept;

        bool CreateCullPipeline(Rhi::RhiDevice& device, InitStage& stage) noexcept;
        bool CreateIndirectResources(Rhi::RhiDevice& device, InitStage& stage) noexcept;

        // Clears the whole counter block on the GPU. Called every frame, before the
        // culling dispatches, so an append index never depends on the argument
        // builder having run in the previous frame.
        bool ClearCounter(ID3D12GraphicsCommandList* commandList) noexcept;

        // Records one transition, skipping it when the resource is already there.
        // Records a transition into the frame's open batch (or straight into the
        // list when the batch is aimed at another list, which is what a one-off path
        // needs). Not static any more: the batch is per-frame state.
        void TransitionTo(ID3D12GraphicsCommandList* commandList,
                          ID3D12Resource* resource,
                          D3D12_RESOURCE_STATES& current,
                          D3D12_RESOURCE_STATES next) noexcept;

        // Sends every barrier recorded so far in one call. Called in front of every
        // dispatch, draw and copy: the batch groups barriers, it never reorders them
        // relative to the work that depends on them.
        void FlushBarriers() noexcept { (void)m_Barriers.Flush(); }

        // One ExecuteIndirect over `arguments`, reading its index list through
        // `visibleSlot`. Both draws share this path, so the two cannot drift.
        void RecordDraw(ID3D12GraphicsCommandList* commandList,
                        ID3D12Resource* arguments,
                        u32 visibleSlot,
                        u32 objectSlot,
                        D3D12_GPU_VIRTUAL_ADDRESS frameConstants) noexcept;

        // The triangle-stream variant: same command, but the draw reads the compact
        // stream the compute pass wrote and the vertex shader decodes (instance,
        // vertex) from it. The pipeline state for it has rasterizer culling *off* -
        // the back faces were already removed on the GPU, and leaving the rasterizer
        // out of it is what makes that claim checkable instead of merely plausible.
        void RecordTriangleDraw(ID3D12GraphicsCommandList* commandList,
                                ID3D12Resource* arguments,
                                u32 triangleSlot,
                                u32 objectSlot,
                                D3D12_GPU_VIRTUAL_ADDRESS frameConstants) noexcept;

        // Runs the three dispatches of one phase (phaseNumber is 1 or 2: which pair of
        // append cursors it uses) and leaves the stream and the draw
        // arguments ready for RecordTriangleDraw(). Returns false on a diagnostic.
        bool RecordTriangleCull(ID3D12GraphicsCommandList* commandList,
                                ID3D12Resource* visibleList,
                                ID3D12Resource* clusterList,
                                D3D12_RESOURCE_STATES& clusterState,
                                ID3D12Resource* stream,
                                D3D12_RESOURCE_STATES& streamState,
                                ID3D12Resource* arguments,
                                D3D12_RESOURCE_STATES& argumentsState,
                                D3D12_GPU_VIRTUAL_ADDRESS frameConstants,
                                D3D12_GPU_VIRTUAL_ADDRESS objects,
                                u32 phaseNumber,
                                u32 phaseCounterIndex) noexcept;

        // Loads the cooked meshlet blob the cooker wrote, validates it against the
        // built-in unit cube, and creates the buffers the culling pass reads.
        bool CreateMeshletResources(Rhi::RhiDevice& device, InitStage& stage) noexcept;

        // Writes the diagnostic and, in a debug build, dumps the debug layer.
        bool FailIndirect(Rhi::RhiDevice& device, const char* message) noexcept;

        bool WriteDiagnostic(const char* prefix, const char* detail) noexcept;

        Rhi::RhiDevice* m_Device = nullptr;         // borrowed
        Rhi::RhiSwapChain* m_SwapChain = nullptr;   // borrowed: the depth buffer lives there

        ShaderCache                m_Shaders;
        GpuScene                   m_Scene;
        Rhi::BindlessHeap          m_Bindless;
        Rhi::UploadRingBuffer      m_UploadRing;
        Rhi::RootSignature         m_RootSignature;
        Rhi::PipelineState         m_PipelineState;
        CullPipeline               m_CullPipeline;
        TriangleCullPipeline       m_TriangleCull;

        // The terrain MVP (see TerrainPass.h): a procedural clipmap, one flat colour,
        // two PSOs. It owns its own root signature and never touches a bindless slot,
        // so it is independent of the culling chain above and of the binding mode.
        TerrainPass                m_Terrain;
        HiZPyramid                 m_HiZ;
        ID3D12CommandSignature*    m_CommandSignature = nullptr;

        Rhi::GpuBuffer m_CubeVertices;
        Rhi::GpuBuffer m_VisiblePhase1;
        Rhi::GpuBuffer m_Candidates;
        Rhi::GpuBuffer m_VisiblePhase2;
        Rhi::GpuBuffer m_Counter;
        Rhi::GpuBuffer m_ArgumentsPhase1;
        Rhi::GpuBuffer m_ArgumentsPhase2;

        // ---- geometry culling resources (see TriangleCullPipeline.h) ----------
        MeshletAsset   m_MeshletAsset;         // the cooked blob, validated at load
        Rhi::GpuBuffer m_MeshIndices;          // cooked, cluster-ordered triangle list
        Rhi::GpuBuffer m_MeshletTable;         // cooked clusters (sphere + cone)
        Rhi::GpuBuffer m_ClusterList1;         // surviving clusters of the phase-1 list
        Rhi::GpuBuffer m_ClusterList2;
        Rhi::GpuBuffer m_TriangleStream1;      // packed (instance, vertex), 3 per triangle
        Rhi::GpuBuffer m_TriangleStream2;
        Rhi::GpuBuffer m_TriangleArguments1;   // ExecuteIndirect arguments of each stream
        Rhi::GpuBuffer m_TriangleArguments2;
        Rhi::PipelineState m_TrianglePipelineState;   // VSMainTriangles, rasterizer culling off

        u32 m_TriangleStreamSlot1 = Rhi::BindlessHeap::kInvalidSlot;
        u32 m_TriangleStreamSlot2 = Rhi::BindlessHeap::kInvalidSlot;
        u32 m_MeshletCount = 0;
        u32 m_MeshTriangleCount = 0;
        u32 m_MaxTrianglesPerCluster = 0;
        u32 m_StreamCapacity = 0;              // in entries, a multiple of 3

        ID3D12Resource* m_StatsBuffer = nullptr;    // READBACK heap, kCounterBytes

        // The pyramid's shadow for the terrain (see kHiZReadback*): one buffer, three
        // slots, and per-slot metadata pairing each copy with the matrix and eye the
        // pyramid was *built* with - the pair is what makes a stale slot honest. Written
        // when the copy is recorded, read when the slot is mapped three frames later;
        // the swap chain's slot fence is what makes that read safe.
        ID3D12Resource* m_HiZReadback = nullptr;    // READBACK heap, kHiZReadbackBytes
        f32 m_HiZBuiltViewProjection[16] = {};
        f32 m_HiZBuiltEye[3] = {};
        bool m_HiZSlotValid[kHiZReadbackSlots] = {};
        f32 m_HiZSlotViewProjection[kHiZReadbackSlots][16] = {};
        f32 m_HiZSlotEye[kHiZReadbackSlots][3] = {};
        u32 m_StatsTerrainFrustumCulled = 0;
        u32 m_StatsTerrainHiZCulled = 0;

        u32 m_VertexSlot = Rhi::BindlessHeap::kInvalidSlot;
        u32 m_VisibleSlot = Rhi::BindlessHeap::kInvalidSlot;          // phase 1
        u32 m_VisiblePhase2Slot = Rhi::BindlessHeap::kInvalidSlot;    // phase 2
        // One object-table SRV per frame in flight, not one in total. A descriptor
        // write is a CPU write into memory the GPU reads when it *executes* a recorded
        // command list, so a single slot rewritten every frame is a data race with the
        // frames still in flight: at 60 Hz with vsync the GPU is idle when the CPU gets
        // there, and at 500 fps without it the CPU is two frames ahead and rewrites the
        // descriptor while the driver is reading it for the frame being drawn. A torn
        // read of a 64-bit buffer address is not a wrong pixel - it is a read at an
        // address nobody allocated, which is 0x887A0006.
        //
        // Indexed by frame slot, so the descriptor written this frame belongs to the
        // slot the swap chain has *proven* retired (see UploadRingBuffer::BeginFrame).
        u32 m_ObjectSlots[Rhi::UploadRingBuffer::kFramesInFlight] = {
            Rhi::BindlessHeap::kInvalidSlot, Rhi::BindlessHeap::kInvalidSlot,
            Rhi::BindlessHeap::kInvalidSlot };
        u32 m_CounterUavSlot = Rhi::BindlessHeap::kInvalidSlot;
        // The same view, in the CPU-only heap: what ClearUnorderedAccessViewUint takes
        // as its ViewCPUHandle (see BindlessHeap::CreateClearUav).
        u32 m_CounterClearView = Rhi::BindlessHeap::kInvalidClearView;

        // Debug-layer accounting: how many stored messages were already drained, and
        // how many of them were validation errors.
        u64 m_SeenDebugMessages = 0;
        u32 m_DebugLayerErrors = 0;
        u32 m_DebugLayerMessages = 0;
        bool m_SlotsReported = false;

        // Resource states, tracked explicitly. Every transition goes through
        // TransitionTo(), which is a no-op when the state already matches, so a
        // barrier is never recorded twice and a debug-layer state error cannot
        // hide behind a "it worked last frame" assumption. COMMON is the state
        // every resource starts in, which is why the first frame needs no special
        // case: COMMON -> UAV is a legal (and the intended) first transition.
        D3D12_RESOURCE_STATES m_Visible1State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_Visible2State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_CandidatesState = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_CounterState = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_Arguments1State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_Arguments2State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_Cluster1State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_Cluster2State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_Stream1State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_Stream2State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_TriangleArguments1State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_TriangleArguments2State = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_HiZState = D3D12_RESOURCE_STATE_COMMON;
        D3D12_RESOURCE_STATES m_DepthState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        ID3D12Resource* m_DepthResource = nullptr;   // borrowed; re-checked every frame

        bool m_IndirectReady = false;
        bool m_HasCullResults = false;               // at least one cull ran: freeze is meaningful
        bool m_OcclusionEnabled = true;
        bool m_CullFrozen = false;

        // The terrain's cull camera: the six planes and the eye they are relative to. Live
        // frames re-take it from the render camera every frame; a freeze keeps the planes
        // it caught, so the ground's cut sector stands still while the picture flies.
        f32 m_TerrainCullPlanes[24] = {};
        Vec3d m_TerrainCullEye = {};
        bool m_TerrainCullValid = false;
        // The frame's barrier batch. One member, re-targeted at the command list at
        // the start of every recording, so transitions coalesce without any helper
        // having to carry the batch through its parameters.
        Rhi::BarrierBatch m_Barriers;

        f32  m_PrevViewProjection[16] = {};          // the matrix the pyramid was built with

        // The eye that frame was recorded with - the one m_PrevViewProjection and
        // the pyramid were built under. CameraDelta for phase 1 is this frame's
        // eye minus this member, and both are stored under the same end-of-frame
        // gate as the matrix, so the delta always spans exactly the frame all
        // three describe. A delta measured against any other eye would reproject
        // with the wrong frame's parallax - which is the bug this pair exists to
        // make impossible.
        Vec3d m_PrevCullEye = {};

        // The cull camera's position, in world metres. The streaming world is pinned
        // here while a freeze lasts, so the instance array the frozen index lists point
        // into keeps the same objects in the same order.
        Vec3d m_CullAnchor = {};

        // Set on the first frozen frame: while it is true the culling dispatches are not
        // recorded, so the visible lists, the draw arguments and the pyramid stay the
        // ones that frame produced. m_FrozenObjectCount is how many objects that frame
        // saw - a frozen list that suddenly reaches further than the live array means
        // the streaming world moved underneath it, and the freeze has to be dropped.
        bool  m_FrozenRecorded = false;
        u32   m_FrozenObjectCount = 0;

        // Set when a freeze ends: the pyramid and the "previous" matrix describe the
        // frozen view, and phase 1 must not trust them against a camera that just
        // jumped back. One frame without occlusion re-establishes both.
        bool m_CullHistoryDirty = false;
        u32 m_FrustumCount = 0;
        u32 m_OccludedCount = 0;
        u32 m_RescuedCount = 0;
        u32 m_HiZDepthRects = 0;
        u32 m_HiZBehind = 0;
        u32 m_HiZNearestSum = 0;
        u32 m_HiZFarthestSum = 0;
        u32 m_LastCullFlags = 0;

        // The triangle funnel, from the same readback as the instance numbers.
        u32 m_ClustersTested = 0;
        u32 m_ClustersConeCulled = 0;
        u32 m_TrianglesConeCulled = 0;
        u32 m_TrianglesTested = 0;
        u32 m_TrianglesBackface = 0;
        u32 m_TrianglesFrustum = 0;
        u32 m_TrianglesSubpixel = 0;
        u32 m_TrianglesEmitted = 0;
        u32 m_TrianglesDrawn = 0;
        bool m_TriangleCullingEnabled = true;
        bool m_WorldDrawn = false;
        // True when the last recorded frame actually ran the triangle pass (it is
        // skipped while the culling is frozen, and when it is switched off).
        bool m_TriangleCullingActive = false;

        InitStage m_LastStage = InitStage::Count;
        char m_Diagnostic[kDiagnosticCapacity] = {};

        bool m_StatsRequested = false;
        bool m_StatsAvailable = false;
        u32  m_VisibleCount = 0;
        u32  m_VisibleProbe[kVisibleProbeEntries] = {};
        f32  m_PyramidProbe[kProbeTexels] = {};
        f32  m_DepthProbe[kProbeTexels] = {};

        // Camera-relative object records are rebuilt every frame; this is the
        // scratch the ring is written through, so no allocation happens per frame.
        static constexpr u32 kObjectsPerBatch = kMaxFrameObjects;

        // External object array for the next frame (04_World), or null for the
        // built-in scene. Borrowed, not owned: it lives in the runtime's arena.
        const GpuObject* m_FrameObjects = nullptr;
        u32 m_FrameObjectCount = 0;
    };
}
