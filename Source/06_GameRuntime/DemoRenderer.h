#pragma once

#include "02_RHI/PipelineState.h"
#include "03_Renderer/RenderCamera.h"
#include "03_Renderer/SceneRenderer.h"

//
// DemoRenderer.h - the runtime's view of a frame.
//
// 03_Renderer owns everything GPU-driven (culling, the indirect draw, the scene).
// This class owns what belongs to a *window*: the swap chain frame, the image
// self-check that proves the frame actually drew something, and the diagnostics
// the launcher turns into exit codes.
//
// The split keeps the renderer testable without a window and keeps the window
// code free of pipeline state.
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

    class DemoRenderer
    {
    public:
        // Pipeline failures use 50 + the SceneRenderer stage (50 shaders, 51 heap,
        // 52 root signature, 53 PSO, ... see SceneRenderer::InitStage).
        static constexpr u32 kInitFailureExitCode = SceneRenderer::kInitFailureExitCode;

        // Forwarded for the render loop's periodic status line (CPU-side only: no
        // readback, no stall).
        u64 UploadRingFrameWindowBytes() const noexcept { return m_Scene.UploadRingFrameWindowBytes(); }
        u64 UploadRingFrameUsedBytes() const noexcept { return m_Scene.UploadRingFrameUsedBytes(); }

        DemoRenderer() noexcept = default;
        ~DemoRenderer() noexcept { Shutdown(); }

        DemoRenderer(const DemoRenderer&) = delete;
        DemoRenderer& operator=(const DemoRenderer&) = delete;

        // Both objects are borrowed and must outlive the renderer.
        bool Initialize(Rhi::RhiDevice& device,
                        Rhi::RhiSwapChain& swapChain,
                        bool forceDescriptorTable = false) noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept { return m_Scene.IsValid() && (m_SwapChain != nullptr); }

        // 50 + stage on a pipeline failure, so a headless run pinpoints the call.
        u32 LastExitCode() const noexcept
        {
            return m_InitFailed ? m_Scene.LastExitCode() : 45u;
        }

        // Clears the back buffer, records the GPU-driven frame and presents.
        //
        // `captureImage` additionally copies the finished back buffer into a
        // readback buffer, so the caller can verify after the frame that the draw
        // put pixels on screen. A compile-time winding check proves the geometry;
        // only this proves what the rasterizer did with it.
        bool RenderFrame(const RenderCamera& camera, const f32 clearColor[4], bool captureImage = false) noexcept;

        // ---- image self-check results (last captured frame) -------------------
        bool ImageCaptured() const noexcept { return m_ImageCaptured; }
        u32  CapturedPixelCount() const noexcept { return m_CapturedPixels; }
        u32  NonClearPixelCount() const noexcept { return m_NonClearPixels; }

        // How many distinct shades the captured frame contains (each channel
        // quantised to three bits). One or two shades means a flat clear or a
        // single unshaded slab; a streamed world with towers and haze sits far
        // above that. Coverage alone cannot tell those apart any more - the
        // world legitimately fills the whole viewport from the demo camera.
        u32  DistinctColorCount() const noexcept { return m_DistinctColors; }

        // Five sampled pixels from the captured frame, in the buffer's own byte
        // order, so a "flat" report can name the colour instead of describing it.
        // Four corners plus the centre is enough to tell a sky/ground split from a
        // single slab covering everything.
        const u8* SamplePixels() const noexcept { return m_SampledPixels; }
        u32  ClearColorRed() const noexcept { return m_ClearColorBytes[0]; }
        u32  ClearColorGreen() const noexcept { return m_ClearColorBytes[1]; }
        u32  ClearColorBlue() const noexcept { return m_ClearColorBytes[2]; }
        const char* ImageCheckFailure() const noexcept { return m_ImageCheckFailure; }

        // Hands the frame's camera-relative instances to the renderer. 04_World
        // produced them (it subtracted the camera in double), so the renderer only
        // copies them into the upload ring. Returns false when the array does not
        // fit the renderer's ceiling or the layout does not match.
        bool SetFrameObjects(const GpuObject* objects, u32 count) noexcept
        {
            return m_Scene.SetFrameObjects(objects, count);
        }

        // ---- occlusion culling controls --------------------------------------
        // 'O' toggles the Hi-Z test. 'F' freezes the *cull* camera - its matrix, its
        // instance array and its pyramid - while the render camera (the picture, the
        // mouse, the keys) keeps flying, so the culled geometry can be inspected from
        // any angle.
        bool ToggleOcclusion() noexcept { return m_Scene.ToggleOcclusion(); }
        void SetOcclusionEnabled(bool enabled) noexcept { m_Scene.SetOcclusionEnabled(enabled); }

        // ---- terrain: the clipmap rings ---------------------------------------
        // 'G' flips the ground between solid fill and wireframe. Both PSOs are built
        // during initialization, so this never creates anything and cannot fail.
        bool ToggleTerrainWireframe() noexcept { return m_Scene.ToggleTerrainWireframe(); }
        void SetTerrainWireframe(bool wireframe) noexcept { m_Scene.SetTerrainWireframe(wireframe); }
        bool TerrainWireframe() const noexcept { return m_Scene.TerrainWireframe(); }
        VZ::u32 TerrainVertexCount() const noexcept { return m_Scene.TerrainVertexCount(); }
        void SetWorldDrawn(bool drawn) noexcept { m_Scene.SetWorldDrawn(drawn); }
        bool WorldDrawn() const noexcept { return m_Scene.WorldDrawn(); }
        // '1'..'4' pin a level over the whole field, 'L' returns to the rings.
        bool SetTerrainLod(VZ::u32 lod) noexcept { return m_Scene.SetTerrainLod(lod); }

        // 'B': the scale references (see TerrainPass.h). Mirrored here because every
        // terrain accessor the runtime uses goes through this class.
        bool ToggleTerrainLandmarks() noexcept { return m_Scene.ToggleTerrainLandmarks(); }
        void SetTerrainLandmarks(bool enabled) noexcept { m_Scene.SetTerrainLandmarks(enabled); }
        bool TerrainLandmarks() const noexcept { return m_Scene.TerrainLandmarks(); }
        VZ::u32 TerrainLandmarkCount() const noexcept { return m_Scene.TerrainLandmarkCount(); }
        void SetTerrainAutoLod(bool autoLod) noexcept { m_Scene.SetTerrainAutoLod(autoLod); }
        bool TerrainAutoLod() const noexcept { return m_Scene.TerrainAutoLod(); }
        VZ::u32 TerrainPinnedLod() const noexcept { return m_Scene.TerrainPinnedLod(); }
        VZ::u32 TerrainRectCount() const noexcept { return m_Scene.TerrainRectCount(); }
        VZ::u32 TerrainRectsAtLod(VZ::u32 lod) const noexcept { return m_Scene.TerrainRectsAtLod(lod); }
        VZ::u32 TerrainQuadsAtLod(VZ::u32 lod) const noexcept { return m_Scene.TerrainQuadsAtLod(lod); }
        VZ::u32 TerrainStitchedEdgeCount() const noexcept { return m_Scene.TerrainStitchedEdgeCount(); }
        // The terrain's two cull tests, apart: the frustum's share and the previous
        // frame's pyramid's. CulledRectCount stays their sum; these are the split the
        // summary prints next to it.
        VZ::u32 TerrainFrustumCulledRectCount() const noexcept
        {
            return m_Scene.TerrainFrustumCulledRectCount();
        }

        VZ::u32 TerrainHiZCulledRectCount() const noexcept { return m_Scene.TerrainHiZCulledRectCount(); }
        VZ::u32 TerrainFrustumCulledTriangleCount() const noexcept
        {
            return m_Scene.TerrainFrustumCulledTriangleCount();
        }

        VZ::u32 TerrainHiZCulledTriangleCount() const noexcept
        {
            return m_Scene.TerrainHiZCulledTriangleCount();
        }

        // The same split as of the last stats resolve - what the cull line reports.
        VZ::u32 StatsTerrainFrustumCulledRects() const noexcept
        {
            return m_Scene.StatsTerrainFrustumCulledRects();
        }

        VZ::u32 StatsTerrainHiZCulledRects() const noexcept { return m_Scene.StatsTerrainHiZCulledRects(); }
        // The altitude bias, as the frame resolved it: the base level the rings were built
        // with (0 under 40 m above the ground, 3 over 180), the camera's height over the
        // ground under it, and that ground height - the three numbers the trace prints.
        VZ::u32 TerrainBaseLodOffset() const noexcept { return m_Scene.TerrainBaseLodOffset(); }
        VZ::f32 TerrainAltitudeMetres() const noexcept { return m_Scene.TerrainAltitudeMetres(); }
        VZ::f32 TerrainGroundMetres() const noexcept { return m_Scene.TerrainGroundMetres(); }
        VZ::f32 TerrainCentreX() const noexcept { return m_Scene.TerrainCentreX(); }
        VZ::f32 TerrainCentreZ() const noexcept { return m_Scene.TerrainCentreZ(); }
        bool TerrainCameraOverCentreBlock() const noexcept { return m_Scene.TerrainCameraOverCentreBlock(); }
        VZ::f32 TerrainLodCameraX() const noexcept { return m_Scene.TerrainLodCameraX(); }
        VZ::f32 TerrainLodCameraY() const noexcept { return m_Scene.TerrainLodCameraY(); }
        VZ::f32 TerrainLodCameraZ() const noexcept { return m_Scene.TerrainLodCameraZ(); }
        VZ::u32 TerrainLevelGrid(wchar_t* buffer, VZ::u32 capacity) const noexcept
        {
            return m_Scene.TerrainLevelGrid(buffer, capacity);
        }

        // The same map over the camera's own window: 8 x 8 blocks of 32 m around the snapped
        // centre, where the answer is the finest ring rather than the coarsest.
        VZ::u32 TerrainNearGrid(wchar_t* buffer, VZ::u32 capacity) const noexcept
        {
            return m_Scene.TerrainNearGrid(buffer, capacity);
        }
        VZ::u32 TerrainTriangleCount() const noexcept { return m_Scene.TerrainTriangleCount(); }
        VZ::u32 TerrainSummary(wchar_t* buffer, VZ::u32 capacity) const noexcept
        {
            return m_Scene.TerrainSummary(buffer, capacity);
        }
        bool OcclusionEnabled() const noexcept { return m_Scene.OcclusionEnabled(); }
        void SetCullFrozen(bool frozen) noexcept { m_Scene.SetCullFrozen(frozen); }
        void FreezeCullingHere(const Vec3d& worldPosition) noexcept
        {
            m_Scene.FreezeCullingHere(worldPosition);
        }
        bool CullFrozen() const noexcept { return m_Scene.CullFrozen(); }
        const Vec3d& CullAnchor() const noexcept { return m_Scene.CullAnchor(); }
        u32 FrozenObjectCount() const noexcept { return m_Scene.FrozenObjectCount(); }

        // ---- telemetry -------------------------------------------------------
        u32 ObjectCount() const noexcept { return m_Scene.ObjectCount(); }
        u32 FrustumPassedCount() const noexcept { return m_Scene.FrustumPassedCount(); }
        u32 OccludedCount() const noexcept { return m_Scene.OccludedCount(); }
        u32 RescuedCount() const noexcept { return m_Scene.RescuedCount(); }
        u32 HiZDepthRectCount() const noexcept { return m_Scene.HiZDepthRectCount(); }
        u32 HiZBehindCount() const noexcept { return m_Scene.HiZBehindCount(); }
        u32 HiZNearestSum() const noexcept { return m_Scene.HiZNearestSum(); }
        u32 HiZFarthestSum() const noexcept { return m_Scene.HiZFarthestSum(); }
        u32 LastCullFlags() const noexcept { return m_Scene.LastCullFlags(); }

        // Barrier accounting for the last recorded frame (see BarrierBatch.h).
        u64 BarriersSubmitted() const noexcept { return m_Scene.BarriersSubmitted(); }
        u64 BarrierCalls() const noexcept { return m_Scene.BarrierCalls(); }

        // ---- the triangle funnel (see SceneRenderer.h) -----------------------
        // Level 1 rejects clusters by their normal cone, level 2 rejects the
        // individual triangles of the survivors. The two together are what turns
        // "how many objects" into "how many triangles reached the rasterizer".
        u32 ClustersTested() const noexcept { return m_Scene.ClustersTested(); }
        u32 ClustersConeCulled() const noexcept { return m_Scene.ClustersConeCulled(); }
        u32 TrianglesConeCulled() const noexcept { return m_Scene.TrianglesConeCulled(); }
        u32 TrianglesTested() const noexcept { return m_Scene.TrianglesTested(); }
        u32 TrianglesBackface() const noexcept { return m_Scene.TrianglesBackface(); }
        u32 TrianglesFrustum() const noexcept { return m_Scene.TrianglesFrustum(); }
        u32 TrianglesSubpixel() const noexcept { return m_Scene.TrianglesSubpixel(); }
        u32 TrianglesEmitted() const noexcept { return m_Scene.TrianglesEmitted(); }
        u32 TrianglesDrawn() const noexcept { return m_Scene.TrianglesDrawn(); }
        u32 MeshTriangleCount() const noexcept { return m_Scene.MeshTriangleCount(); }
        u32 MeshletCount() const noexcept { return m_Scene.MeshletCount(); }
        u32 MaxTrianglesPerCluster() const noexcept { return m_Scene.MaxTrianglesPerCluster(); }
        // Triangles the visible instances contain in total - the number the funnel
        // starts from, before any geometry culling at all.
        u32 VisibleTriangleCount() const noexcept
        {
            return m_Scene.VisibleCount() * m_Scene.MeshTriangleCount();
        }
        void SetTriangleCullingEnabled(bool enabled) noexcept { m_Scene.SetTriangleCullingEnabled(enabled); }
        bool TriangleCullingEnabled() const noexcept { return m_Scene.TriangleCullingEnabled(); }
        const f32* PyramidProbe() const noexcept { return m_Scene.PyramidProbe(); }
        const f32* DepthProbe() const noexcept { return m_Scene.DepthProbe(); }

        // The GPU's own visible list, head only, from the last telemetry readback.
        const u32* VisibleProbe() const noexcept { return m_Scene.VisibleProbe(); }
        u32 IndirectDrawCount() const noexcept { return m_Scene.IndirectDrawCount(); }
        u32 VisibleCount() const noexcept { return m_Scene.VisibleCount(); }
        bool StatsAvailable() const noexcept { return m_Scene.StatsAvailable(); }

        // Asks the next frame to copy the visible count back for the title bar.
        void RequestStats() noexcept { m_Scene.RequestStats(); }

        // ---- diagnostics -----------------------------------------------------
        // D3D12 debug layer accounting: the scene drains the layer's message store at
        // the end of every recorded frame, so by the time the run ends these are the
        // totals for the whole process. Both stay 0 with the layer disabled.
        void DrainDebugLayerErrors() noexcept { m_Scene.DrainDebugLayerErrors(); }
        u32 DebugLayerErrorCount() const noexcept { return m_Scene.DebugLayerErrorCount(); }
        u32 DebugLayerMessageCount() const noexcept { return m_Scene.DebugLayerMessageCount(); }

        const char* LastDiagnostic() const noexcept;
        bool DeviceWasRemoved() const noexcept { return m_DeviceRemoved; }

        Rhi::RootSignature::BindingMode Binding() const noexcept { return m_Scene.Binding(); }
        bool UsingDescriptorTable() const noexcept { return m_Scene.UsingDescriptorTable(); }
        u64 UploadRingCapacity() const noexcept { return m_Scene.UploadRingCapacity(); }
        u32 UploadRingWindowWaits() const noexcept { return m_Scene.UploadRingWindowWaits(); }
        u32 UploadRingWindowRejects() const noexcept { return m_Scene.UploadRingWindowRejects(); }
        // Waits that actually blocked on a slot's fence. Together with the ring's own
        // count this is the measurement of "was the CPU ahead of the GPU": the ring's
        // number is usually zero because the swap chain's identical wait for the same
        // slot gets there first, and the ring then finds the value already retired.
        // Defined in the .cpp: RhiSwapChain is only forward-declared here.
        u32 SwapChainFenceBlocks() const noexcept;

    private:
        bool CaptureBackBuffer(ID3D12GraphicsCommandList* commandList, const f32 clearColor[4]) noexcept;
        bool ResolveCapture() noexcept;
        bool EnsureCaptureResources() noexcept;

        Rhi::RhiDevice*    m_Device = nullptr;      // borrowed
        Rhi::RhiSwapChain* m_SwapChain = nullptr;   // borrowed
        SceneRenderer      m_Scene;

        bool m_InitFailed = false;

        // ---- image self-check state -----------------------------------------
        ID3D12Resource* m_CaptureBuffer = nullptr;      // READBACK heap
        u32             m_CapturePitch = 0;
        u32             m_CaptureWidth = 0;
        u32             m_CaptureHeight = 0;
        bool            m_CapturePending = false;
        bool            m_ImageCaptured = false;
        u8              m_ClearColorBytes[3] = { 0, 0, 0 };   // clear colour as RGBA8
        u32             m_CapturedPixels = 0;
        u32             m_DistinctColors = 0;
        u8              m_SampledPixels[20] = {};   // TL, TR, BL, BR, centre (RGBA)
        u32             m_NonClearPixels = 0;
        char            m_ImageCheckFailure[128] = {};

        // Fixed-buffer diagnostics: no allocation on a failure path.
        static constexpr u32 kDiagnosticCapacity = 1024;
        char m_Diagnostic[kDiagnosticCapacity] = {};
        bool m_DeviceRemoved = false;
    };
}
