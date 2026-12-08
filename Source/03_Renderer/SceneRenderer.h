#pragma once

#include "01_Core/Math/Matrix.h"
#include "02_RHI/BindlessHeap.h"
#include "02_RHI/GpuBuffer.h"
#include "02_RHI/PipelineState.h"
#include "02_RHI/RootSignature.h"
#include "02_RHI/UploadRingBuffer.h"
#include "03_Renderer/CullPipeline.h"
#include "03_Renderer/GpuScene.h"
#include "03_Renderer/RenderCamera.h"
#include "03_Renderer/ShaderCache.h"

//
// SceneRenderer.h - the GPU-driven frame.
//
// What one frame does, in order, all of it on the GPU after the CPU has written
// one object array:
//
//   1. GpuScene rebases 10 000 object positions against the camera in double
//      precision and hands them to the upload ring (one memcpy-sized write).
//   2. CullPipeline dispatches Assets/Shaders/Cull.cs over every object: six
//      frustum plane tests, an atomic append of the survivors into a compacted
//      index list, then a one-thread dispatch that turns the count into
//      D3D12_DRAW_ARGUMENTS.
//   3. ExecuteIndirect issues the whole visible set as *one* draw: a unit cube
//      instanced once per surviving object, with the vertex shader pulling its
//      vertex data and its per-object transform out of raw buffers by index.
//
// The CPU never learns how many objects are visible, never loops over objects per
// draw and never touches the argument buffer. That is the point of the exercise:
// the cost of a frame is one dispatch, one tiny dispatch and one draw call.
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

        // b0 of the mesh pass (see DrawConstants in Mesh.hlsl).
        static constexpr u32 kRootConstantCount = 4;

        // Root parameter index of the unbounded SRV table (descriptor-table mode):
        // [0] = b0 constants, [1] = b1 CBV, [2] = the table.
        static constexpr u32 kDescriptorTableRootParameter = 2;

        // Vertex layout of the pulled data: position (3 floats) + colour (3 floats).
        static constexpr u32 kVertexStride = 24;
        static constexpr u32 kVertexCount = 36;         // 6 faces * 2 triangles * 3
        static constexpr u32 kVertexBufferSize = kVertexCount * kVertexStride;

        // Ceiling on what one frame may submit. 04_World streams 49 chunks of
        // 200-400 entities, i.e. at most 19 600, so the buffers are sized for
        // 20 000 and the frame loop hands over whatever is alive right now.
        // Capacity, not a count: the count changes every time a chunk loads.
        static constexpr u32 kMaxFrameObjects = 20000;

        // The visible list is one 32-bit index per object.
        static constexpr u32 kVisibleBufferBytes = kMaxFrameObjects * 4u;

        // Two 32-bit counters: [0] = last frame's visible count (telemetry),
        // [1] = the atomic append index, reset by the argument builder.
        static constexpr u32 kCounterBytes = 8u;

        // D3D12_DRAW_ARGUMENTS is four 32-bit fields.
        static constexpr u32 kArgumentBytes = 16u;

        // One vertex as the GPU sees it; mirrored by Mesh.hlsl.
        struct Vertex
        {
            f32 Position[3];
            f32 Color[3];
        };

        // b1 payload: written into the upload ring every frame.
        struct FrameConstants
        {
            f32 ViewProjection[16];
        };

        // b0 payload: tiny per-draw scalars, copied at record time.
        struct DrawConstants
        {
            u32 VertexSlot = Rhi::BindlessHeap::kInvalidSlot;
            u32 VisibleSlot = Rhi::BindlessHeap::kInvalidSlot;
            u32 ObjectSlot = Rhi::BindlessHeap::kInvalidSlot;
            u32 VertexCount = kVertexCount;
        };

        SceneRenderer() noexcept = default;
        ~SceneRenderer() noexcept { Shutdown(); }

        SceneRenderer(const SceneRenderer&) = delete;
        SceneRenderer& operator=(const SceneRenderer&) = delete;

        // `forceDescriptorTable` skips the direct-heap path, which is how the
        // fallback is exercised on hardware that supports both.
        bool Initialize(Rhi::RhiDevice& device,
                        Rhi::RhiSwapChain& swapChain,
                        bool forceDescriptorTable = false) noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept
        {
            return (m_VertexSlot != Rhi::BindlessHeap::kInvalidSlot) &&
                   (m_VisibleSlot != Rhi::BindlessHeap::kInvalidSlot) &&
                   (m_ObjectSlot != Rhi::BindlessHeap::kInvalidSlot) &&
                   m_PipelineState.IsValid() && m_CullPipeline.IsValid();
        }

        InitStage LastStage() const noexcept { return m_LastStage; }
        u32 LastExitCode() const noexcept { return kInitFailureExitCode + static_cast<u32>(m_LastStage); }

        // Records one frame's culling and drawing into `commandList`, which must
        // already be recording with the render target and depth buffer bound.
        // `completedFenceValue` recycles the upload-ring segment the GPU finished.
        bool RecordFrame(ID3D12GraphicsCommandList* commandList,
                         const RenderCamera& camera,
                         f32 aspect,
                         u64 completedFenceValue) noexcept;

        // Called once EndFrame() signalled: tells the ring which segment is live.
        void EndFrame(u64 fenceValueForCurrentFrame) noexcept;

        // ---- the objects of this frame --------------------------------------
        //
        // 04_World fills a camera-relative array itself and hands it over here; the
        // renderer then only copies it into the upload ring. The records must have
        // exactly the layout of GpuObject (32 bytes, 16-byte aligned) - the frame
        // loop pins that with static_asserts where the two types meet.
        //
        // `count > kMaxFrameObjects` is refused (returns false) instead of clipped:
        // a truncated array is a silently wrong world, not a slow one.
        //
        // Passing a null array restores the built-in GpuScene, which is what the
        // world-less paths (and the shader tests) use.
        bool SetFrameObjects(const GpuObject* objects, u32 count) noexcept
        {
            if ((objects == nullptr) || (count == 0u) || (count > kMaxFrameObjects))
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

        // ---- telemetry -------------------------------------------------------
        u32 IndirectDrawCount() const noexcept { return 1; }

        // Visible count of the last frame that was read back (0 until a capture
        // completed). The renderer never reads this to draw - it exists only for
        // the window title and the CI trace.
        u32 VisibleCount() const noexcept { return m_VisibleCount; }
        bool StatsAvailable() const noexcept { return m_StatsAvailable; }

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
        const ShaderCache& Shaders() const noexcept { return m_Shaders; }
        const GpuScene& Scene() const noexcept { return m_Scene; }

        // Plain-ASCII explanation of the last initialization failure.
        const char* LastDiagnostic() const noexcept { return m_Diagnostic; }

    private:
        static constexpr u32 kDiagnosticCapacity = 1024;      // see CullPipeline::kMaxErrorText

        // Which binding mode to build, and which stage refused it.
        bool CreateMeshPipeline(Rhi::RhiDevice& device,
                                Rhi::RhiSwapChain& swapChain,
                                Rhi::RootSignature::BindingMode mode,
                                InitStage& stage) noexcept;

        bool CreateCullPipeline(Rhi::RhiDevice& device, InitStage& stage) noexcept;
        bool CreateIndirectResources(Rhi::RhiDevice& device, InitStage& stage) noexcept;

        // First-frame setup of the three indirect buffers: COMMON -> UNORDERED_ACCESS.
        // No CPU copy, no second command list, no fence.
        bool InitializeIndirectStates(ID3D12GraphicsCommandList* commandList) noexcept;

        // Clears the counter pair on the GPU. Called every frame, before the culling
        // dispatch, so the append index never depends on the argument builder having
        // run in the previous frame.
        bool ClearCounter(ID3D12GraphicsCommandList* commandList) noexcept;

        // Writes the diagnostic and, in a debug build, dumps the debug layer.
        bool FailIndirect(Rhi::RhiDevice& device, const char* message) noexcept;

        bool WriteDiagnostic(const char* prefix, const char* detail) noexcept;

        Rhi::RhiDevice* m_Device = nullptr;         // borrowed

        ShaderCache                m_Shaders;
        GpuScene                   m_Scene;
        Rhi::BindlessHeap          m_Bindless;
        Rhi::UploadRingBuffer      m_UploadRing;
        Rhi::RootSignature         m_RootSignature;
        Rhi::PipelineState         m_PipelineState;
        CullPipeline               m_CullPipeline;
        ID3D12CommandSignature*    m_CommandSignature = nullptr;

        Rhi::GpuBuffer m_CubeVertices;
        Rhi::GpuBuffer m_VisibleList;
        Rhi::GpuBuffer m_Counter;
        Rhi::GpuBuffer m_Arguments;

        ID3D12Resource* m_StatsBuffer = nullptr;    // READBACK heap, kCounterBytes

        u32 m_VertexSlot = Rhi::BindlessHeap::kInvalidSlot;
        u32 m_VisibleSlot = Rhi::BindlessHeap::kInvalidSlot;
        u32 m_ObjectSlot = Rhi::BindlessHeap::kInvalidSlot;
        u32 m_CounterUavSlot = Rhi::BindlessHeap::kInvalidSlot;
        bool m_IndirectReady = false;

        InitStage m_LastStage = InitStage::Count;
        char m_Diagnostic[kDiagnosticCapacity] = {};

        bool m_StatsRequested = false;
        bool m_StatsAvailable = false;
        u32  m_VisibleCount = 0;

        // Camera-relative object records are rebuilt every frame; this is the
        // scratch the ring is written through, so no allocation happens per frame.
        static constexpr u32 kObjectsPerBatch = kMaxFrameObjects;

        // External object array for the next frame (04_World), or null for the
        // built-in scene. Borrowed, not owned: it lives in the runtime's arena.
        const GpuObject* m_FrameObjects = nullptr;
        u32 m_FrameObjectCount = 0;
    };
}
