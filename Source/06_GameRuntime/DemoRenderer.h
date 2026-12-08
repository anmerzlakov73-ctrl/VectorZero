#pragma once

#include "01_Core/Math/Matrix.h"
#include "02_RHI/BindlessHeap.h"
#include "02_RHI/GpuBuffer.h"
#include "02_RHI/PipelineState.h"
#include "02_RHI/RootSignature.h"
#include "02_RHI/UploadRingBuffer.h"

//
// DemoRenderer.h - the first 3D object: a spinning, flat-shaded cube drawn
// through a fully bindless, vertex-pulling pipeline.
//
// What the frame looks like from the RHI's point of view:
//
//   1. UploadRingBuffer::BeginFrame() recycles the segment the GPU finished with;
//   2. the two matrices are copied into a fresh ring allocation, whose GPU virtual
//      address becomes the b1 root CBV - the GPU reads them while executing, which
//      is exactly why they cannot simply live on the CPU stack;
//   3. the bindless heap is bound and the vertex buffer is addressed by slot -
//      either through ResourceDescriptorHeap[] (direct heap indexing, SM 6.6) or
//      through an unbounded SRV descriptor table (every D3D12 part, tier 2+);
//   4. DrawInstanced(36, 1, 0, 0): no input layout, no vertex buffer, no index
//      buffer - the vertex shader pulls everything from SV_VertexID.
//
// The cube's 36 vertices live in a default-heap GpuBuffer filled once at
// initialization through GpuBuffer::UploadSync(); the bindless slot that points
// at it is handed to the shader as a 32-bit root constant.
//
// Bindless has two implementations and the renderer picks one at runtime:
//
//   * DirectHeapIndexing - preferred, needs SM 6.6 + resource binding tier 3;
//   * DescriptorTable    - the portable fallback, needs only tier 2.
//
// The preferred path is *attempted*, not assumed: if the root signature or the
// pipeline state is rejected (an older d3d12.dll refuses the heap-indexing root
// signature flags, for instance), the renderer logs the validator's message and
// rebuilds on the fallback. This is what makes the demo run on "any" DX12 GPU
// instead of on the machines it happened to be written on.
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
        // Which initialization step failed. Reported by the caller as exit code
        // 50 + stage, so a headless run pinpoints the offending DX12 call without
        // needing a debugger or a log.
        enum class InitStage : u32
        {
            Shaders = 0,        // embedded DXIL missing (dxc build step skipped?)
            BindlessHeap,       // descriptor heap creation
            RootSignature,      // D3D12SerializeRootSignature / CreateRootSignature
            PipelineState,      // CreateGraphicsPipelineState (e.g. unsupported SM 6.6)
            UploadRing,         // upload-heap ring
            VertexBuffer,       // committed vertex resource
            VertexUpload,       // staged copy of the cube
            Descriptor,         // bindless SRV slot for the vertex buffer
            Count
        };

        // First exit code the caller uses for a pipeline failure.
        static constexpr u32 kInitFailureExitCode = 50;

        // b0 holds exactly these four DWORDs (see DrawConstants in Cube.hlsl).
        static constexpr u32 kRootConstantCount = 4;

        // Root parameter index of the unbounded SRV table (descriptor-table mode):
        // [0] = b0 constants, [1] = b1 CBV, [2] = the table.
        static constexpr u32 kDescriptorTableRootParameter = 2;

        // Vertex layout of the pulled data: position (3 floats) + colour (3 floats).
        static constexpr u32 kVertexStride = 24;
        static constexpr u32 kVertexCount = 36;         // 6 faces * 2 triangles * 3
        static constexpr u32 kVertexBufferSize = kVertexCount * kVertexStride;

        // One vertex as the GPU sees it; the layout is mirrored by Cube.hlsl.
        struct Vertex
        {
            f32 Position[3];
            f32 Color[3];
        };

        // b1 payload: written into the upload ring every frame.
        struct FrameMatrices
        {
            f32 ViewProjection[16];
            f32 World[16];
        };

        // b0 payload: tiny per-draw scalars, copied at record time.
        struct DrawConstants
        {
            u32 VertexHeapSlot = Rhi::BindlessHeap::kInvalidSlot;
            u32 VertexStride = kVertexStride;
            u32 VertexCount = kVertexCount;
            u32 Padding = 0;
        };

        DemoRenderer() noexcept = default;
        ~DemoRenderer() noexcept { Shutdown(); }

        DemoRenderer(const DemoRenderer&) = delete;
        DemoRenderer& operator=(const DemoRenderer&) = delete;

        // Both objects are borrowed and must outlive the renderer.
        // `forceDescriptorTable` skips the direct-heap path, which is how the
        // fallback is exercised on hardware that supports both.
        bool Initialize(Rhi::RhiDevice& device,
                        Rhi::RhiSwapChain& swapChain,
                        bool forceDescriptorTable = false) noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept { return m_VertexSlot != Rhi::BindlessHeap::kInvalidSlot; }

        // Set when Initialize() returns false; Count when everything succeeded.
        InitStage LastStage() const noexcept { return m_LastStage; }
        u32 LastExitCode() const noexcept { return kInitFailureExitCode + static_cast<u32>(m_LastStage); }

        // Clears the back buffer, draws the cube and presents.
        //
        // `captureImage` additionally copies the finished back buffer into a
        // readback buffer, so the caller can verify after the frame that the draw
        // actually put pixels on screen (see ImagePixelCount()). That is the only
        // way to tell a correct winding from one the rasterizer culled away: a
        // compile-time normal check proves the geometry, not the rasterizer's
        // interpretation of it.
        bool RenderFrame(const f32 clearColor[4],
                         const FrameMatrices& matrices,
                         bool captureImage = false) noexcept;

        // Results of the last captured frame. `pixels` is the back buffer size,
        // `nonClear` the number of pixels that differ from the clear colour.
        bool ImageCaptured() const noexcept { return m_ImageCaptured; }
        u32  CapturedPixelCount() const noexcept { return m_CapturedPixels; }
        u32  NonClearPixelCount() const noexcept { return m_NonClearPixels; }
        const char* ImageCheckFailure() const noexcept { return m_ImageCheckFailure; }

        u32 BindlessSlot() const noexcept { return m_VertexSlot; }

        // Plain-ASCII explanation of the last failure - the validator's message for
        // a refused root signature, or "EndFrame failed at Present, hr=..., device
        // removed reason=..." for a failed frame. The caller traces it and shows it
        // in the error dialog: "exit code 43" alone never explained anything.
        const char* LastDiagnostic() const noexcept { return m_Diagnostic; }

        // True when the last frame failed because the GPU was lost (TDR / driver
        // reset), which is what GetDeviceRemovedReason answers.
        bool DeviceWasRemoved() const noexcept { return m_DeviceRemoved; }

        // Which bindless implementation actually came up.
        Rhi::RootSignature::BindingMode Binding() const noexcept { return m_RootSignature.Mode(); }
        bool UsingDescriptorTable() const noexcept
        {
            return m_RootSignature.Mode() == Rhi::RootSignature::BindingMode::DescriptorTable;
        }
        u64 UploadRingCapacity() const noexcept { return m_UploadRing.Capacity(); }

    private:
        Rhi::RhiDevice*     m_Device = nullptr;         // borrowed
        Rhi::RhiSwapChain*  m_SwapChain = nullptr;      // borrowed

        Rhi::BindlessHeap     m_Bindless;
        Rhi::UploadRingBuffer m_UploadRing;
        Rhi::RootSignature    m_RootSignature;
        Rhi::PipelineState    m_PipelineState;
        Rhi::GpuBuffer        m_CubeVertices;

        u32 m_VertexSlot = Rhi::BindlessHeap::kInvalidSlot;
        InitStage m_LastStage = InitStage::Count;

        // ---- image self-check state -----------------------------------------
        bool CaptureBackBuffer(ID3D12GraphicsCommandList* commandList,
                               const f32 clearColor[4]) noexcept;
        bool ResolveCapture() noexcept;
        bool EnsureCaptureResources() noexcept;

        ID3D12Resource* m_CaptureBuffer = nullptr;      // READBACK heap
        u32             m_CapturePitch = 0;
        u32             m_CaptureWidth = 0;
        u32             m_CaptureHeight = 0;
        bool            m_CapturePending = false;
        bool            m_ImageCaptured = false;
        u8              m_ClearColorBytes[3] = { 0, 0, 0 };   // clear colour as RGBA8
        u32             m_CapturedPixels = 0;
        u32             m_NonClearPixels = 0;
        char            m_ImageCheckFailure[128] = {};

        // Fixed-buffer diagnostics: no allocation on a failure path.
        static constexpr u32 kDiagnosticCapacity = 512;
        char m_Diagnostic[kDiagnosticCapacity] = {};
        bool m_DeviceRemoved = false;

        // Creates the root signature and the PSO for one binding mode, using the
        // matching shader variant. On failure `stage` says which of the two calls
        // rejected the description.
        bool CreatePipeline(Rhi::RhiDevice& device,
                            Rhi::RhiSwapChain& swapChain,
                            Rhi::RootSignature::BindingMode mode,
                            InitStage& stage) noexcept;
    };
}
