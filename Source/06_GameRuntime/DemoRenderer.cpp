#include "06_GameRuntime/DemoRenderer.h"

#include "02_RHI/RhiDevice.h"
#include "02_RHI/RhiSwapChain.h"
#include "02_RHI/ShaderLibrary.h"
#include "06_GameRuntime/StartupTrace.h"

#if defined(_MSC_VER) && defined(_DEBUG)
#include <windows.h>
#include <d3d12sdklayers.h>
#endif

#include <cstring>

//
// DemoRenderer.cpp - pipeline creation and the per-frame draw of the cube.
//
// Cube geometry: six quads, each in its own colour, built once as a constexpr
// table and uploaded through GpuBuffer::UploadSync() (a blocking load-time
// copy). Nothing about the vertex data is described to the input assembler -
// the pipeline state has no input layout, and Cube.hlsl reads the bytes back by
// offset.
//

namespace VZ
{
    namespace
    {
        // 36 vertices, position + flat per-face colour, 24 bytes each.
        constexpr DemoRenderer::Vertex kCubeVertices[DemoRenderer::kVertexCount] =
        {
            {    1.0f,   -1.0f,   -1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,    1.0f,   -1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,    1.0f,    1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,   -1.0f,   -1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,    1.0f,    1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,   -1.0f,    1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {   -1.0f,   -1.0f,    1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,    1.0f,    1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,    1.0f,   -1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,   -1.0f,    1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,    1.0f,   -1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,   -1.0f,   -1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,    1.0f,   -1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {   -1.0f,    1.0f,    1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {    1.0f,    1.0f,    1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {   -1.0f,    1.0f,   -1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {    1.0f,    1.0f,    1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {    1.0f,    1.0f,   -1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {   -1.0f,   -1.0f,    1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {   -1.0f,   -1.0f,   -1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {    1.0f,   -1.0f,   -1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {   -1.0f,   -1.0f,    1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {    1.0f,   -1.0f,   -1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {    1.0f,   -1.0f,    1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {   -1.0f,   -1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {    1.0f,   -1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {    1.0f,    1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {   -1.0f,   -1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {    1.0f,    1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {   -1.0f,    1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {    1.0f,   -1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {   -1.0f,   -1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {   -1.0f,    1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {    1.0f,   -1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {   -1.0f,    1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {    1.0f,    1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
        };

        static_assert(sizeof(DemoRenderer::Vertex) == DemoRenderer::kVertexStride,
                      "Vertex struct must stay tightly packed at 24 bytes");

        // ---- winding guard (compile time) --------------------------------------
        // D3D12_CULL_MODE_BACK with FrontCounterClockwise = FALSE means: a triangle
        // is front-facing when its vertices run clockwise as seen by the viewer.
        // In this left-handed engine that is exactly "the right-hand-rule normal
        // (v1 - v0) x (v2 - v0) points away from the object". Every triangle of the
        // cube must satisfy it - otherwise the face is culled and the cube shows
        // its inside out, which is invisible in a header and obvious on screen.
        //
        // The check runs at compile time, so no build can produce a cube that the
        // rasterizer will cull backwards.
        constexpr bool CubeWindingFacesOutward() noexcept
        {
            for (u32 triangle = 0; triangle < (DemoRenderer::kVertexCount / 3u); ++triangle)
            {
                const DemoRenderer::Vertex& a = kCubeVertices[(triangle * 3u) + 0u];
                const DemoRenderer::Vertex& b = kCubeVertices[(triangle * 3u) + 1u];
                const DemoRenderer::Vertex& c = kCubeVertices[(triangle * 3u) + 2u];

                const f32 edge1[3] = { b.Position[0] - a.Position[0],
                                       b.Position[1] - a.Position[1],
                                       b.Position[2] - a.Position[2] };
                const f32 edge2[3] = { c.Position[0] - a.Position[0],
                                       c.Position[1] - a.Position[1],
                                       c.Position[2] - a.Position[2] };

                // Right-hand-rule normal.
                const f32 normal[3] = {
                    (edge1[1] * edge2[2]) - (edge1[2] * edge2[1]),
                    (edge1[2] * edge2[0]) - (edge1[0] * edge2[2]),
                    (edge1[0] * edge2[1]) - (edge1[1] * edge2[0])
                };

                // Degenerate triangles have no facing at all: they would vanish
                // under culling, so they are a mistake too.
                const f32 lengthSquared = (normal[0] * normal[0]) + (normal[1] * normal[1]) +
                                          (normal[2] * normal[2]);
                if (lengthSquared <= 0.0f) return false;

                // The cube is centred on the origin, so "outward" is the direction
                // of the triangle centroid.
                const f32 centroid[3] = { (a.Position[0] + b.Position[0] + c.Position[0]) / 3.0f,
                                          (a.Position[1] + b.Position[1] + c.Position[1]) / 3.0f,
                                          (a.Position[2] + b.Position[2] + c.Position[2]) / 3.0f };

                const f32 outward = (normal[0] * centroid[0]) + (normal[1] * centroid[1]) +
                                    (normal[2] * centroid[2]);
                if (outward <= 0.0f) return false;
            }
            return true;
        }

        static_assert(CubeWindingFacesOutward(),
                      "cube triangles must be wound clockwise as seen from outside "
                      "(right-hand-rule normal pointing away from the centre), or "
                      "D3D12_CULL_MODE_BACK will cull the visible faces");

        namespace
        {
            // Minimal append-only text building for the diagnostic line: the failure
            // path must not allocate and must not depend on <cstdio> formatting.
            char* AppendText(char* out, char* end, const char* text) noexcept
            {
                if (text == nullptr) return out;
                while ((*text != '\0') && (out < end)) *out++ = *text++;
                *out = '\0';
                return out;
            }

            char* AppendHex(char* out, char* end, unsigned long value) noexcept
            {
                const char digits[16] = { '0', '1', '2', '3', '4', '5', '6', '7',
                                          '8', '9', 'A', 'B', 'C', 'D', 'E', 'F' };

                if ((end - out) < 11) return out;          // "0x" + 8 digits + NUL

                *out++ = '0';
                *out++ = 'x';
                for (int shift = 28; shift >= 0; shift -= 4) *out++ = digits[(value >> shift) & 0xFu];
                *out = '\0';
                return out;
            }

        }

#if defined(_MSC_VER) && defined(_DEBUG)
        // Pulls the last few D3D12 debug-layer messages into the trace. Without it
        // a failed CreateGraphicsPipelineState is just E_INVALIDARG and the reason
        // ("shader model not supported", "root signature mismatch", ...) is lost.
        void DumpDebugLayerMessages(ID3D12Device* device) noexcept
        {
            if (device == nullptr) return;

            ID3D12InfoQueue* infoQueue = nullptr;
            if (FAILED(device->QueryInterface(IID_PPV_ARGS(&infoQueue))) || (infoQueue == nullptr))
            {
                VZ::StartupTrace::Write(L"  (no D3D12 info queue: debug layer not enabled)\n");
                return;
            }

            const UINT64 stored = infoQueue->GetNumStoredMessages();
            VZ::StartupTrace::Write(L"  D3D12 debug layer messages:\n");

            constexpr UINT64 kDumpLimit = 10;
            const UINT64 first = (stored > kDumpLimit) ? (stored - kDumpLimit) : 0ull;

            // Fixed buffer: messages are a few hundred bytes and the engine does not
            // allocate on startup diagnostics.
            alignas(16) static unsigned char messageBuffer[4096];

            for (UINT64 index = first; index < stored; ++index)
            {
                SIZE_T size = 0;
                if (FAILED(infoQueue->GetMessage(index, nullptr, &size)) || (size == 0)) continue;
                if (size > sizeof(messageBuffer)) size = sizeof(messageBuffer);

                auto* message = reinterpret_cast<D3D12_MESSAGE*>(messageBuffer);
                if (FAILED(infoQueue->GetMessage(index, message, &size))) continue;
                if (message->pDescription == nullptr) continue;

                VZ::StartupTrace::WriteAscii("    ");
                VZ::StartupTrace::WriteAscii(message->pDescription);
                VZ::StartupTrace::WriteAscii("\n");
            }

            infoQueue->Release();
        }
#endif
    }

    bool DemoRenderer::Initialize(Rhi::RhiDevice& device,
                                  Rhi::RhiSwapChain& swapChain,
                                  bool forceDescriptorTable) noexcept
    {
        Shutdown();

        if (!device.IsValid() || !swapChain.IsValid()) return false;

        // Every early return below records why, so the headless smoke run reports
        // 50 + stage instead of a single opaque 45.
        m_LastStage = InitStage::Shaders;
        VZ::StartupTrace::Write(L"  stage 50: embedded DXIL\n");
        if (!Rhi::ShaderLibrary::IsValid()) return false;      // dxc build step did not run

        m_Device = &device;
        m_SwapChain = &swapChain;

        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        // ---- bindless heap: the only descriptor heap the draw path touches ----
        m_LastStage = InitStage::BindlessHeap;
        VZ::StartupTrace::Write(L"  stage 51: bindless descriptor heap\n");
        if (!m_Bindless.Initialize(d3dDevice, 64, L"VectorZero Bindless Heap")) return false;

        // ---- root signature + pipeline state ---------------------------------
        // Which bindless implementation to try first: the device report decides,
        // and `--descriptor-table` forces the portable one so it can be tested on
        // hardware that supports both.
        const Rhi::DeviceCapabilities& caps = device.Capabilities();
        VZ::StartupTrace::Write(L"  device: shader model ");
        VZ::StartupTrace::WriteHex(L"", caps.ShaderModelMajor);
        VZ::StartupTrace::WriteHex(L"  minor=", caps.ShaderModelMinor);
        VZ::StartupTrace::WriteHex(L"  binding tier=", caps.ResourceBindingTier);

        using BindingMode = Rhi::RootSignature::BindingMode;

        const bool preferDirect = caps.DirectHeapIndexing && !forceDescriptorTable;
        if (forceDescriptorTable && caps.DirectHeapIndexing)
        {
            VZ::StartupTrace::Write(L"  bindless: direct heap indexing forced off (--descriptor-table)\n");
        }

        m_LastStage = InitStage::RootSignature;
        VZ::StartupTrace::Write(L"  stage 52: root signature\n");

        InitStage failedStage = InitStage::RootSignature;
        bool pipelineReady = CreatePipeline(device, swapChain,
                                           preferDirect ? BindingMode::DirectHeapIndexing
                                                        : BindingMode::DescriptorTable,
                                           failedStage);

        if (!pipelineReady && preferDirect && caps.DescriptorTable)
        {
            // The preferred path was rejected (old runtime, no tier 3, driver
            // quirk). Fall back instead of failing the launch: same cube, same
            // draw call, only the descriptor plumbing differs.
            VZ::StartupTrace::Write(L"  bindless: falling back to the descriptor table\n");
            failedStage = InitStage::RootSignature;
            pipelineReady = CreatePipeline(device, swapChain, BindingMode::DescriptorTable, failedStage);
        }

        if (!pipelineReady)
        {
            m_LastStage = failedStage;
            return false;
        }

        m_LastStage = InitStage::PipelineState;
        VZ::StartupTrace::Write(UsingDescriptorTable()
                                    ? L"  bindless: descriptor table (unbounded SRV array)\n"
                                    : L"  bindless: direct heap indexing (ResourceDescriptorHeap)\n");

        // ---- upload ring: per-frame matrices ---------------------------------
        m_LastStage = InitStage::UploadRing;
        VZ::StartupTrace::Write(L"  stage 54: upload ring\n");
        if (!m_UploadRing.Initialize(d3dDevice, 1ull * 1024ull * 1024ull, L"VectorZero Upload Ring")) return false;

        // ---- cube vertices: default heap, filled once -------------------------
        m_LastStage = InitStage::VertexBuffer;
        VZ::StartupTrace::Write(L"  stage 55: cube vertex buffer\n");
        // COMMON, not COPY_DEST: a buffer is created in COMMON regardless, and
        // UploadSync() transitions it to a shader-read state once the copy lands.
        if (!m_CubeVertices.Initialize(d3dDevice, kVertexBufferSize, D3D12_RESOURCE_STATE_COMMON, L"VectorZero Cube Vertices"))
        {
            return false;
        }
        m_LastStage = InitStage::VertexUpload;
        VZ::StartupTrace::Write(L"  stage 56: cube vertex upload (blocking copy)\n");
        if (!m_CubeVertices.UploadSync(d3dDevice,
                                       device.CommandQueue(),
                                       kCubeVertices,
                                       kVertexBufferSize,
                                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
        {
            VZ::StartupTrace::Write(L"  vertex upload failed at step ");
            VZ::StartupTrace::WriteHex(L"", static_cast<unsigned long>(m_CubeVertices.LastUploadStep()));
            VZ::StartupTrace::WriteHex(L"  detail=", static_cast<unsigned long>(m_CubeVertices.LastUploadResult()));
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            return false;
        }

        // ---- bindless slot for the vertex buffer ------------------------------
        m_LastStage = InitStage::Descriptor;
        VZ::StartupTrace::Write(L"  stage 57: bindless SRV for the vertex buffer\n");
        m_VertexSlot = m_Bindless.CreateRawBufferSrv(m_CubeVertices);
        if (!IsValid()) return false;

        m_LastStage = InitStage::Count;
        VZ::StartupTrace::Write(L"  pipeline ready\n");
        return true;
    }

    bool DemoRenderer::CreatePipeline(Rhi::RhiDevice& device,
                                      Rhi::RhiSwapChain& swapChain,
                                      Rhi::RootSignature::BindingMode mode,
                                      InitStage& stage) noexcept
    {
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        const bool useTable = (mode == Rhi::RootSignature::BindingMode::DescriptorTable);

        // ---- root signature ---------------------------------------------------
        stage = InitStage::RootSignature;
        if (!m_RootSignature.Initialize(d3dDevice, mode, kRootConstantCount, true,
                                        L"VectorZero Root Signature"))
        {
            VZ::StartupTrace::Write(useTable ? L"  root signature (descriptor table) refused\n"
                                             : L"  root signature (direct heap) refused\n");
            VZ::StartupTrace::WriteHex(L"  hresult=",
                                       static_cast<unsigned long>(m_RootSignature.LastResult()));
            if (m_RootSignature.LastErrorText()[0] != '\0')
            {
                // The serialiser's error blob: the validator's own words.
                VZ::StartupTrace::WriteAscii("  validator: ");
                VZ::StartupTrace::WriteAscii(m_RootSignature.LastErrorText());
                VZ::StartupTrace::WriteAscii("\n");

                char* out = m_Diagnostic;
                char* end = m_Diagnostic + kDiagnosticCapacity - 1;
                out = AppendText(out, end, "root signature (");
                out = AppendText(out, end, useTable ? "descriptor table" : "direct heap");
                out = AppendText(out, end, "): ");
                out = AppendText(out, end, m_RootSignature.LastErrorText());
            }
            return false;
        }

        // ---- pipeline state ---------------------------------------------------
        stage = InitStage::PipelineState;

        Rhi::PipelineDesc pipelineDesc;
        pipelineDesc.VertexShaderBytecode = useTable ? Rhi::ShaderLibrary::CubeTableVertexShader()
                                                     : Rhi::ShaderLibrary::CubeVertexShader();
        pipelineDesc.VertexShaderSize = useTable ? Rhi::ShaderLibrary::CubeTableVertexShaderSize()
                                                 : Rhi::ShaderLibrary::CubeVertexShaderSize();
        pipelineDesc.PixelShaderBytecode = useTable ? Rhi::ShaderLibrary::CubeTablePixelShader()
                                                    : Rhi::ShaderLibrary::CubePixelShader();
        pipelineDesc.PixelShaderSize = useTable ? Rhi::ShaderLibrary::CubeTablePixelShaderSize()
                                                : Rhi::ShaderLibrary::CubePixelShaderSize();
        pipelineDesc.RenderTargetFormat = swapChain.RenderTargetFormat();
        pipelineDesc.DepthStencilFormat = swapChain.DepthStencilFormat();
        // Back-face culling with the D3D12 default winding: front faces run
        // clockwise as seen from outside, which for this left-handed engine is the
        // same as "the right-hand-rule normal points outwards". The cube data is
        // checked at compile time below, so a winding mistake fails the build
        // instead of silently showing the inside of the cube.
        pipelineDesc.CullMode = D3D12_CULL_MODE_BACK;
        pipelineDesc.FrontCounterClockwise = false;
        pipelineDesc.DepthEnable = true;

        if (!m_PipelineState.Initialize(d3dDevice, m_RootSignature.Get(), pipelineDesc,
                                        L"VectorZero Cube PSO"))
        {
            VZ::StartupTrace::WriteHex(L"  CreateGraphicsPipelineState hresult=",
                                       static_cast<unsigned long>(m_PipelineState.LastResult()));
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            // Leave no half-configured state behind for the fallback attempt.
            m_PipelineState.Shutdown();
            m_RootSignature.Shutdown();
            return false;
        }

        return true;
    }

    void DemoRenderer::Shutdown() noexcept
    {
        if (m_Bindless.IsValid() && (m_VertexSlot != Rhi::BindlessHeap::kInvalidSlot))
        {
            m_Bindless.Release(m_VertexSlot);
        }
        m_VertexSlot = Rhi::BindlessHeap::kInvalidSlot;

        if (m_SwapChain != nullptr) m_SwapChain->WaitForGpu();

        if (m_CaptureBuffer != nullptr)
        {
            m_CaptureBuffer->Release();
            m_CaptureBuffer = nullptr;
        }
        m_CaptureWidth = 0;
        m_CaptureHeight = 0;
        m_CapturePitch = 0;
        m_ImageCaptured = false;

        m_CubeVertices.Shutdown();
        m_PipelineState.Shutdown();
        m_RootSignature.Shutdown();
        m_UploadRing.Shutdown();
        m_Bindless.Shutdown();

        m_Device = nullptr;
        m_SwapChain = nullptr;
    }

    bool DemoRenderer::EnsureCaptureResources() noexcept
    {
        const u32 width = m_SwapChain->Width();
        const u32 height = m_SwapChain->Height();
        if ((width == 0u) || (height == 0u)) return false;

        if ((m_CaptureBuffer != nullptr) && (m_CaptureWidth == width) && (m_CaptureHeight == height))
        {
            return true;
        }

        if (m_CaptureBuffer != nullptr)
        {
            m_CaptureBuffer->Release();
            m_CaptureBuffer = nullptr;
        }

        // Rows of a texture copy must start on D3D12_TEXTURE_DATA_PITCH_ALIGNMENT.
        constexpr u32 kPitchAlignment = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        const u32 rowBytes = width * 4u;
        m_CapturePitch = (rowBytes + (kPitchAlignment - 1u)) & ~(kPitchAlignment - 1u);

        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_READBACK;
        heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        heap.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        heap.CreationNodeMask = 1;
        heap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = static_cast<u64>(m_CapturePitch) * static_cast<u64>(height);
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

        if (FAILED(m_Device->Device()->CreateCommittedResource(&heap,
                                                              D3D12_HEAP_FLAG_NONE,
                                                              &desc,
                                                              D3D12_RESOURCE_STATE_COPY_DEST,
                                                              nullptr,
                                                              IID_PPV_ARGS(&m_CaptureBuffer))))
        {
            m_CaptureBuffer = nullptr;
            return false;
        }

        m_CaptureWidth = width;
        m_CaptureHeight = height;
        return true;
    }

    bool DemoRenderer::CaptureBackBuffer(ID3D12GraphicsCommandList* commandList,
                                         const f32 clearColor[4]) noexcept
    {
        if ((commandList == nullptr) || (m_SwapChain == nullptr)) return false;

        // Remember what the frame started as, in the same 8-bit encoding the swap
        // chain uses (R8G8B8A8_UNORM): a pixel equal to it was never written.
        for (u32 channel = 0; channel < 3u; ++channel)
        {
            f32 value = clearColor[channel];
            if (value < 0.0f) value = 0.0f;
            if (value > 1.0f) value = 1.0f;
            m_ClearColorBytes[channel] = static_cast<u8>((value * 255.0f) + 0.5f);
        }
        if (!EnsureCaptureResources()) return false;

        ID3D12Resource* backBuffer = m_SwapChain->CurrentBackBuffer();
        if (backBuffer == nullptr) return false;

        D3D12_RESOURCE_BARRIER toCopy{};
        toCopy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        toCopy.Transition.pResource = backBuffer;
        toCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        toCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        toCopy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        commandList->ResourceBarrier(1, &toCopy);

        D3D12_TEXTURE_COPY_LOCATION destination{};
        destination.pResource = m_CaptureBuffer;
        destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        destination.PlacedFootprint.Offset = 0;
        destination.PlacedFootprint.Footprint.Format = m_SwapChain->RenderTargetFormat();
        destination.PlacedFootprint.Footprint.Width = m_CaptureWidth;
        destination.PlacedFootprint.Footprint.Height = m_CaptureHeight;
        destination.PlacedFootprint.Footprint.Depth = 1;
        destination.PlacedFootprint.Footprint.RowPitch = m_CapturePitch;

        D3D12_TEXTURE_COPY_LOCATION source{};
        source.pResource = backBuffer;
        source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        source.SubresourceIndex = 0;

        commandList->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);

        D3D12_RESOURCE_BARRIER toRenderTarget = toCopy;
        toRenderTarget.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        toRenderTarget.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
        commandList->ResourceBarrier(1, &toRenderTarget);

        return true;
    }

    bool DemoRenderer::ResolveCapture() noexcept
    {
        m_CapturePending = false;
        m_ImageCaptured = false;

        if (m_CaptureBuffer == nullptr) return false;

        void* mapped = nullptr;
        const D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(m_CaptureBuffer->GetDesc().Width) };
        if (FAILED(m_CaptureBuffer->Map(0, &readRange, &mapped)) || (mapped == nullptr))
        {
            return false;
        }

        // Anything that differs from the clear colour was written by the draw.
        const auto* pixels = static_cast<const u8*>(mapped);
        u32 nonClear = 0;
        for (u32 y = 0; y < m_CaptureHeight; ++y)
        {
            const u8* row = pixels + (static_cast<usize>(y) * m_CapturePitch);
            for (u32 x = 0; x < m_CaptureWidth; ++x)
            {
                const u8* pixel = row + (static_cast<usize>(x) * 4u);
                if (pixel[0] != m_ClearColorBytes[0] || pixel[1] != m_ClearColorBytes[1] ||
                    pixel[2] != m_ClearColorBytes[2])
                {
                    ++nonClear;
                }
            }
        }

        m_CaptureBuffer->Unmap(0, nullptr);

        m_CapturedPixels = m_CaptureWidth * m_CaptureHeight;
        m_NonClearPixels = nonClear;
        m_ImageCaptured = true;
        return true;
    }

    bool DemoRenderer::RenderFrame(const f32 clearColor[4],
                                   const FrameMatrices& matrices,
                                   bool captureImage) noexcept
    {
        if (!IsValid() || (m_SwapChain == nullptr)) return false;

        m_Diagnostic[0] = '\0';

        // Recycle the oldest ring segment (its frame is done) before writing.
        m_UploadRing.BeginFrame(m_SwapChain->CompletedFenceValue());

        VZ::StartupTrace::Write(L"  frame: begin\n");
        ID3D12GraphicsCommandList* commandList = m_SwapChain->BeginFrame(clearColor);
        if (commandList == nullptr)
        {
            // Not a present failure: no frame was started at all, so say so instead
            // of letting the caller blame Present (exit 43).
            char* out = m_Diagnostic;
            char* end = m_Diagnostic + kDiagnosticCapacity - 1;
            m_Diagnostic[0] = '\0';
            out = AppendText(out, end, "BeginFrame returned no command list "
                                       "(already recording, or the swap chain is invalid)");
            (void)out;
            VZ::StartupTrace::WriteAscii("  BeginFrame returned nullptr\n");
            return false;
        }

        // Matrices go into GPU-visible memory: the GPU reads them at execution
        // time, so a stack copy would be a use-after-free.
        const Rhi::UploadRingBuffer::Allocation constants =
            m_UploadRing.Allocate(sizeof(FrameMatrices), Rhi::UploadRingBuffer::kDefaultAlignment);

        if (!constants.IsValid())
        {
            (void)m_SwapChain->EndFrame();      // still present the cleared frame
            return false;
        }
        std::memcpy(constants.Cpu, &matrices, sizeof(FrameMatrices));

        m_Bindless.Bind(commandList);           // SetDescriptorHeaps: makes the heap current

        // Order matters: every root argument belongs to the root signature that is
        // current when it is set. Binding the table before SetGraphicsRootSignature
        // leaves parameter 2 undefined for the signature that is actually drawn
        // with - the GPU then reads an unset table and the process dies in Present.
        commandList->SetGraphicsRootSignature(m_RootSignature.Get());
        commandList->SetPipelineState(m_PipelineState.Get());

        // Direct heap indexing reads the heap implicitly; the descriptor-table
        // variant needs the table bound explicitly, and it spans the whole heap so
        // the same slot number addresses the same descriptor in both modes.
        if (UsingDescriptorTable())
        {
            commandList->SetGraphicsRootDescriptorTable(kDescriptorTableRootParameter,
                                                        m_Bindless.TableStart());
        }

        commandList->SetGraphicsRootConstantBufferView(1, constants.Gpu);

        DrawConstants draw{};
        draw.VertexHeapSlot = m_VertexSlot;
        commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);

        // Vertex pulling: the IA only needs a topology, no buffers.
        commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        commandList->DrawInstanced(kVertexCount, 1, 0, 0);

        // The copy has to be recorded before Close, and the back buffer is still in
        // RENDER_TARGET state here, so the capture flips it to COPY_SOURCE and back.
        m_CapturePending = false;
        m_ImageCaptured = false;
        m_ImageCheckFailure[0] = '\0';
        if (captureImage) m_CapturePending = CaptureBackBuffer(commandList, clearColor);

        VZ::StartupTrace::Write(L"  frame: draw recorded, presenting\n");
        const bool presented = m_SwapChain->EndFrame();

        if (!presented)
        {
            // Name the call, its HRESULT and whether the GPU is gone: that is the
            // whole difference between "we passed a bad argument" and "the driver
            // reset the device".
            using Stage = Rhi::RhiSwapChain::FrameStage;
            const Stage stage = m_SwapChain->LastFrameStage();
            const char* stageText = "unknown";
            if (stage == Stage::Close) stageText = "ID3D12GraphicsCommandList::Close";
            if (stage == Stage::Present) stageText = "IDXGISwapChain::Present";
            if (stage == Stage::Signal) stageText = "ID3D12CommandQueue::Signal";

            char* out = m_Diagnostic;
            char* end = m_Diagnostic + kDiagnosticCapacity - 1;
            m_Diagnostic[0] = '\0';
            out = AppendText(out, end, "frame failed at ");
            out = AppendText(out, end, stageText);
            out = AppendText(out, end, ", hresult=");
            out = AppendHex(out, end, static_cast<unsigned long>(m_SwapChain->LastFrameResult()));

            const long removedReason = m_SwapChain->DeviceRemovedReason();
            if (removedReason != 0)
            {
                out = AppendText(out, end, ", device removed reason=");
                out = AppendHex(out, end, static_cast<unsigned long>(removedReason));
                m_DeviceRemoved = true;
            }
            if (m_SwapChain->PresentFellBack())
            {
                out = AppendText(out, end, " (preferred present mode was refused)");
            }
            (void)out;

            VZ::StartupTrace::WriteAscii("  frame FAILED: ");
            VZ::StartupTrace::WriteAscii(m_Diagnostic);
            VZ::StartupTrace::WriteAscii("\n");
#if defined(_MSC_VER) && defined(_DEBUG)
            if (m_Device != nullptr) DumpDebugLayerMessages(m_Device->Device());
#endif
        }
        else
        {
            VZ::StartupTrace::Write(L"  frame: presented\n");
            if (m_SwapChain->PresentFellBack())
            {
                VZ::StartupTrace::Write(L"  present: preferred mode refused by the driver, "
                                        L"using a working one instead\n");
            }
        }

        m_UploadRing.EndFrame(m_SwapChain->LastSignalledFenceValue());

        if (m_CapturePending)
        {
            // The GPU has to finish the copy before the readback buffer is mapped.
            m_SwapChain->WaitForGpu();
            (void)ResolveCapture();
        }

        return presented;
    }
}
