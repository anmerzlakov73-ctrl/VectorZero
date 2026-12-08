#include "03_Renderer/SceneRenderer.h"

#include <cstring>

#include "02_RHI/DxilInfo.h"

#include "02_RHI/RhiDevice.h"
#include "02_RHI/RhiSwapChain.h"
#include "01_Core/Diagnostics/StartupTrace.h"

#if defined(_MSC_VER) && defined(_DEBUG)
#include <windows.h>
#include <d3d12sdklayers.h>
#endif

//
// SceneRenderer.cpp - pipeline creation and the GPU-driven frame.
//
// Geometry: a unit cube, six quads in six flat colours, built once as a constexpr
// table and uploaded through GpuBuffer::UploadSync(). Every one of the 10 000
// objects is this same cube, scaled and tinted per instance by the vertex shader -
// which is why a whole scene costs 864 bytes of vertex data.
//

namespace VZ
{
    namespace
    {
        // Unsigned decimal into the startup trace, without <cstdio>.
        void WriteDecimal(u64 value) noexcept
        {
            char digits[21] = {};
            u32 count = 0;
            do
            {
                digits[count] = static_cast<char>('0' + (value % 10u));
                ++count;
                value /= 10u;
            }
            while ((value != 0u) && (count < 20u));

            char text[21] = {};
            u32 length = 0;
            while (count > 0u)
            {
                --count;
                text[length] = digits[count];
                ++length;
            }
            text[length] = '\0';
            VZ::StartupTrace::WriteAscii(text);
        }

        // Unsigned decimal into a diagnostic buffer.
        char* AppendNumber(char* out, char* end, u64 value) noexcept
        {
            char digits[21] = {};
            u32 count = 0;
            do
            {
                digits[count] = static_cast<char>('0' + (value % 10u));
                ++count;
                value /= 10u;
            }
            while ((value != 0u) && (count < 20u));

            while ((count > 0u) && (out < end))
            {
                --count;
                *out++ = digits[count];
            }
            *out = '\0';
            return out;
        }

        // 36 vertices, position + flat per-face colour, 24 bytes each.
        constexpr SceneRenderer::Vertex kCubeVertices[SceneRenderer::kVertexCount] =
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

        static_assert(sizeof(SceneRenderer::Vertex) == SceneRenderer::kVertexStride,
                      "Vertex struct must stay tightly packed at 24 bytes");

        // ---- winding guard (compile time) --------------------------------------
        // D3D12_CULL_MODE_BACK with FrontCounterClockwise = FALSE means: a triangle
        // is front-facing when its vertices run clockwise as seen by the viewer.
        // In this left-handed engine that is exactly "the right-hand-rule normal
        // (v1 - v0) x (v2 - v0) points away from the object". The check runs at
        // compile time, so no build can produce a cube the rasterizer draws inside
        // out - which is invisible in a header and obvious on screen.
        constexpr bool CubeWindingFacesOutward() noexcept
        {
            for (u32 triangle = 0; triangle < (SceneRenderer::kVertexCount / 3u); ++triangle)
            {
                const SceneRenderer::Vertex& a = kCubeVertices[(triangle * 3u) + 0u];
                const SceneRenderer::Vertex& b = kCubeVertices[(triangle * 3u) + 1u];
                const SceneRenderer::Vertex& c = kCubeVertices[(triangle * 3u) + 2u];

                const f32 edge1[3] = { b.Position[0] - a.Position[0],
                                       b.Position[1] - a.Position[1],
                                       b.Position[2] - a.Position[2] };
                const f32 edge2[3] = { c.Position[0] - a.Position[0],
                                       c.Position[1] - a.Position[1],
                                       c.Position[2] - a.Position[2] };

                const f32 normal[3] = {
                    (edge1[1] * edge2[2]) - (edge1[2] * edge2[1]),
                    (edge1[2] * edge2[0]) - (edge1[0] * edge2[2]),
                    (edge1[0] * edge2[1]) - (edge1[1] * edge2[0])
                };

                const f32 lengthSquared = (normal[0] * normal[0]) + (normal[1] * normal[1]) +
                                          (normal[2] * normal[2]);
                if (lengthSquared <= 0.0f) return false;      // degenerate triangle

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

                if ((end - out) < 11) return out;

                *out++ = '0';
                *out++ = 'x';
                for (int shift = 28; shift >= 0; shift -= 4) *out++ = digits[(value >> shift) & 0xFu];
                *out = '\0';
                return out;
            }
        }

#if defined(_MSC_VER) && defined(_DEBUG)
        // Pulls the last D3D12 debug-layer messages into the trace. A failed
        // CreateGraphicsPipelineState is otherwise just E_INVALIDARG, with the
        // reason ("shader model not supported", "root signature mismatch") lost.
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

    bool SceneRenderer::WriteDiagnostic(const char* prefix, const char* detail) noexcept
    {
        char* out = m_Diagnostic;
        char* end = m_Diagnostic + kDiagnosticCapacity - 1;
        m_Diagnostic[0] = '\0';
        out = AppendText(out, end, prefix);
        if (detail != nullptr) out = AppendText(out, end, detail);
        (void)out;
        return false;
    }

    bool SceneRenderer::Initialize(Rhi::RhiDevice& device,
                                   Rhi::RhiSwapChain& swapChain,
                                   bool forceDescriptorTable) noexcept
    {
        Shutdown();

        if (!device.IsValid() || !swapChain.IsValid()) return false;

        m_Device = &device;
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        // ---- cooked shaders ---------------------------------------------------
        m_LastStage = InitStage::Shaders;
        VZ::StartupTrace::Write(L"  stage 50: cooked DXIL blobs\n");
        if (!m_Shaders.LoadFromDefaultLocations())
        {
            WriteDiagnostic("cooked shaders: ", m_Shaders.FailureReason());
            VZ::StartupTrace::WriteAscii("  shaders: ");
            VZ::StartupTrace::WriteAscii(m_Shaders.FailureReason());
            VZ::StartupTrace::WriteAscii("\n");
            return false;
        }

        VZ::StartupTrace::Write(L"  shaders: ");
        VZ::StartupTrace::Write(m_Shaders.Directory());
        VZ::StartupTrace::Write(L"\n");

        // Every blob announces its own shader model. This is the line that turns
        // "CreateComputePipelineState refused CullArgs.cs" into "the blob is
        // cs_6_6 and the device is cs_6_5" without a debugger.
        for (u32 id = 0; id < static_cast<u32>(ShaderCache::Id::Count); ++id)
        {
            const ShaderCache::Id shaderId = static_cast<ShaderCache::Id>(id);
            const DxilBlobInfo info = DescribeDxilBlob(m_Shaders.Bytecode(shaderId),
                                                       m_Shaders.Size(shaderId));
            const wchar_t* const name = ShaderCache::FileName(shaderId);

            VZ::StartupTrace::Write(L"  blob ");
            VZ::StartupTrace::Write((name != nullptr) ? name : L"?");
            VZ::StartupTrace::Write(L": ");

            if (!info.Valid)
            {
                VZ::StartupTrace::WriteAscii("unreadable, ");
                VZ::StartupTrace::WriteAscii((info.Problem != nullptr) ? info.Problem : "unknown");
                VZ::StartupTrace::Write(L"\n");
                continue;
            }

            char profile[16] = {};
            VZ::StartupTrace::WriteAscii(WriteDxilProfile(info, profile, 16));
            VZ::StartupTrace::Write(L", ");
            WriteDecimal(info.SizeBytes);
            VZ::StartupTrace::Write(L" bytes\n");
        }

        // ---- bindless heap ----------------------------------------------------
        m_LastStage = InitStage::BindlessHeap;
        VZ::StartupTrace::Write(L"  stage 51: bindless descriptor heap\n");
        if (!m_Bindless.Initialize(d3dDevice, 64, L"VectorZero Bindless Heap")) return false;

        // ---- unit cube vertices ----------------------------------------------
        m_LastStage = InitStage::VertexBuffer;
        VZ::StartupTrace::Write(L"  stage 55: unit cube vertex buffer\n");
        if (!m_CubeVertices.Initialize(d3dDevice, kVertexBufferSize, D3D12_RESOURCE_STATE_COMMON,
                                       L"VectorZero Cube Vertices"))
        {
            return false;
        }

        m_LastStage = InitStage::VertexUpload;
        VZ::StartupTrace::Write(L"  stage 56: cube vertex upload (blocking copy)\n");
        if (!m_CubeVertices.UploadSync(d3dDevice, device.CommandQueue(), kCubeVertices,
                                       kVertexBufferSize, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
        {
            VZ::StartupTrace::Write(L"  vertex upload failed at step ");
            VZ::StartupTrace::WriteHex(L"", static_cast<unsigned long>(m_CubeVertices.LastUploadStep()));
            VZ::StartupTrace::WriteHex(L"  detail=", static_cast<unsigned long>(m_CubeVertices.LastUploadResult()));
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            return WriteDiagnostic("cube vertex upload failed at step ", nullptr);
        }

        // ---- upload ring ------------------------------------------------------
        m_LastStage = InitStage::UploadRing;
        VZ::StartupTrace::Write(L"  stage 54: upload ring\n");
        // 8 MiB: one frame writes up to 20 000 * 32 B of camera-relative objects
        // plus the matrices, and three frames can be in flight.
        if (!m_UploadRing.Initialize(d3dDevice, 8ull * 1024ull * 1024ull, L"VectorZero Upload Ring")) return false;

        // One frame writes the constants and the whole object array (the streaming
        // world's live entities) into its own window of the ring. If a window cannot hold that, every frame after the
        // first few would fail - which is exactly how the previous head/tail ring
        // died a second into a run (it filled up and never wrapped). Say it at
        // startup instead, with both numbers.
        {
            const u64 frameBytes = FrameObjectBufferBytes() + (4ull * 1024ull);
            if (m_UploadRing.FrameWindowBytes() < frameBytes)
            {
                return FailIndirect(device, "upload ring window is too small for one frame "
                                           "(capacity / kFramesInFlight must exceed the object array)");
            }
            VZ::StartupTrace::Write(L"  upload ring: ");
            WriteDecimal(m_UploadRing.FrameWindowBytes());
            VZ::StartupTrace::Write(L" bytes per frame, frame needs ");
            WriteDecimal(frameBytes);
            VZ::StartupTrace::Write(L"\n");
        }

        // ---- mesh pipeline (with the portable fallback) ----------------------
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

        InitStage failedStage = InitStage::RootSignature;
        bool pipelineReady = CreateMeshPipeline(device, swapChain,
                                                preferDirect ? BindingMode::DirectHeapIndexing
                                                             : BindingMode::DescriptorTable,
                                                failedStage);

        if (!pipelineReady && preferDirect && caps.DescriptorTable)
        {
            // The preferred path was rejected (old runtime, no tier 3, driver
            // quirk). Fall back instead of failing the launch: same draw, only the
            // descriptor plumbing differs.
            VZ::StartupTrace::Write(L"  bindless: falling back to the descriptor table\n");
            failedStage = InitStage::RootSignature;
            pipelineReady = CreateMeshPipeline(device, swapChain, BindingMode::DescriptorTable, failedStage);
        }

        if (!pipelineReady)
        {
            m_LastStage = failedStage;
            return false;
        }

        VZ::StartupTrace::Write(UsingDescriptorTable()
                                    ? L"  bindless: descriptor table (unbounded SRV array)\n"
                                    : L"  bindless: direct heap indexing (ResourceDescriptorHeap)\n");

        // ---- bindless slots ---------------------------------------------------
        // The cube and the object array get their descriptors here. The visible
        // list cannot: the buffer does not exist until stage 60, so its descriptor
        // is created together with the buffer (CreateIndirectResources).
        m_LastStage = InitStage::Descriptor;
        VZ::StartupTrace::Write(L"  stage 57: bindless SRVs (cube, object array)\n");
        m_VertexSlot = m_Bindless.CreateRawBufferSrv(m_CubeVertices);
        if (m_VertexSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            return WriteDiagnostic("bindless SRV for the cube failed (heap full)", nullptr);
        }

        // The object array lives in the upload ring and moves every frame, so its
        // slot is created empty here and re-pointed in RecordFrame().
        m_ObjectSlot = m_Bindless.CreateRawBufferSrv(m_UploadRing.Resource(), 0, FrameObjectBufferBytes());
        if (m_ObjectSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            return WriteDiagnostic("bindless SRV for the object array failed", nullptr);
        }

        // ---- the scene --------------------------------------------------------
        // Generated after the GPU objects exist: a failure here cannot leave a
        // half-built pipeline behind.
        m_LastStage = InitStage::Scene;
        VZ::StartupTrace::Write(L"  stage 58: generating 10 000 objects over 10 x 10 km\n");
        m_Scene.Generate();

        // ---- culling ----------------------------------------------------------
        if (!CreateCullPipeline(device, failedStage))
        {
            m_LastStage = failedStage;
            return false;
        }

        if (!CreateIndirectResources(device, failedStage))
        {
            m_LastStage = failedStage;
            return false;
        }

        m_LastStage = InitStage::Count;
        VZ::StartupTrace::Write(L"  pipeline ready: 10 000 objects, 1 indirect draw\n");
        return true;
    }

    bool SceneRenderer::CreateMeshPipeline(Rhi::RhiDevice& device,
                                           Rhi::RhiSwapChain& swapChain,
                                           Rhi::RootSignature::BindingMode mode,
                                           InitStage& stage) noexcept
    {
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        const bool useTable = (mode == Rhi::RootSignature::BindingMode::DescriptorTable);

        // ---- root signature ---------------------------------------------------
        stage = InitStage::RootSignature;
        VZ::StartupTrace::Write(L"  stage 52: mesh root signature\n");
        if (!m_RootSignature.Initialize(d3dDevice, mode, kRootConstantCount, true, L"VectorZero Root Signature"))
        {
            VZ::StartupTrace::Write(useTable ? L"  root signature (descriptor table) refused\n"
                                             : L"  root signature (direct heap) refused\n");
            VZ::StartupTrace::WriteHex(L"  hresult=", static_cast<unsigned long>(m_RootSignature.LastResult()));
            if (m_RootSignature.LastErrorText()[0] != '\0')
            {
                VZ::StartupTrace::WriteAscii("  validator: ");
                VZ::StartupTrace::WriteAscii(m_RootSignature.LastErrorText());
                VZ::StartupTrace::WriteAscii("\n");

                char detail[kDiagnosticCapacity] = {};
                char* out = detail;
                char* end = detail + kDiagnosticCapacity - 1;
                out = AppendText(out, end, "root signature (");
                out = AppendText(out, end, useTable ? "descriptor table" : "direct heap");
                out = AppendText(out, end, "): ");
                out = AppendText(out, end, m_RootSignature.LastErrorText());
                (void)out;
                WriteDiagnostic("", detail);
            }
            return false;
        }

        // ---- pipeline state ---------------------------------------------------
        stage = InitStage::PipelineState;
        VZ::StartupTrace::Write(L"  stage 53: mesh pipeline state\n");

        Rhi::PipelineDesc pipelineDesc;
        pipelineDesc.VertexShaderBytecode = m_Shaders.Bytecode(useTable ? ShaderCache::Id::MeshTableVS
                                                                       : ShaderCache::Id::MeshVS);
        pipelineDesc.VertexShaderSize = m_Shaders.Size(useTable ? ShaderCache::Id::MeshTableVS
                                                               : ShaderCache::Id::MeshVS);
        pipelineDesc.PixelShaderBytecode = m_Shaders.Bytecode(useTable ? ShaderCache::Id::MeshTablePS
                                                                      : ShaderCache::Id::MeshPS);
        pipelineDesc.PixelShaderSize = m_Shaders.Size(useTable ? ShaderCache::Id::MeshTablePS
                                                              : ShaderCache::Id::MeshPS);
        pipelineDesc.RenderTargetFormat = swapChain.RenderTargetFormat();
        pipelineDesc.DepthStencilFormat = swapChain.DepthStencilFormat();
        // Back-face culling with the D3D12 default winding (see the static_assert
        // above): the geometry is proven to face outwards at compile time.
        pipelineDesc.CullMode = D3D12_CULL_MODE_BACK;
        pipelineDesc.FrontCounterClockwise = false;
        pipelineDesc.DepthEnable = true;

        if (!m_PipelineState.Initialize(d3dDevice, m_RootSignature.Get(), pipelineDesc,
                                        useTable ? L"VectorZero Mesh PSO (table)" : L"VectorZero Mesh PSO"))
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

    bool SceneRenderer::CreateCullPipeline(Rhi::RhiDevice& device, InitStage& stage) noexcept
    {
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        VZ::StartupTrace::Write(L"  stage 59: culling root signature + compute pipeline states\n");
        stage = InitStage::CullPipeline;

        if (!m_CullPipeline.Initialize(d3dDevice,
                                       m_Shaders.Bytecode(ShaderCache::Id::CullCS),
                                       m_Shaders.Size(ShaderCache::Id::CullCS),
                                       m_Shaders.Bytecode(ShaderCache::Id::CullArgumentsCS),
                                       m_Shaders.Size(ShaderCache::Id::CullArgumentsCS),
                                       L"VectorZero Cull Pipeline"))
        {
            stage = InitStage::CullPipeline;

            VZ::StartupTrace::WriteHex(L"  culling hresult=",
                                       static_cast<unsigned long>(m_CullPipeline.LastResult()));
            if (m_CullPipeline.LastErrorText()[0] != '\0')
            {
                VZ::StartupTrace::WriteAscii("  culling: ");
                VZ::StartupTrace::WriteAscii(m_CullPipeline.LastErrorText());
                VZ::StartupTrace::WriteAscii("\n");
                WriteDiagnostic("culling pipeline: ", m_CullPipeline.LastErrorText());
            }
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            return false;
        }

        return true;
    }

    bool SceneRenderer::CreateIndirectResources(Rhi::RhiDevice& device, InitStage& stage) noexcept
    {
        ID3D12Device* d3dDevice = device.Device();
        if (d3dDevice == nullptr) return false;

        stage = InitStage::CullBuffers;
        VZ::StartupTrace::Write(L"  stage 60: visible list, counter, draw arguments\n");

        // All three live in COMMON until the first frame establishes their states.
        // Nothing is uploaded: the visible list's contents are never read before the
        // culling pass writes them, the draw arguments are rewritten every frame, and
        // the single value that must start at zero - the append index - is cleared on
        // the GPU in the first frame (ClearIndirectData). A CPU-side copy at startup
        // would mean a staging buffer, a second command list and a fence for eight
        // bytes, which is exactly the kind of fragile startup plumbing this engine
        // keeps trying to lose.
        if (!m_VisibleList.Initialize(d3dDevice, kVisibleBufferBytes, D3D12_RESOURCE_STATE_COMMON,
                                      L"VectorZero Visible List", true /* written as a UAV */))
        {
            return FailIndirect(device, "visible index buffer creation failed");
        }

        // The vertex shader reads the compacted list through this slot.
        m_VisibleSlot = m_Bindless.CreateRawBufferSrv(m_VisibleList);
        if (m_VisibleSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            return FailIndirect(device, "bindless SRV for the visible list failed");
        }

        if (!m_Counter.Initialize(d3dDevice, kCounterBytes, D3D12_RESOURCE_STATE_COMMON,
                                  L"VectorZero Cull Counter", true /* UAV: atomic append + clear */))
        {
            return FailIndirect(device, "cull counter creation failed");
        }

        m_CounterUavSlot = m_Bindless.CreateRawBufferUav(m_Counter);
        if (m_CounterUavSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            return FailIndirect(device, "bindless UAV for the cull counter failed");
        }

        if (!m_Arguments.Initialize(d3dDevice, kArgumentBytes, D3D12_RESOURCE_STATE_COMMON,
                                   L"VectorZero Draw Arguments", true /* UAV: filled on the GPU */))
        {
            return FailIndirect(device, "indirect argument buffer creation failed");
        }

        // A DRAW command signature: one argument, D3D12_DRAW_ARGUMENTS (16 bytes).
        D3D12_INDIRECT_ARGUMENT_DESC argumentDesc{};
        argumentDesc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;

        D3D12_COMMAND_SIGNATURE_DESC signatureDesc{};
        signatureDesc.ByteStride = static_cast<UINT>(kArgumentBytes);
        signatureDesc.NumArgumentDescs = 1;
        signatureDesc.pArgumentDescs = &argumentDesc;
        signatureDesc.NodeMask = 0;

        if (FAILED(d3dDevice->CreateCommandSignature(&signatureDesc, nullptr,
                                                     IID_PPV_ARGS(&m_CommandSignature))) ||
            (m_CommandSignature == nullptr))
        {
            m_CommandSignature = nullptr;
            return FailIndirect(device, "CreateCommandSignature(DRAW) failed");
        }
        (void)m_CommandSignature->SetName(L"VectorZero Draw Signature");

        // Telemetry readback: the counter of the last frame, copied on request.
        D3D12_HEAP_PROPERTIES readbackHeap{};
        readbackHeap.Type = D3D12_HEAP_TYPE_READBACK;
        readbackHeap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        readbackHeap.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        readbackHeap.CreationNodeMask = 1;
        readbackHeap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC readbackDesc{};
        readbackDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        readbackDesc.Width = kCounterBytes;
        readbackDesc.Height = 1;
        readbackDesc.DepthOrArraySize = 1;
        readbackDesc.MipLevels = 1;
        readbackDesc.Format = DXGI_FORMAT_UNKNOWN;
        readbackDesc.SampleDesc.Count = 1;
        readbackDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

        if (FAILED(d3dDevice->CreateCommittedResource(&readbackHeap, D3D12_HEAP_FLAG_NONE, &readbackDesc,
                                                      D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                      IID_PPV_ARGS(&m_StatsBuffer))) ||
            (m_StatsBuffer == nullptr))
        {
            m_StatsBuffer = nullptr;
            return FailIndirect(device, "telemetry readback buffer creation failed");
        }

        return true;
    }

    void SceneRenderer::Shutdown() noexcept
    {
        if (m_StatsBuffer != nullptr)
        {
            m_StatsBuffer->Release();
            m_StatsBuffer = nullptr;
        }
        if (m_CommandSignature != nullptr)
        {
            m_CommandSignature->Release();
            m_CommandSignature = nullptr;
        }
        m_Arguments.Shutdown();
        m_Counter.Shutdown();
        m_VisibleList.Shutdown();
        m_CubeVertices.Shutdown();

        m_CullPipeline.Shutdown();
        m_PipelineState.Shutdown();
        m_RootSignature.Shutdown();
        m_UploadRing.Shutdown();

        if (m_Bindless.IsValid())
        {
            m_Bindless.Release(m_ObjectSlot);
            m_Bindless.Release(m_CounterUavSlot);
            m_Bindless.Release(m_VisibleSlot);
            m_Bindless.Release(m_VertexSlot);
        }
        m_CounterUavSlot = Rhi::BindlessHeap::kInvalidSlot;
        m_IndirectReady = false;
        m_ObjectSlot = Rhi::BindlessHeap::kInvalidSlot;
        m_VisibleSlot = Rhi::BindlessHeap::kInvalidSlot;
        m_VertexSlot = Rhi::BindlessHeap::kInvalidSlot;

        m_Bindless.Shutdown();
        m_Shaders.Shutdown();

        m_StatsAvailable = false;
        m_StatsRequested = false;
        m_VisibleCount = 0;
        m_LastStage = InitStage::Count;
        m_Diagnostic[0] = '\0';
        m_Device = nullptr;
    }

    // Failure path for the indirect-resource creation: the D3D12 debug layer
    // usually knows exactly what was refused, and "creation failed" never explained
    // anything.
    bool SceneRenderer::FailIndirect(Rhi::RhiDevice& device, const char* message) noexcept
    {
#if defined(_MSC_VER) && defined(_DEBUG)
        DumpDebugLayerMessages(device.Device());
#else
        (void)device;
#endif
        return WriteDiagnostic(message, nullptr);
    }

    bool SceneRenderer::InitializeIndirectStates(ID3D12GraphicsCommandList* commandList) noexcept
    {
        if ((commandList == nullptr) || !m_Counter.IsValid() || !m_Arguments.IsValid() ||
            !m_VisibleList.IsValid())
        {
            return WriteDiagnostic("indirect buffers are not valid", nullptr);
        }

        D3D12_RESOURCE_BARRIER barriers[3] = {};
        ID3D12Resource* resources[3] = { m_VisibleList.Resource(), m_Counter.Resource(), m_Arguments.Resource() };

        for (u32 index = 0; index < 3u; ++index)
        {
            barriers[index].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barriers[index].Transition.pResource = resources[index];
            barriers[index].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barriers[index].Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
            barriers[index].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }

        commandList->ResourceBarrier(3, barriers);

        m_IndirectReady = true;
        VZ::StartupTrace::Write(L"  indirect buffers: states established\n");
        return true;
    }

    bool SceneRenderer::ClearCounter(ID3D12GraphicsCommandList* commandList) noexcept
    {
        if ((commandList == nullptr) || !m_Counter.IsValid() ||
            (m_CounterUavSlot == Rhi::BindlessHeap::kInvalidSlot))
        {
            return WriteDiagnostic("cull counter cannot be cleared", nullptr);
        }

        // The clear takes the view's GPU handle out of the shader-visible heap, so
        // the heap has to be bound on this command list first.
        m_Bindless.Bind(commandList);

        // counter[0] = last frame's visible count (telemetry, rewritten by
        // BuildArguments before anything reads it), counter[1] = the atomic append
        // index, which must be zero before the culling dispatch of every frame.
        const UINT zeroes[4] = { 0u, 0u, 0u, 0u };
        commandList->ClearUnorderedAccessViewUint(m_Bindless.GpuHandleFor(m_CounterUavSlot),
                                                  m_Bindless.CpuHandleFor(m_CounterUavSlot),
                                                  m_Counter.Resource(),
                                                  zeroes, 0, nullptr);
        return true;
    }

    bool SceneRenderer::RecordFrame(ID3D12GraphicsCommandList* commandList,
                                    const RenderCamera& camera,
                                    f32 aspect,
                                    u64 completedFenceValue) noexcept
    {
        if ((commandList == nullptr) || !IsValid()) return false;

        // Recycle the oldest ring segment (its frame is done) before writing.
        m_UploadRing.BeginFrame(completedFenceValue);

        // ---- per-frame constants ---------------------------------------------
        const Rhi::UploadRingBuffer::Allocation constants =
            m_UploadRing.Allocate(sizeof(FrameConstants), Rhi::UploadRingBuffer::kDefaultAlignment);
        if (!constants.IsValid())
        {
            char text[160] = {};
            char* end = text + sizeof(text) - 1;
            char* out = AppendText(text, end, "upload ring window is too small (frame constants): window ");
            out = AppendNumber(out, end, m_UploadRing.FrameWindowBytes());
            out = AppendText(out, end, " bytes, this frame already used ");
            (void)AppendNumber(out, end, m_UploadRing.FrameUsedBytes());
            return WriteDiagnostic(text, nullptr);
        }

        const Mat4 viewProjection = camera.ViewProjection(aspect);
        FrameConstants* frame = static_cast<FrameConstants*>(constants.Cpu);
        for (u32 index = 0; index < 16u; ++index) frame->ViewProjection[index] = viewProjection.m[index];

        // ---- camera-relative object array ------------------------------------
        // The array the GPU culls. With a world attached it is already rebased
        // (04_World subtracted in double); otherwise GpuScene does the rebasing
        // pass here. Either way the ring only sees this frame's real size, so a
        // 200-entity world after a jump does not write 640 KiB.
        const u32 frameObjectCount = (m_FrameObjects != nullptr) ? m_FrameObjectCount : GpuScene::kObjectCount;
        const u64 frameObjectBytes = static_cast<u64>(frameObjectCount) * static_cast<u64>(sizeof(GpuObject));

        const Rhi::UploadRingBuffer::Allocation objects =
            m_UploadRing.Allocate(frameObjectBytes, Rhi::UploadRingBuffer::kDefaultAlignment);
        if (!objects.IsValid())
        {
            char text[192] = {};
            char* end = text + sizeof(text) - 1;
            char* out = AppendText(text, end, "upload ring window cannot hold the object array: needs ");
            out = AppendNumber(out, end, FrameObjectBufferBytes());
            out = AppendText(out, end, " more than the ");
            out = AppendNumber(out, end, m_UploadRing.FrameWindowBytes());
            return WriteDiagnostic(out, nullptr);
        }

        // The window this frame writes into was still in flight: the caller's fence
        // bookkeeping is wrong, and continuing would hand the GPU half-written data.
        if (m_UploadRing.ReusedWindowInFlight())
        {
            VZ::StartupTrace::Write(L"  upload ring: window reused while still in flight\n");
        }

        // Where the frame's objects come from: 04_World supplies records that are
        // already camera-relative (it subtracted in double), so the copy is a plain
        // memcpy; without a world the built-in GpuScene rebases here instead.
        u32 written = 0;
        if (m_FrameObjects != nullptr)
        {
            const u64 bytes = static_cast<u64>(m_FrameObjectCount) * static_cast<u64>(sizeof(GpuObject));
            if (bytes > objects.Size)
            {
                return WriteDiagnostic("frame object array is larger than its ring window", nullptr);
            }
            std::memcpy(objects.Cpu, m_FrameObjects, static_cast<usize>(bytes));
            written = m_FrameObjectCount;
        }
        else
        {
            written = m_Scene.WriteRelativeObjects(camera.WorldPosition(),
                                                   static_cast<GpuObject*>(objects.Cpu),
                                                   kObjectsPerBatch);
        }
        if (written == 0u) return WriteDiagnostic("scene rejected the object buffer", nullptr);

        // Re-point the bindless slot at this frame's segment: one descriptor
        // write, and the shaders keep using the slot number they were given.
        m_Bindless.UpdateRawBufferSrv(m_ObjectSlot, m_UploadRing.Resource(), objects.Offset, objects.Size);

        // ---- resource states for the culling pass ----------------------------
        if (!m_IndirectReady)
        {
            // First frame: bring the three indirect buffers up from COMMON.
            if (!InitializeIndirectStates(commandList)) return false;
        }
        else
        {
            // Visible list: SRV (last frame's draw) -> UAV (this frame's append).
            // Draw arguments: INDIRECT_ARGUMENT (last frame's draw) -> UAV.
            D3D12_RESOURCE_BARRIER barriers[2] = {};

            barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barriers[0].Transition.pResource = m_VisibleList.Resource();
            barriers[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barriers[0].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            barriers[0].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

            barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barriers[1].Transition.pResource = m_Arguments.Resource();
            barriers[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
            barriers[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

            commandList->ResourceBarrier(2, barriers);
        }

        // The append index is cleared on the GPU every frame, not only on the first
        // one: BuildArguments already resets it at the end of each frame, but that
        // makes the culling pass depend on the argument builder having run. A clear
        // here is two counters' worth of bandwidth and removes the failure mode in
        // which one missing dispatch turns the scene into an empty frame.
        if (!ClearCounter(commandList)) return false;

        // ---- cull ------------------------------------------------------------
        CullConstants cull{};
        RenderCamera::ExtractFrustumPlanes(viewProjection, cull.Planes);

        // A NaN anywhere in the matrix turns every "inside the frustum" test false
        // and the frame goes black while everything else keeps running: the failure
        // looks like a rendering bug and is actually a camera bug. Refuse the frame
        // and say which of the two went non-finite.
        for (u32 index = 0; index < 16u; ++index)
        {
            if (!Math::IsFinite(viewProjection.m[index]))
            {
                return WriteDiagnostic("camera produced a non-finite view-projection matrix", nullptr);
            }
        }
        for (u32 index = 0; index < 24u; ++index)
        {
            if (!Math::IsFinite(cull.Planes[index]))
            {
                return WriteDiagnostic("camera produced a non-finite frustum plane", nullptr);
            }
        }
        // The dispatch, the append cap and the visible list all follow the number of
        // entities that are actually alive this frame - which is what makes the
        // streaming world (19 600 objects at the horizon, or 200 after a jump) cost
        // only what it holds.
        cull.ObjectCount = written;
        cull.VertexCount = kVertexCount;
        cull.VisibleCapacity = kMaxFrameObjects;

        m_CullPipeline.Dispatch(commandList, cull,
                                objects.Gpu,
                                m_VisibleList.GpuAddress(),
                                m_Counter.GpuAddress(),
                                m_Arguments.GpuAddress());

        // ---- states for the mesh pass ----------------------------------------
        {
            D3D12_RESOURCE_BARRIER barriers[3] = {};

            // The culling pass wrote the visible list and the arguments; the draw
            // below reads them, so the UAV work has to be visible first.
            barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barriers[0].UAV.pResource = nullptr;      // all UAV work in the list

            barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barriers[1].Transition.pResource = m_VisibleList.Resource();
            barriers[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            barriers[1].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

            barriers[2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barriers[2].Transition.pResource = m_Arguments.Resource();
            barriers[2].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barriers[2].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            barriers[2].Transition.StateAfter = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;

            commandList->ResourceBarrier(3, barriers);
        }

        // ---- telemetry readback (smoke runs only) ----------------------------
        if (m_StatsRequested && (m_StatsBuffer != nullptr))
        {
            D3D12_RESOURCE_BARRIER toCopy{};
            toCopy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            toCopy.Transition.pResource = m_Counter.Resource();
            toCopy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            toCopy.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            toCopy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            commandList->ResourceBarrier(1, &toCopy);

            commandList->CopyBufferRegion(m_StatsBuffer, 0, m_Counter.Resource(), 0, kCounterBytes);

            D3D12_RESOURCE_BARRIER toUav = toCopy;
            toUav.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            toUav.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            commandList->ResourceBarrier(1, &toUav);
        }

        // ---- mesh pass: one ExecuteIndirect for the whole visible set --------
        m_Bindless.Bind(commandList);        // SetDescriptorHeaps
        commandList->SetGraphicsRootSignature(m_RootSignature.Get());
        commandList->SetPipelineState(m_PipelineState.Get());

        if (UsingDescriptorTable())
        {
            commandList->SetGraphicsRootDescriptorTable(kDescriptorTableRootParameter, m_Bindless.TableStart());
        }

        commandList->SetGraphicsRootConstantBufferView(1, constants.Gpu);

        DrawConstants draw{};
        draw.VertexSlot = m_VertexSlot;
        draw.VisibleSlot = m_VisibleSlot;
        draw.ObjectSlot = m_ObjectSlot;
        draw.VertexCount = kVertexCount;
        commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);

        // Vertex pulling: the input assembler only needs a topology.
        commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        commandList->ExecuteIndirect(m_CommandSignature,
                                     1,                              // one draw command
                                     m_Arguments.Resource(),
                                     0,                              // argument offset
                                     nullptr,                        // count buffer
                                     0);                             // count offset

        return true;
    }

    void SceneRenderer::EndFrame(u64 fenceValueForCurrentFrame) noexcept
    {
        m_UploadRing.EndFrame(fenceValueForCurrentFrame);
    }

    bool SceneRenderer::ResolveStats() noexcept
    {
        if (!m_StatsRequested || (m_StatsBuffer == nullptr)) return false;

        void* mapped = nullptr;
        const D3D12_RANGE readRange{ 0, kCounterBytes };
        if (FAILED(m_StatsBuffer->Map(0, &readRange, &mapped)) || (mapped == nullptr)) return false;

        const auto* counters = static_cast<const u32*>(mapped);
        m_VisibleCount = counters[0];
        m_StatsBuffer->Unmap(0, nullptr);

        m_StatsAvailable = true;
        m_StatsRequested = false;
        return true;
    }
}
