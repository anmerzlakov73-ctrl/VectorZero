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
        // No culling: the cube is convex, so the depth test alone resolves which
        // face is visible, and the demo cannot be broken by a winding mistake.
        pipelineDesc.CullMode = D3D12_CULL_MODE_NONE;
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

        m_CubeVertices.Shutdown();
        m_PipelineState.Shutdown();
        m_RootSignature.Shutdown();
        m_UploadRing.Shutdown();
        m_Bindless.Shutdown();

        m_Device = nullptr;
        m_SwapChain = nullptr;
    }

    bool DemoRenderer::RenderFrame(const f32 clearColor[4], const FrameMatrices& matrices) noexcept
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
        return presented;
    }
}
