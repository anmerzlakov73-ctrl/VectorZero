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

    bool DemoRenderer::Initialize(Rhi::RhiDevice& device, Rhi::RhiSwapChain& swapChain) noexcept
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

        // ---- root signature: b0 root constants + b1 root CBV ------------------
        m_LastStage = InitStage::RootSignature;
        VZ::StartupTrace::Write(L"  stage 52: root signature\n");
        if (!m_RootSignature.Initialize(d3dDevice, kRootConstantCount, true, L"VectorZero Root Signature"))
        {
            return false;
        }

        // ---- pipeline state: no input layout, no descriptor tables ------------
        Rhi::PipelineDesc pipelineDesc;
        pipelineDesc.VertexShaderBytecode = Rhi::ShaderLibrary::CubeVertexShader();
        pipelineDesc.VertexShaderSize = Rhi::ShaderLibrary::CubeVertexShaderSize();
        pipelineDesc.PixelShaderBytecode = Rhi::ShaderLibrary::CubePixelShader();
        pipelineDesc.PixelShaderSize = Rhi::ShaderLibrary::CubePixelShaderSize();
        pipelineDesc.RenderTargetFormat = swapChain.RenderTargetFormat();
        pipelineDesc.DepthStencilFormat = swapChain.DepthStencilFormat();
        // No culling: the cube is convex, so the depth test alone resolves which
        // face is visible, and the demo cannot be broken by a winding mistake.
        pipelineDesc.CullMode = D3D12_CULL_MODE_NONE;
        pipelineDesc.DepthEnable = true;

        m_LastStage = InitStage::PipelineState;
        VZ::StartupTrace::Write(L"  stage 53: graphics pipeline state\n");
        if (!m_PipelineState.Initialize(d3dDevice, m_RootSignature.Get(), pipelineDesc, L"VectorZero Cube PSO"))
        {
            VZ::StartupTrace::WriteHex(L"  CreateGraphicsPipelineState hresult=",
                                       static_cast<unsigned long>(m_PipelineState.LastResult()));
#if defined(_MSC_VER) && defined(_DEBUG)
            DumpDebugLayerMessages(d3dDevice);
#endif
            return false;
        }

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

        // Recycle the oldest ring segment (its frame is done) before writing.
        m_UploadRing.BeginFrame(m_SwapChain->CompletedFenceValue());

        VZ::StartupTrace::Write(L"  frame: begin\n");
        ID3D12GraphicsCommandList* commandList = m_SwapChain->BeginFrame(clearColor);
        if (commandList == nullptr) return false;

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

        m_Bindless.Bind(commandList);           // ResourceDescriptorHeap[] source
        commandList->SetGraphicsRootSignature(m_RootSignature.Get());
        commandList->SetPipelineState(m_PipelineState.Get());
        commandList->SetGraphicsRootConstantBufferView(1, constants.Gpu);

        DrawConstants draw{};
        draw.VertexHeapSlot = m_VertexSlot;
        commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);

        // Vertex pulling: the IA only needs a topology, no buffers.
        commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        commandList->DrawInstanced(kVertexCount, 1, 0, 0);

        VZ::StartupTrace::Write(L"  frame: draw recorded, presenting\n");
        const bool presented = m_SwapChain->EndFrame();
        VZ::StartupTrace::Write(presented ? L"  frame: presented\n" : L"  frame: present FAILED\n");
        m_UploadRing.EndFrame(m_SwapChain->LastSignalledFenceValue());
        return presented;
    }
}
