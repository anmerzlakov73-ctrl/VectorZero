#include "06_GameRuntime/DemoRenderer.h"

#include "02_RHI/RhiDevice.h"
#include "02_RHI/RhiSwapChain.h"
#include "01_Core/Diagnostics/StartupTrace.h"

#if defined(_MSC_VER) && defined(_DEBUG)
#include <windows.h>
#include <d3d12sdklayers.h>
#endif

#include <cstring>

//
// DemoRenderer.cpp - the swap chain frame around the GPU-driven scene.
//
// The frame is deliberately thin, because everything expensive moved to
// 03_Renderer: SceneRenderer records the culling dispatch and the single
// ExecuteIndirect draw, and this class only opens and closes the presentable
// frame around it, plus the image self-check that CI relies on.
//
// That check matters more now than it did for one cube: the draw count is decided
// on the GPU, so a culling mistake ("everything rejected") presents a perfectly
// healthy, perfectly empty frame. Counting the pixels that differ from the clear
// colour is the only way to tell those apart from the outside.
//

namespace VZ
{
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

    u32 DemoRenderer::SwapChainFenceBlocks() const noexcept
    {
        return (m_SwapChain != nullptr) ? m_SwapChain->FenceBlockCount() : 0u;
    }

    bool DemoRenderer::Initialize(Rhi::RhiDevice& device,
                                  Rhi::RhiSwapChain& swapChain,
                                  bool forceDescriptorTable) noexcept
    {
        Shutdown();

        if (!device.IsValid() || !swapChain.IsValid()) return false;

        m_Device = &device;
        m_SwapChain = &swapChain;

        if (!m_Scene.Initialize(device, swapChain, forceDescriptorTable))
        {
            m_InitFailed = true;
            return false;
        }

        m_InitFailed = false;
        return true;
    }

    void DemoRenderer::Shutdown() noexcept
    {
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

        m_Scene.Shutdown();

        m_Device = nullptr;
        m_SwapChain = nullptr;
        m_InitFailed = false;
    }

    const char* DemoRenderer::LastDiagnostic() const noexcept
    {
        // A pipeline failure is explained by the renderer; a frame failure is
        // explained here, because only this class talks to Present.
        if ((m_Diagnostic[0] == '\0') && m_InitFailed) return m_Scene.LastDiagnostic();
        return m_Diagnostic;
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

        // Anything that differs from the clear colour was written by the draw, and
        // the histogram of shades tells a filled viewport apart from a flat one.
        // Three bits per channel is eight levels each: shading on a cube face spans
        // several buckets, a clear colour spans exactly one. The table is 512 bytes
        // on the stack, and this whole path only ever runs in an automated run.
        bool shades[512] = {};
        u32 distinct = 0;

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

                const u32 shade = ((static_cast<u32>(pixel[0]) >> 5u) << 6u) |
                                  ((static_cast<u32>(pixel[1]) >> 5u) << 3u) |
                                  (static_cast<u32>(pixel[2]) >> 5u);
                if (!shades[shade])
                {
                    shades[shade] = true;
                    ++distinct;
                }
            }
        }

        // Five pixels, taken before the unmap: corners and centre. This is what
        // turns "the frame is flat" from a guess into a colour a human can read.
        if ((m_CaptureWidth > 2u) && (m_CaptureHeight > 2u))
        {
            const auto sample = [&](u32 x, u32 y, u8* out) noexcept
            {
                const u8* pixel = pixels + (static_cast<usize>(y) * m_CapturePitch) +
                                  (static_cast<usize>(x) * 4u);
                out[0] = pixel[0];
                out[1] = pixel[1];
                out[2] = pixel[2];
                out[3] = pixel[3];
            };
            sample(0u, 0u, m_SampledPixels + 0);
            sample(m_CaptureWidth - 1u, 0u, m_SampledPixels + 4);
            sample(0u, m_CaptureHeight - 1u, m_SampledPixels + 8);
            sample(m_CaptureWidth - 1u, m_CaptureHeight - 1u, m_SampledPixels + 12);
            sample(m_CaptureWidth / 2u, m_CaptureHeight / 2u, m_SampledPixels + 16);
        }

        m_CaptureBuffer->Unmap(0, nullptr);

        m_CapturedPixels = m_CaptureWidth * m_CaptureHeight;
        m_NonClearPixels = nonClear;
        m_DistinctColors = distinct;
        m_ImageCaptured = true;
        return true;
    }

    bool DemoRenderer::RenderFrame(const RenderCamera& camera,
                                   const f32 clearColor[4],
                                   bool captureImage) noexcept
    {
        if (!IsValid() || (m_SwapChain == nullptr)) return false;

        m_Diagnostic[0] = '\0';
        m_ImageCaptured = false;
        m_CapturePending = false;
        m_ImageCheckFailure[0] = '\0';

        ID3D12GraphicsCommandList* commandList = m_SwapChain->BeginFrame(clearColor);
        if (commandList == nullptr)
        {
            // Not a present failure: no frame was started at all, so say so instead
            // of letting the caller blame Present (exit 43). The third case is the one
            // that matters on hardware: the slot's own fence did not retire inside the
            // TDR budget, i.e. the device is already gone, and the swap chain refused to
            // reset that slot's allocator rather than rewrite a list the GPU is reading.
            (void)AppendText(m_Diagnostic, m_Diagnostic + kDiagnosticCapacity - 1,
                             "BeginFrame returned no command list "
                             "(already recording, invalid swap chain, or the frame's "
                             "own fence did not retire)");
            VZ::StartupTrace::WriteAscii("  BeginFrame returned nullptr\n");
            return false;
        }

        const f32 aspect = static_cast<f32>(m_SwapChain->Width()) /
                           static_cast<f32>((m_SwapChain->Height() > 0u) ? m_SwapChain->Height() : 1u);

        // Culling dispatch + one ExecuteIndirect for the whole visible set.
        const bool recorded = m_Scene.RecordFrame(commandList, camera, aspect,
                                                  m_SwapChain->CompletedFenceValue());
        if (!recorded)
        {
            (void)AppendText(m_Diagnostic, m_Diagnostic + kDiagnosticCapacity - 1,
                             m_Scene.LastDiagnostic());
        }

        // The capture has to be recorded before Close, and the back buffer is
        // still in RENDER_TARGET state here, so it flips to COPY_SOURCE and back.
        if (captureImage) m_CapturePending = CaptureBackBuffer(commandList, clearColor);

        VZ::StartupTrace::Write(L"  frame: recorded, presenting\n");
        const bool presented = m_SwapChain->EndFrame();

        if (!presented)
        {
            // Name the call, its HRESULT and whether the GPU is gone: that is the
            // difference between "we passed a bad argument" and "the driver reset".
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

                // The HRESULT says the GPU is gone; DRED says where. Read it once, here,
                // while the removal record is still fresh - it names the command list,
                // the dispatch or draw it stopped on, and the allocation whose page
                // faulted (see RhiDevice::ReportDeviceRemoval).
                if (m_Device != nullptr) (void)m_Device->ReportDeviceRemoval(L"Present");
            }
            if (m_SwapChain->PresentFellBack())
            {
                out = AppendText(out, end, " (preferred present mode was refused)");
            }
            (void)out;

            VZ::StartupTrace::WriteAscii("  frame FAILED: ");
            VZ::StartupTrace::WriteAscii(m_Diagnostic);
            VZ::StartupTrace::WriteAscii("\n");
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

        m_Scene.EndFrame(m_SwapChain->LastSignalledFenceValue());

        // Both readbacks need the GPU to be finished with the frame. That wait is
        // only ever taken by an automated run (--smoke); an interactive frame must
        // never stall on the GPU just to update a number in the title bar.
        if (m_CapturePending || m_Scene.StatsPending())
        {
            m_SwapChain->WaitForGpu();
            if (m_CapturePending) (void)ResolveCapture();
            (void)m_Scene.ResolveStats();
        }

        return presented;
    }
}
