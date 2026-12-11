#include "02_RHI/RhiSwapChain.h"
#include "02_RHI/RhiDevice.h"
#include "01_Core/Diagnostics/StartupTrace.h"   // refusing a frame is a trace line

#if defined(_MSC_VER)
// All Win32 / DXGI / D3D12 declarations stay in this translation unit.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")

//
// RhiSwapChain.cpp - flip-model swap chain setup, per-frame command state and
// the fence/event pacing that keeps several frames in flight.
//
// Frame flow (BeginFrame / EndFrame, ClearAndPresent is both halves in one go):
//   1. wait for the fence value of the back buffer we are about to reuse;
//   2. reset that frame's allocator/list, transition PRESENT -> RENDER_TARGET,
//      bind RTV + DSV with viewport/scissor, clear colour and depth;
//   3. ... the renderer records its draws here ...
//   4. transition back RENDER_TARGET -> PRESENT, execute, Present (the tearing
//      path uses SyncInterval 0 + ALLOW_TEARING);
//   5. signal the fence for this frame and advance to the next back buffer
//      without blocking - the wait happens lazily in step 1 of a later frame.
//
// The depth buffer stays in D3D12_RESOURCE_STATE_DEPTH_WRITE for the whole
// lifetime of the swap chain: every frame writes it, so it never needs a
// per-frame barrier.
//

namespace VZ
{
    namespace Rhi
    {
        namespace
        {
            template <typename T>
            void SafeRelease(T*& pointer) noexcept
            {
                if (pointer != nullptr)
                {
                    pointer->Release();
                    pointer = nullptr;
                }
            }

            // Frame pacing waits are bounded: if the GPU stops making progress the
            // engine must keep running (dropping frames) rather than freeze.
            constexpr DWORD kGpuWaitTimeoutMs = 2000;

            D3D12_CPU_DESCRIPTOR_HANDLE OffsetDescriptor(D3D12_CPU_DESCRIPTOR_HANDLE handle, UINT offset) noexcept
            {
                handle.ptr += offset;
                return handle;
            }

            D3D12_RESOURCE_BARRIER MakeTransition(ID3D12Resource* resource,
                                                  D3D12_RESOURCE_STATES before,
                                                  D3D12_RESOURCE_STATES after) noexcept
            {
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
                barrier.Transition.pResource = resource;
                barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                barrier.Transition.StateBefore = before;
                barrier.Transition.StateAfter = after;
                return barrier;
            }
        }

        bool RhiSwapChain::Initialize(RhiDevice& device, void* windowHandle, u32 width, u32 height) noexcept
        {
            Shutdown();

            if (!device.IsValid() || (windowHandle == nullptr) || (width == 0) || (height == 0)) return false;

            ID3D12Device* d3dDevice = device.Device();
            ID3D12CommandQueue* queue = device.CommandQueue();
            IDXGIFactory6* factory = device.Factory();
            if ((d3dDevice == nullptr) || (queue == nullptr) || (factory == nullptr)) return false;

            HWND hwnd = static_cast<HWND>(windowHandle);

            // Tearing must be advertised by both DXGI and the OS; it also requires
            // a flip-model swap chain with at least two buffers (we use three).
            bool tearingSupported = false;
            {
                Microsoft::WRL::ComPtr<IDXGIFactory5> factory5;
                if (SUCCEEDED(factory->QueryInterface(IID_PPV_ARGS(&factory5))))
                {
                    BOOL allowTearing = FALSE;
                    if (SUCCEEDED(factory5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                                                                &allowTearing,
                                                                sizeof(allowTearing))))
                    {
                        tearingSupported = (allowTearing != FALSE);
                    }
                }
            }

            DXGI_SWAP_CHAIN_DESC1 swapChainDesc{};
            swapChainDesc.Width = width;
            swapChainDesc.Height = height;
            swapChainDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            swapChainDesc.Stereo = FALSE;
            swapChainDesc.SampleDesc.Count = 1;
            swapChainDesc.SampleDesc.Quality = 0;
            swapChainDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            swapChainDesc.BufferCount = kBufferCount;
            swapChainDesc.Scaling = DXGI_SCALING_STRETCH;
            swapChainDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            swapChainDesc.AlphaMode = DXGI_ALPHA_MODE_UNSPECIFIED;
            swapChainDesc.Flags = tearingSupported ? static_cast<UINT>(DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) : 0u;

            Microsoft::WRL::ComPtr<IDXGISwapChain1> swapChain1;
            if (FAILED(factory->CreateSwapChainForHwnd(queue, hwnd, &swapChainDesc, nullptr, nullptr, &swapChain1)))
            {
                return false;
            }

            // Alt+Enter is the legacy fullscreen transition; the engine drives
            // presentation itself, so DXGI must not intercept the hotkey.
            (void)factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

            Microsoft::WRL::ComPtr<IDXGISwapChain4> swapChain;
            if (FAILED(swapChain1.As(&swapChain))) return false;

            // ---- RTV descriptor heap: one descriptor per back buffer ----
            D3D12_DESCRIPTOR_HEAP_DESC heapDesc{};
            heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
            heapDesc.NumDescriptors = kBufferCount;
            heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
            heapDesc.NodeMask = 0;

            Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> rtvHeap;
            if (FAILED(d3dDevice->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&rtvHeap)))) return false;

            const UINT rtvDescriptorSize = d3dDevice->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

            Microsoft::WRL::ComPtr<ID3D12Resource> backBuffers[kBufferCount];
            D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtvHeap->GetCPUDescriptorHandleForHeapStart();
            for (u32 i = 0; i < kBufferCount; ++i)
            {
                if (FAILED(swapChain->GetBuffer(i, IID_PPV_ARGS(&backBuffers[i])))) return false;
                d3dDevice->CreateRenderTargetView(backBuffers[i].Get(), nullptr, rtv);
                rtv = OffsetDescriptor(rtv, rtvDescriptorSize);
            }

            // ---- per-frame command state (one allocator+list per back buffer,
            //      so a list is never reset while the GPU still executes it) ----
            Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocators[kBufferCount];
            Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commandLists[kBufferCount];
            for (u32 i = 0; i < kBufferCount; ++i)
            {
                if (FAILED(d3dDevice->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                             IID_PPV_ARGS(&allocators[i]))))
                {
                    return false;
                }
                if (FAILED(d3dDevice->CreateCommandList(0,
                                                        D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                        allocators[i].Get(),
                                                        nullptr,
                                                        IID_PPV_ARGS(&commandLists[i]))))
                {
                    return false;
                }
                // Created open by D3D12; close it so the first Reset() is legal.
                if (FAILED(commandLists[i]->Close())) return false;

                // Named so a DRED breadcrumb can say *whose* list stopped: the node
                // carries the command list's debug name and nothing else that identifies
                // the frame it belongs to.
                {
                    wchar_t listName[] = L"VectorZero frame 0";
                    listName[17] = static_cast<wchar_t>(L'0' + static_cast<wchar_t>(i));
                    (void)commandLists[i]->SetName(listName);
                }
            }

            // ---- fence + manual-reset-free event for frame pacing ----
            Microsoft::WRL::ComPtr<ID3D12Fence> fence;
            if (FAILED(d3dDevice->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return false;

            HANDLE fenceEvent = CreateEventExW(nullptr, nullptr, 0, EVENT_ALL_ACCESS);
            if (fenceEvent == nullptr) return false;

            // ---- commit ----
            m_Device = d3dDevice;
            m_CommandQueue = queue;
            m_SwapChain = swapChain.Detach();
            m_RtvHeap = rtvHeap.Detach();
            for (u32 i = 0; i < kBufferCount; ++i)
            {
                m_BackBuffers[i] = backBuffers[i].Detach();
                m_CommandAllocators[i] = allocators[i].Detach();
                m_CommandLists[i] = commandLists[i].Detach();
                m_FenceValues[i] = 0;
            }
            m_Fence = fence.Detach();
            m_FenceEvent = fenceEvent;

            if (!CreateDepthBuffer(d3dDevice, width, height)) return false;

            m_RtvDescriptorSize = rtvDescriptorSize;
            m_Width = width;
            m_Height = height;
            m_TearingSupported = tearingSupported;
            m_PresentSyncInterval = m_Vsync ? 1u : 0u;
            m_PresentFlags = (!m_Vsync && m_TearingSupported)
                                 ? static_cast<UINT>(DXGI_PRESENT_ALLOW_TEARING) : 0u;
            m_NextFenceValue = 1;
            m_FrameIndex = m_SwapChain->GetCurrentBackBufferIndex();
            return true;
        }

        void RhiSwapChain::SetVsyncEnabled(bool enabled) noexcept
        {
            m_Vsync = enabled;

            // A new preference overrides whatever a refused mode left behind.
            m_PresentSyncInterval = enabled ? 1u : 0u;
            m_PresentFlags = (!enabled && m_TearingSupported)
                                 ? static_cast<UINT>(DXGI_PRESENT_ALLOW_TEARING) : 0u;
        }

        void RhiSwapChain::Shutdown() noexcept
        {
            WaitForGpu();

            for (u32 i = 0; i < kBufferCount; ++i)
            {
                SafeRelease(m_CommandLists[i]);
                SafeRelease(m_CommandAllocators[i]);
                SafeRelease(m_BackBuffers[i]);
                m_FenceValues[i] = 0;
            }

            SafeRelease(m_DepthBuffer);
            SafeRelease(m_DsvHeap);
            SafeRelease(m_RtvHeap);
            SafeRelease(m_Fence);

            if (m_FenceEvent != nullptr)
            {
                (void)CloseHandle(static_cast<HANDLE>(m_FenceEvent));
                m_FenceEvent = nullptr;
            }

            SafeRelease(m_SwapChain);

            m_Device = nullptr;         // borrowed from RhiDevice
            m_CommandQueue = nullptr;   // borrowed from RhiDevice

            m_FrameRecording = false;
            m_Width = 0;
            m_Height = 0;
            m_FrameIndex = 0;
            m_RtvDescriptorSize = 0;
            m_TearingSupported = false;
            m_NextFenceValue = 1;
        }

        bool RhiSwapChain::CreateDepthBuffer(ID3D12Device* device, u32 width, u32 height) noexcept
        {
#if !defined(_MSC_VER)
            (void)device;
            (void)width;
            (void)height;
            return false;
#else
            if ((device == nullptr) || (width == 0) || (height == 0)) return false;

            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            heap.CreationNodeMask = 1;
            heap.VisibleNodeMask = 1;

            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            desc.Width = width;
            desc.Height = height;
            desc.DepthOrArraySize = 1;
            desc.MipLevels = 1;
            // Typeless, not D32_FLOAT: the Hi-Z pass reads the depth buffer as a
            // shader resource, and a D32_FLOAT resource cannot be cast to R32_FLOAT
            // by a view. The DSV and the PSO still use D32_FLOAT, so nothing about
            // the depth test changes.
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.SampleDesc.Count = 1;
            desc.SampleDesc.Quality = 0;
            desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

            D3D12_CLEAR_VALUE clearValue{};
            clearValue.Format = DXGI_FORMAT_D32_FLOAT;
            clearValue.DepthStencil.Depth = 1.0f;
            clearValue.DepthStencil.Stencil = 0;

            // Created already in DEPTH_WRITE: the buffer is written every frame, and
            // the one reader (the Hi-Z mip-0 copy) transitions it explicitly.
            if (FAILED(device->CreateCommittedResource(&heap,
                                                       D3D12_HEAP_FLAG_NONE,
                                                       &desc,
                                                       D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                                       &clearValue,
                                                       IID_PPV_ARGS(&m_DepthBuffer))))
            {
                return false;
            }
            (void)m_DepthBuffer->SetName(L"VectorZero Depth");

            D3D12_DESCRIPTOR_HEAP_DESC dsvHeapDesc{};
            dsvHeapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
            dsvHeapDesc.NumDescriptors = 1;
            dsvHeapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
            if (FAILED(device->CreateDescriptorHeap(&dsvHeapDesc, IID_PPV_ARGS(&m_DsvHeap)))) return false;

            D3D12_DEPTH_STENCIL_VIEW_DESC dsvDesc{};
            dsvDesc.Format = DXGI_FORMAT_D32_FLOAT;
            dsvDesc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
            dsvDesc.Flags = D3D12_DSV_FLAG_NONE;
            device->CreateDepthStencilView(m_DepthBuffer, &dsvDesc, m_DsvHeap->GetCPUDescriptorHandleForHeapStart());
            return true;
#endif
        }

        ID3D12GraphicsCommandList* RhiSwapChain::BeginFrame(const f32 clearColor[4]) noexcept
        {
            if ((m_SwapChain == nullptr) || (m_CommandQueue == nullptr) || (m_Fence == nullptr)) return nullptr;
            if (m_FrameRecording) return nullptr;      // the previous frame was not finished

            const u32 frame = m_FrameIndex;

            // The slot's own fence first: resetting the allocator or the command list of
            // a frame the GPU has not finished is the same corruption the upload ring
            // guards against, one level lower. A timeout here means the device is gone,
            // and resetting anyway would turn "the GPU hung" into "the GPU read a command
            // list we were rewriting".
            if (!WaitForFrame(frame))
            {
                VZ::StartupTrace::Write(L"  swap chain: the frame's own fence did not retire - refusing to reset its allocator\n");
                return nullptr;
            }

            ID3D12CommandAllocator* allocator = m_CommandAllocators[frame];
            ID3D12GraphicsCommandList* commandList = m_CommandLists[frame];
            ID3D12Resource* backBuffer = m_BackBuffers[frame];
            if ((allocator == nullptr) || (commandList == nullptr) || (backBuffer == nullptr)) return nullptr;

            if (FAILED(allocator->Reset())) return nullptr;
            if (FAILED(commandList->Reset(allocator, nullptr))) return nullptr;

            D3D12_RESOURCE_BARRIER barrier = MakeTransition(backBuffer,
                                                            D3D12_RESOURCE_STATE_PRESENT,
                                                            D3D12_RESOURCE_STATE_RENDER_TARGET);
            commandList->ResourceBarrier(1, &barrier);

            const D3D12_CPU_DESCRIPTOR_HANDLE rtv =
                OffsetDescriptor(m_RtvHeap->GetCPUDescriptorHandleForHeapStart(), frame * m_RtvDescriptorSize);

            D3D12_VIEWPORT viewport{};
            viewport.TopLeftX = 0.0f;
            viewport.TopLeftY = 0.0f;
            viewport.Width = static_cast<float>(m_Width);
            viewport.Height = static_cast<float>(m_Height);
            viewport.MinDepth = 0.0f;
            viewport.MaxDepth = 1.0f;

            D3D12_RECT scissor{};
            scissor.left = 0;
            scissor.top = 0;
            scissor.right = static_cast<LONG>(m_Width);
            scissor.bottom = static_cast<LONG>(m_Height);

            commandList->RSSetViewports(1, &viewport);
            commandList->RSSetScissorRects(1, &scissor);

            // The depth target lives for the whole swap chain lifetime, so binding
            // it here keeps every frame renderer-agnostic.
            const D3D12_CPU_DESCRIPTOR_HANDLE dsv = (m_DsvHeap != nullptr)
                ? m_DsvHeap->GetCPUDescriptorHandleForHeapStart()
                : D3D12_CPU_DESCRIPTOR_HANDLE{ 0 };

            commandList->OMSetRenderTargets(1, &rtv, FALSE, (m_DsvHeap != nullptr) ? &dsv : nullptr);
            commandList->ClearRenderTargetView(rtv, clearColor, 0, nullptr);
            if (m_DsvHeap != nullptr)
                commandList->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);

            m_FrameRecording = true;
            return commandList;
        }

        bool RhiSwapChain::EndFrame() noexcept
        {
            if (!m_FrameRecording) return false;

            const u32 frame = m_FrameIndex;
            ID3D12GraphicsCommandList* commandList = m_CommandLists[frame];
            ID3D12Resource* backBuffer = m_BackBuffers[frame];
            if ((commandList == nullptr) || (backBuffer == nullptr)) return false;

            D3D12_RESOURCE_BARRIER barrier = MakeTransition(backBuffer,
                                                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                            D3D12_RESOURCE_STATE_PRESENT);
            commandList->ResourceBarrier(1, &barrier);

            m_FrameRecording = false;

            const HRESULT closeResult = commandList->Close();
            if (FAILED(closeResult))
            {
                m_LastFrameStage = FrameStage::Close;
                m_LastFrameResult = static_cast<long>(closeResult);
                return false;
            }

            ID3D12CommandList* commandLists[] = { commandList };
            m_CommandQueue->ExecuteCommandLists(1, commandLists);

            // Present mode ladder. Vsync means SyncInterval 1 ("wait for the
            // vblank"); the tearing flag is its opposite and is only legal together
            // with SyncInterval 0. (The previous expression picked SyncInterval 0
            // whenever tearing was available, so "vsync on" silently meant tearing.)
            //
            // A driver may still refuse a mode - a tearing present on a window state
            // it dislikes, a synchronised present on a session without vblank - so
            // the modes are tried in order and the one that works is remembered.
            // Failing the whole application over a present parameter mismatch is not
            // an option: the window is exactly what the user asked for.
            struct PresentMode
            {
                UINT SyncInterval;
                UINT Flags;
            };

            PresentMode ladder[3] = {
                { m_Vsync ? 1u : 0u, (!m_Vsync && m_TearingSupported)
                                         ? static_cast<UINT>(DXGI_PRESENT_ALLOW_TEARING) : 0u },
                { 1u, 0u },     // synchronised, no tearing
                { 0u, 0u }      // unsynchronised, no tearing
            };

            u32 firstMode = 0;
            for (u32 mode = 0; mode < 3u; ++mode)
            {
                if ((ladder[mode].SyncInterval == m_PresentSyncInterval) &&
                    (ladder[mode].Flags == m_PresentFlags))
                {
                    firstMode = mode;
                    break;
                }
            }

            HRESULT presentResult = DXGI_ERROR_INVALID_CALL;
            u32 usedMode = firstMode;

            for (u32 attempt = 0; attempt < 3u; ++attempt)
            {
                const u32 mode = (firstMode + attempt) % 3u;
                presentResult = m_SwapChain->Present(ladder[mode].SyncInterval, ladder[mode].Flags);
                usedMode = mode;

                if (SUCCEEDED(presentResult)) break;

                // DXGI_STATUS_OCCLUDED is a success code: the frame was submitted but
                // Windows is not showing it (covered window, locked session, remote
                // desktop). Nothing to fix, and no reason to try another mode.
                if (presentResult == DXGI_STATUS_OCCLUDED) break;
            }

            if (presentResult == DXGI_STATUS_OCCLUDED)
            {
                m_Occluded = true;
            }
            else
            {
                m_Occluded = false;
            }

            if (SUCCEEDED(presentResult) && (usedMode != 0u))
            {
                // Remember the mode that worked, and note the fallback for the trace.
                m_PresentSyncInterval = ladder[usedMode].SyncInterval;
                m_PresentFlags = ladder[usedMode].Flags;
                m_PresentFellBack = true;      // the preferred mode was refused
            }

            m_LastFrameStage = FrameStage::Present;
            m_LastFrameResult = static_cast<long>(presentResult);

            if (FAILED(presentResult))
            {
                // Present can fail because the GPU is gone; the reason is what
                // separates a driver reset from an invalid call by us.
                if (m_Device != nullptr)
                {
                    m_DeviceRemovedReason = static_cast<long>(m_Device->GetDeviceRemovedReason());
                }
                return false;
            }

            // Signal this frame's completion without stalling: the CPU keeps
            // recording the next frame while the GPU works on this one.
            const u64 signalValue = m_NextFenceValue;
            ++m_NextFenceValue;
            m_FenceValues[frame] = signalValue;

            m_LastFrameStage = FrameStage::Signal;
            const HRESULT signalResult = m_CommandQueue->Signal(m_Fence, signalValue);
            m_LastFrameResult = static_cast<long>(signalResult);
            if (FAILED(signalResult)) return false;

            m_LastFrameStage = FrameStage::Ok;
            m_LastFrameResult = 0;

            m_FrameIndex = m_SwapChain->GetCurrentBackBufferIndex();
            return true;
        }

        bool RhiSwapChain::ClearAndPresent(const f32 clearColor[4]) noexcept
        {
            if (BeginFrame(clearColor) == nullptr) return false;
            return EndFrame();
        }

        u64 RhiSwapChain::LastSignalledFenceValue() const noexcept
        {
            return (m_NextFenceValue == 1) ? 0 : (m_NextFenceValue - 1);
        }

        u64 RhiSwapChain::CompletedFenceValue() const noexcept
        {
            return (m_Fence != nullptr) ? m_Fence->GetCompletedValue() : 0;
        }

        bool RhiSwapChain::WaitForFenceValue(u64 fenceValue) noexcept
        {
            if (fenceValue == 0ull) return true;                        // nothing was submitted
            if (m_Fence == nullptr) return false;
            if (m_Fence->GetCompletedValue() >= fenceValue) return true; // already retired

            // Reaching this line *is* the measurement: the CPU asked for a fence the GPU
            // had not signalled yet, i.e. it was at least one frame ahead. Without vsync
            // this happens on most frames - at 500 fps a frame is 2 ms of CPU work and
            // whatever the GPU is still chewing on - and with vsync on it happens when a
            // frame misses the refresh deadline. Zero for a whole run means the CPU never
            // caught up and the wait path was never exercised.
            ++m_FenceBlocks;

            if (m_FenceEvent == nullptr) return false;
            if (FAILED(m_Fence->SetEventOnCompletion(fenceValue, m_FenceEvent))) return false;

            (void)WaitForSingleObject(static_cast<HANDLE>(m_FenceEvent), kGpuWaitTimeoutMs);

            // The timeout is the OS TDR budget: if the fence did not move inside it the
            // device is gone (or the GPU is wedged), and proceeding would overwrite
            // memory a live command list is reading. Report it instead.
            return m_Fence->GetCompletedValue() >= fenceValue;
        }

        bool RhiSwapChain::WaitForFrame(u32 frameIndex) noexcept
        {
            const u64 pendingValue = m_FenceValues[frameIndex];
            if (pendingValue == 0) return true;                         // nothing submitted yet
            return WaitForFenceValue(pendingValue);
        }

        void RhiSwapChain::WaitForGpu() noexcept
        {
            if ((m_CommandQueue == nullptr) || (m_Fence == nullptr) || (m_FenceEvent == nullptr)) return;

            const u64 signalValue = m_NextFenceValue;
            ++m_NextFenceValue;

            if (FAILED(m_CommandQueue->Signal(m_Fence, signalValue))) return;

            if (m_Fence->GetCompletedValue() < signalValue)
            {
                if (FAILED(m_Fence->SetEventOnCompletion(signalValue, m_FenceEvent))) return;
                (void)WaitForSingleObject(static_cast<HANDLE>(m_FenceEvent), kGpuWaitTimeoutMs);
            }

            for (u32 i = 0; i < kBufferCount; ++i) m_FenceValues[i] = 0;
        }
    }
}
