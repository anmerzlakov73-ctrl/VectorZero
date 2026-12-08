#include "02_RHI/RhiSwapChain.h"
#include "02_RHI/RhiDevice.h"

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
// Frame flow of ClearAndPresent():
//   1. wait for the fence value of the back buffer we are about to reuse;
//   2. reset that frame's allocator/list, transition PRESENT -> RENDER_TARGET,
//      clear, transition back RENDER_TARGET -> PRESENT;
//   3. execute, Present (tearing path uses SyncInterval 0 + ALLOW_TEARING);
//   4. signal the fence for this frame and advance to the next back buffer
//      without blocking - the wait happens lazily in step 1 of a later frame.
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

            m_RtvDescriptorSize = rtvDescriptorSize;
            m_Width = width;
            m_Height = height;
            m_TearingSupported = tearingSupported;
            m_NextFenceValue = 1;
            m_FrameIndex = m_SwapChain->GetCurrentBackBufferIndex();
            return true;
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

            m_Width = 0;
            m_Height = 0;
            m_FrameIndex = 0;
            m_RtvDescriptorSize = 0;
            m_TearingSupported = false;
            m_NextFenceValue = 1;
        }

        bool RhiSwapChain::ClearAndPresent(const f32 clearColor[4]) noexcept
        {
            if ((m_SwapChain == nullptr) || (m_CommandQueue == nullptr) || (m_Fence == nullptr)) return false;

            const u32 frame = m_FrameIndex;
            WaitForFrame(frame);

            ID3D12CommandAllocator* allocator = m_CommandAllocators[frame];
            ID3D12GraphicsCommandList* commandList = m_CommandLists[frame];
            ID3D12Resource* backBuffer = m_BackBuffers[frame];
            if ((allocator == nullptr) || (commandList == nullptr) || (backBuffer == nullptr)) return false;

            if (FAILED(allocator->Reset())) return false;
            if (FAILED(commandList->Reset(allocator, nullptr))) return false;

            D3D12_RESOURCE_BARRIER barrier = MakeTransition(backBuffer,
                                                            D3D12_RESOURCE_STATE_PRESENT,
                                                            D3D12_RESOURCE_STATE_RENDER_TARGET);
            commandList->ResourceBarrier(1, &barrier);

            const D3D12_CPU_DESCRIPTOR_HANDLE rtv =
                OffsetDescriptor(m_RtvHeap->GetCPUDescriptorHandleForHeapStart(), frame * m_RtvDescriptorSize);

            commandList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
            commandList->ClearRenderTargetView(rtv, clearColor, 0, nullptr);

            barrier = MakeTransition(backBuffer,
                                     D3D12_RESOURCE_STATE_RENDER_TARGET,
                                     D3D12_RESOURCE_STATE_PRESENT);
            commandList->ResourceBarrier(1, &barrier);

            if (FAILED(commandList->Close())) return false;

            ID3D12CommandList* commandLists[] = { commandList };
            m_CommandQueue->ExecuteCommandLists(1, commandLists);

            // The tearing flag is only legal together with SyncInterval == 0.
            const UINT syncInterval = m_TearingSupported ? 0u : 1u;
            const UINT presentFlags = m_TearingSupported ? static_cast<UINT>(DXGI_PRESENT_ALLOW_TEARING) : 0u;
            if (FAILED(m_SwapChain->Present(syncInterval, presentFlags))) return false;

            // Signal this frame's completion without stalling: the CPU keeps
            // recording the next frame while the GPU works on this one.
            const u64 signalValue = m_NextFenceValue;
            ++m_NextFenceValue;
            m_FenceValues[frame] = signalValue;
            if (FAILED(m_CommandQueue->Signal(m_Fence, signalValue))) return false;

            m_FrameIndex = m_SwapChain->GetCurrentBackBufferIndex();
            return true;
        }

        void RhiSwapChain::WaitForFrame(u32 frameIndex) noexcept
        {
            if ((m_Fence == nullptr) || (m_FenceEvent == nullptr)) return;

            const u64 pendingValue = m_FenceValues[frameIndex];
            if (pendingValue == 0) return;                              // nothing submitted yet
            if (m_Fence->GetCompletedValue() >= pendingValue) return;   // GPU already done

            if (FAILED(m_Fence->SetEventOnCompletion(pendingValue, m_FenceEvent))) return;
            (void)WaitForSingleObject(static_cast<HANDLE>(m_FenceEvent), INFINITE);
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
                (void)WaitForSingleObject(static_cast<HANDLE>(m_FenceEvent), INFINITE);
            }

            for (u32 i = 0; i < kBufferCount; ++i) m_FenceValues[i] = 0;
        }
    }
}
