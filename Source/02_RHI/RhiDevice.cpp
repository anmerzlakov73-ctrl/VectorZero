#include "02_RHI/RhiDevice.h"

#if defined(_MSC_VER)
// All Win32 / DXGI / D3D12 declarations stay in this translation unit.
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>   // ID3D12Debug / D3D12GetDebugInterface
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif

// System libraries are pulled in by the compiler driver instead of the project
// file, so any consumer that links 02_RHI.lib gets them transitively.
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")

//
// RhiDevice.cpp - DXGI factory + adapter selection, D3D12 device and the direct
// command queue.
//
// Adapter strategy:
//   1. EnumAdapterByGpuPreference(0, HIGH_PERFORMANCE) and create a device on it;
//      software adapters reported through this path are ignored.
//   2. Anything that fails falls through to EnumWarpAdapter() (IDXGIFactory4),
//      i.e. the D3D12 software rasterizer - this is the path taken on CI runners
//      and on machines without a usable GPU.
//   3. If WARP is unavailable too, initialization fails cleanly.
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

            void CopyAdapterName(const DXGI_ADAPTER_DESC1& desc, wchar_t (&destination)[RhiDevice::kAdapterNameLength]) noexcept
            {
                u32 index = 0;
                while (((index + 1u) < RhiDevice::kAdapterNameLength) && (desc.Description[index] != L'\0'))
                {
                    destination[index] = desc.Description[index];
                    ++index;
                }
                destination[index] = L'\0';
            }
        }

        bool RhiDevice::Initialize(bool forceWarp) noexcept
        {
            Shutdown();

            bool debugLayer = false;
            UINT factoryFlags = 0;

#if defined(_DEBUG)
            // The D3D12 debug layer only exists when the "Graphics Tools" feature
            // is installed; without it the engine still runs, just without it.
            Microsoft::WRL::ComPtr<ID3D12Debug> debugController;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debugController))))
            {
                debugController->EnableDebugLayer();
                debugLayer = true;
                factoryFlags |= static_cast<UINT>(DXGI_CREATE_FACTORY_DEBUG);
            }
#endif

            Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
            if (FAILED(CreateDXGIFactory2(factoryFlags, IID_PPV_ARGS(&factory))))
            {
                return false;
            }

            Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
            bool isWarp = false;

            if (!forceWarp)
            {
                // Preferred: the discrete / high-performance GPU.
                Microsoft::WRL::ComPtr<IDXGIAdapter1> candidate;
                if (SUCCEEDED(factory->EnumAdapterByGpuPreference(
                        0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&candidate))))
                {
                    DXGI_ADAPTER_DESC1 candidateDesc{};
                    if (SUCCEEDED(candidate->GetDesc1(&candidateDesc)) &&
                        ((candidateDesc.Flags & static_cast<UINT>(DXGI_ADAPTER_FLAG_SOFTWARE)) == 0))
                    {
                        adapter = candidate;
                    }
                }
            }

            Microsoft::WRL::ComPtr<ID3D12Device> device;
            if (adapter.Get() != nullptr)
            {
                if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
                {
                    adapter.Reset();
                }
            }

            if (device.Get() == nullptr)
            {
                // WARP fallback: software rasterizer, guaranteed to be present on
                // any system that ships the DirectX 12 runtime.
                Microsoft::WRL::ComPtr<IDXGIFactory4> factory4;
                if (FAILED(factory.As(&factory4))) return false;
                if (FAILED(factory4->EnumWarpAdapter(IID_PPV_ARGS(&adapter)))) return false;
                if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) return false;
                isWarp = true;
            }

            D3D12_COMMAND_QUEUE_DESC queueDesc{};
            queueDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
            queueDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
            queueDesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
            queueDesc.NodeMask = 0;

            Microsoft::WRL::ComPtr<ID3D12CommandQueue> commandQueue;
            if (FAILED(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&commandQueue))))
            {
                return false;
            }

            DXGI_ADAPTER_DESC1 adapterDesc{};
            const bool haveAdapterDesc =
                (adapter.Get() != nullptr) && SUCCEEDED(adapter->GetDesc1(&adapterDesc));

            // Commit only after every step succeeded, so a failed Initialize()
            // leaves the object in the same state as before the call.
            m_Factory = factory.Detach();
            m_Device = device.Detach();
            m_CommandQueue = commandQueue.Detach();
            m_IsWarp = isWarp;
            m_DebugLayer = debugLayer;

            if (haveAdapterDesc)
            {
                CopyAdapterName(adapterDesc, m_AdapterName);
            }
            else
            {
                m_AdapterName[0] = L'\0';
            }
            return true;
        }

        void RhiDevice::Shutdown() noexcept
        {
            WaitForIdle();

            SafeRelease(m_CommandQueue);
            SafeRelease(m_Device);
            SafeRelease(m_Factory);

            m_IsWarp = false;
            m_DebugLayer = false;
            m_AdapterName[0] = L'\0';
        }

        void RhiDevice::WaitForIdle() noexcept
        {
            if ((m_Device == nullptr) || (m_CommandQueue == nullptr)) return;

            Microsoft::WRL::ComPtr<ID3D12Fence> fence;
            if (FAILED(m_Device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return;

            HANDLE fenceEvent = CreateEventExW(nullptr, nullptr, 0, EVENT_ALL_ACCESS);
            if (fenceEvent == nullptr) return;

            const UINT64 signalValue = 1;
            if (SUCCEEDED(m_CommandQueue->Signal(fence.Get(), signalValue)) &&
                (fence->GetCompletedValue() < signalValue))
            {
                if (SUCCEEDED(fence->SetEventOnCompletion(signalValue, fenceEvent)))
                {
                    (void)WaitForSingleObject(fenceEvent, INFINITE);
                }
            }

            (void)CloseHandle(fenceEvent);
        }
    }
}
