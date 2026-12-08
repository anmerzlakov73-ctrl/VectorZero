#include "02_RHI/GpuBuffer.h"

#if defined(_MSC_VER)
#include <windows.h>
#include <wrl/client.h>
#endif

#include <cstring>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")

//
// GpuBuffer.cpp - default-heap buffer plus the synchronous load-time uploader.
//
// UploadSync() deliberately does not reuse the frame's upload ring: it runs
// before the first frame, has no frame context to attach to, and blocking there
// costs nothing. It creates a small staging resource, maps it, memcpy's the data,
// records one CopyBufferRegion, submits on the caller's queue and waits on its
// own fence/event pair.
//

namespace VZ
{
    namespace Rhi
    {
        namespace
        {
            // Generous for a load-time copy of a few hundred bytes, short enough
            // that a wedged device is reported instead of freezing the process.
            constexpr DWORD kUploadTimeoutMs = 10000;

            void SafeRelease(IUnknown*& pointer) noexcept
            {
                if (pointer != nullptr)
                {
                    pointer->Release();
                    pointer = nullptr;
                }
            }
        }

        bool GpuBuffer::Initialize(ID3D12Device* device,
                                   u64 sizeBytes,
                                   D3D12_RESOURCE_STATES initialState,
                                   const wchar_t* debugName,
                                   bool allowUnorderedAccess) noexcept
        {
            Shutdown();

            if ((device == nullptr) || (sizeBytes == 0)) return false;

            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
            heap.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
            heap.CreationNodeMask = 1;
            heap.VisibleNodeMask = 1;

            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Alignment = 0;
            desc.Width = sizeBytes;
            desc.Height = 1;
            desc.DepthOrArraySize = 1;
            desc.MipLevels = 1;
            desc.Format = DXGI_FORMAT_UNKNOWN;
            desc.SampleDesc.Count = 1;
            desc.SampleDesc.Quality = 0;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            desc.Flags = allowUnorderedAccess ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                              : D3D12_RESOURCE_FLAG_NONE;

            if (FAILED(device->CreateCommittedResource(&heap,
                                                       D3D12_HEAP_FLAG_NONE,
                                                       &desc,
                                                       initialState,
                                                       nullptr,
                                                       IID_PPV_ARGS(&m_Resource))))
            {
                return false;
            }

            if (debugName != nullptr) (void)m_Resource->SetName(debugName);

            m_InitialState = initialState;
            m_GpuAddress = m_Resource->GetGPUVirtualAddress();
            m_Size = sizeBytes;
            return true;
        }

        void GpuBuffer::Shutdown() noexcept
        {
            if (m_Resource != nullptr)
            {
                m_Resource->Release();
                m_Resource = nullptr;
            }
            m_GpuAddress = 0;
            m_Size = 0;
        }

        bool GpuBuffer::UploadSync(ID3D12Device* device,
                                   ID3D12CommandQueue* queue,
                                   const void* data,
                                   u64 sizeBytes,
                                   D3D12_RESOURCE_STATES finalState) noexcept
        {
            if (!IsValid() || (device == nullptr) || (queue == nullptr) || (data == nullptr)) return false;
            if ((sizeBytes == 0) || (sizeBytes > m_Size)) return false;

#if !defined(_MSC_VER)
            (void)sizeBytes;
            (void)finalState;
            return false;
#else
            // ---- staging resource (upload heap, persistently mapped) ----------
            D3D12_HEAP_PROPERTIES uploadHeap{};
            uploadHeap.Type = D3D12_HEAP_TYPE_UPLOAD;
            uploadHeap.CreationNodeMask = 1;
            uploadHeap.VisibleNodeMask = 1;

            D3D12_RESOURCE_DESC stagingDesc{};
            stagingDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            stagingDesc.Width = sizeBytes;
            stagingDesc.Height = 1;
            stagingDesc.DepthOrArraySize = 1;
            stagingDesc.MipLevels = 1;
            stagingDesc.Format = DXGI_FORMAT_UNKNOWN;
            stagingDesc.SampleDesc.Count = 1;
            stagingDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

            m_LastUploadStep = UploadStep::StagingResource;
            ID3D12Resource* staging = nullptr;
            m_LastUploadResult = static_cast<long>(
                device->CreateCommittedResource(&uploadHeap,
                                                D3D12_HEAP_FLAG_NONE,
                                                &stagingDesc,
                                                D3D12_RESOURCE_STATE_GENERIC_READ,
                                                nullptr,
                                                IID_PPV_ARGS(&staging)));
            if (FAILED(static_cast<HRESULT>(m_LastUploadResult)))
            {
                return false;
            }

            m_LastUploadStep = UploadStep::Map;
            void* mapped = nullptr;
            const D3D12_RANGE readRange{ 0, 0 };     // CPU never reads this buffer
            m_LastUploadResult = static_cast<long>(staging->Map(0, &readRange, &mapped));
            if (FAILED(static_cast<HRESULT>(m_LastUploadResult)) || (mapped == nullptr))
            {
                SafeRelease(reinterpret_cast<IUnknown*&>(staging));
                return false;
            }
            std::memcpy(mapped, data, static_cast<usize>(sizeBytes));
            staging->Unmap(0, nullptr);

            // ---- one-shot command list ---------------------------------------
            bool ok = false;
            ID3D12CommandAllocator* allocator = nullptr;
            ID3D12GraphicsCommandList* list = nullptr;
            ID3D12Fence* fence = nullptr;
            HANDLE event = nullptr;

            do
            {
                m_LastUploadStep = UploadStep::CommandAllocator;
                m_LastUploadResult = static_cast<long>(
                    device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
                if (FAILED(static_cast<HRESULT>(m_LastUploadResult))) break;

                m_LastUploadStep = UploadStep::CommandList;
                m_LastUploadResult = static_cast<long>(
                    device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr, IID_PPV_ARGS(&list)));
                if (FAILED(static_cast<HRESULT>(m_LastUploadResult))) break;

                // A copy destination has to *be* in COPY_DEST: state it explicitly
                // instead of relying on what the runtime does with a COMMON buffer.
                // (Copying into COMMON and then claiming the transition started at
                // COMMON is what the debug layer used to flag: "Before state COMMON
                // does not match the current resource state COPY_DEST".)
                if (m_InitialState != D3D12_RESOURCE_STATE_COPY_DEST)
                {
                    D3D12_RESOURCE_BARRIER toCopyDest{};
                    toCopyDest.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    toCopyDest.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
                    toCopyDest.Transition.pResource = m_Resource;
                    toCopyDest.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    toCopyDest.Transition.StateBefore = m_InitialState;
                    toCopyDest.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
                    list->ResourceBarrier(1, &toCopyDest);
                }

                list->CopyBufferRegion(m_Resource, 0, staging, 0, sizeBytes);

                // Leave the buffer where the next pass expects it.
                const D3D12_RESOURCE_STATES stateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                if (stateBefore != finalState)
                {
                    D3D12_RESOURCE_BARRIER barrier{};
                    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
                    barrier.Transition.pResource = m_Resource;
                    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                    barrier.Transition.StateBefore = stateBefore;
                    barrier.Transition.StateAfter = finalState;
                    list->ResourceBarrier(1, &barrier);
                }

                m_LastUploadStep = UploadStep::Close;
                m_LastUploadResult = static_cast<long>(list->Close());
                if (FAILED(static_cast<HRESULT>(m_LastUploadResult))) break;

                ID3D12CommandList* lists[] = { list };
                queue->ExecuteCommandLists(1, lists);

                m_LastUploadStep = UploadStep::Fence;
                m_LastUploadResult = static_cast<long>(
                    device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
                if (FAILED(static_cast<HRESULT>(m_LastUploadResult))) break;

                m_LastUploadStep = UploadStep::Event;
                // EVENT_MODIFY_STATE is mandatory: SetEventOnCompletion() has to be
                // able to signal the handle and fails with E_ACCESSDENIED when the
                // event was opened for SYNCHRONIZE only.
                event = CreateEventExW(nullptr, nullptr, 0, EVENT_MODIFY_STATE | SYNCHRONIZE);
                m_LastUploadResult = (event != nullptr) ? 0 : -1;
                if (event == nullptr) break;

                constexpr u64 kSignalValue = 1;
                m_LastUploadStep = UploadStep::Signal;
                m_LastUploadResult = static_cast<long>(queue->Signal(fence, kSignalValue));
                if (FAILED(static_cast<HRESULT>(m_LastUploadResult))) break;

                if (fence->GetCompletedValue() < kSignalValue)
                {
                    m_LastUploadStep = UploadStep::SetEventOnCompletion;
                    m_LastUploadResult = static_cast<long>(fence->SetEventOnCompletion(kSignalValue, event));
                    if (FAILED(static_cast<HRESULT>(m_LastUploadResult))) break;

                    // Bounded instead of INFINITE: a copy submitted to a queue that
                    // never makes progress (a headless or wedged adapter) must fail
                    // the upload, not hang the process for ever.
                    m_LastUploadStep = UploadStep::Wait;
                    const DWORD waitResult = WaitForSingleObject(event, kUploadTimeoutMs);
                    m_LastUploadResult = static_cast<long>(waitResult);
                    if (waitResult != WAIT_OBJECT_0) break;
                }
                ok = true;
                m_LastUploadStep = UploadStep::Ok;
            }
            while (false);

            if (event != nullptr) (void)CloseHandle(event);
            SafeRelease(reinterpret_cast<IUnknown*&>(fence));
            SafeRelease(reinterpret_cast<IUnknown*&>(list));
            SafeRelease(reinterpret_cast<IUnknown*&>(allocator));
            SafeRelease(reinterpret_cast<IUnknown*&>(staging));

            return ok;
#endif
        }
    }
}
