#include "02_RHI/BindlessHeap.h"
#include "02_RHI/GpuBuffer.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")

//
// BindlessHeap.cpp - shader-visible CBV/SRV/UAV heap and its free-slot bitmap.
//
// Allocation is first-fit over 64-bit words: FindFreeSlot() scans for a word that
// is not all ones and then for the lowest zero bit inside it. With the demo's
// handful of resources that is a couple of instructions, and it keeps the whole
// allocator allocation-free.
//

namespace VZ
{
    namespace Rhi
    {
        bool BindlessHeap::Initialize(ID3D12Device* device, u32 capacity, const wchar_t* debugName) noexcept
        {
            Shutdown();

            if (device == nullptr) return false;
            if ((capacity == 0) || (capacity > kMaxCapacity)) return false;

            D3D12_DESCRIPTOR_HEAP_DESC desc{};
            desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            desc.NumDescriptors = capacity;
            // Shader-visible: HLSL reaches it through ResourceDescriptorHeap[].
            desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            desc.NodeMask = 0;

            if (FAILED(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&m_Heap)))) return false;
            if (debugName != nullptr) (void)m_Heap->SetName(debugName);

            m_Device = device;
            m_Capacity = capacity;
            m_DescriptorSize = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            m_Allocated = 0;

            for (u32 i = 0; i < kWordCount; ++i) m_Occupied[i] = 0;
            return true;
        }

        void BindlessHeap::Shutdown() noexcept
        {
            if (m_Heap != nullptr)
            {
                m_Heap->Release();
                m_Heap = nullptr;
            }

            if (m_ClearHeap != nullptr)
            {
                m_ClearHeap->Release();
                m_ClearHeap = nullptr;
            }

            m_Device = nullptr;     // borrowed
            m_Capacity = 0;
            m_DescriptorSize = 0;
            m_Allocated = 0;
            m_ClearDescriptorSize = 0;
            m_ClearViews = 0;
            for (u32 i = 0; i < kWordCount; ++i) m_Occupied[i] = 0;
        }

        u32 BindlessHeap::FindFreeSlot() const noexcept
        {
            for (u32 word = 0; word < kWordCount; ++word)
            {
                const u64 bits = m_Occupied[word];
                if (bits == ~u64(0)) continue;

                // Lowest zero bit = lowest set bit of the inverted word.
                const u64 freeBits = ~bits;
                const u64 lowest = freeBits & (~freeBits + u64(1));

                u32 bit = 0;
                while ((lowest >> bit) != u64(1)) ++bit;

                const u32 slot = word * 64u + bit;
                return (slot < m_Capacity) ? slot : kInvalidSlot;
            }
            return kInvalidSlot;
        }

        D3D12_CPU_DESCRIPTOR_HANDLE BindlessHeap::CpuHandle(u32 slot) const noexcept
        {
            D3D12_CPU_DESCRIPTOR_HANDLE handle = m_Heap->GetCPUDescriptorHandleForHeapStart();
            handle.ptr += static_cast<SIZE_T>(slot) * m_DescriptorSize;
            return handle;
        }

        D3D12_GPU_DESCRIPTOR_HANDLE BindlessHeap::GpuHandle(u32 slot) const noexcept
        {
            D3D12_GPU_DESCRIPTOR_HANDLE handle = m_Heap->GetGPUDescriptorHandleForHeapStart();
            handle.ptr += static_cast<UINT64>(slot) * m_DescriptorSize;
            return handle;
        }

        D3D12_GPU_DESCRIPTOR_HANDLE BindlessHeap::TableStart() const noexcept
        {
            if (m_Heap == nullptr) return D3D12_GPU_DESCRIPTOR_HANDLE{ 0 };
            return m_Heap->GetGPUDescriptorHandleForHeapStart();
        }

        void BindlessHeap::WriteRawSrv(u32 slot, ID3D12Resource* resource,
                                      u64 byteOffset, u64 sizeBytes) noexcept
        {
            if ((m_Device == nullptr) || (resource == nullptr) || (slot >= m_Capacity)) return;

            const u64 dwordCount = sizeBytes / 4u;
            if (dwordCount == 0) return;

            D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
            desc.Format = DXGI_FORMAT_R32_TYPELESS;              // raw view
            desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            desc.Buffer.FirstElement = static_cast<UINT>(byteOffset / 4u);
            desc.Buffer.NumElements = static_cast<UINT>(dwordCount);
            desc.Buffer.StructureByteStride = 0;
            desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;

            m_Device->CreateShaderResourceView(resource, &desc, CpuHandle(slot));
        }

        u32 BindlessHeap::CreateClearUav(ID3D12Resource* resource, u64 sizeBytes) noexcept
        {
            if ((m_Device == nullptr) || (resource == nullptr)) return kInvalidClearView;

            const u64 dwordCount = sizeBytes / 4u;
            if (dwordCount == 0) return kInvalidClearView;

            if (m_ClearHeap == nullptr)
            {
                D3D12_DESCRIPTOR_HEAP_DESC desc{};
                desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
                // The whole point: no D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE. A
                // shader-visible heap cannot be read by the CPU, and the clear needs a
                // descriptor the CPU can hand to the runtime (error #646 otherwise).
                desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
                desc.NumDescriptors = kMaxClearViews;
                desc.NodeMask = 0;

                if (FAILED(m_Device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&m_ClearHeap))) ||
                    (m_ClearHeap == nullptr))
                {
                    m_ClearHeap = nullptr;
                    return kInvalidClearView;
                }

                m_ClearDescriptorSize =
                    m_Device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }

            if (m_ClearViews >= kMaxClearViews) return kInvalidClearView;

            D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
            view.Format = DXGI_FORMAT_R32_TYPELESS;              // raw view
            view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            view.Buffer.FirstElement = 0;
            view.Buffer.NumElements = static_cast<UINT>(dwordCount);
            view.Buffer.StructureByteStride = 0;
            view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;

            const u32 clearIndex = m_ClearViews++;
            m_Device->CreateUnorderedAccessView(resource, nullptr, &view, ClearCpuHandle(clearIndex));
            return clearIndex;
        }

        D3D12_CPU_DESCRIPTOR_HANDLE BindlessHeap::ClearCpuHandle(u32 clearIndex) const noexcept
        {
            if ((m_ClearHeap == nullptr) || (clearIndex >= m_ClearViews))
            {
                return D3D12_CPU_DESCRIPTOR_HANDLE{ 0 };
            }

            D3D12_CPU_DESCRIPTOR_HANDLE handle = m_ClearHeap->GetCPUDescriptorHandleForHeapStart();
            handle.ptr += static_cast<SIZE_T>(clearIndex) * static_cast<SIZE_T>(m_ClearDescriptorSize);
            return handle;
        }

        u32 BindlessHeap::CreateRawBufferUav(const GpuBuffer& buffer) noexcept
        {
            if (!IsValid() || !buffer.IsValid()) return kInvalidSlot;

            const u64 dwordCount = buffer.Size() / 4u;
            if (dwordCount == 0) return kInvalidSlot;

            const u32 slot = FindFreeSlot();
            if (slot == kInvalidSlot) return kInvalidSlot;

            D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
            desc.Format = DXGI_FORMAT_R32_TYPELESS;              // raw view
            desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            desc.Buffer.FirstElement = 0;
            desc.Buffer.NumElements = static_cast<UINT>(dwordCount);
            desc.Buffer.StructureByteStride = 0;
            desc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;

            m_Device->CreateUnorderedAccessView(buffer.Resource(), nullptr, &desc, CpuHandle(slot));

            m_Occupied[slot >> 6] |= (u64(1) << (slot & 63u));
            ++m_Allocated;
            return slot;
        }

        u32 BindlessHeap::CreateRawBufferSrv(const GpuBuffer& buffer) noexcept
        {
            if (!IsValid() || !buffer.IsValid()) return kInvalidSlot;
            return CreateRawBufferSrv(buffer.Resource(), 0, buffer.Size());
        }

        u32 BindlessHeap::CreateRawBufferSrv(ID3D12Resource* resource, u64 byteOffset, u64 sizeBytes) noexcept
        {
            if (!IsValid() || (resource == nullptr)) return kInvalidSlot;
            if ((sizeBytes / 4u) == 0) return kInvalidSlot;
            if ((byteOffset % 4u) != 0) return kInvalidSlot;

            const u32 slot = FindFreeSlot();
            if (slot == kInvalidSlot) return kInvalidSlot;

            WriteRawSrv(slot, resource, byteOffset, sizeBytes);

            m_Occupied[slot >> 6] |= (u64(1) << (slot & 63u));
            ++m_Allocated;
            return slot;
        }

        void BindlessHeap::UpdateRawBufferSrv(u32 slot, ID3D12Resource* resource,
                                              u64 byteOffset, u64 sizeBytes) noexcept
        {
            if (slot == kInvalidSlot) return;
            if ((slot >= m_Capacity) || (m_Occupied[slot >> 6] & (u64(1) << (slot & 63u))) == 0) return;
            if ((byteOffset % 4u) != 0) return;

            WriteRawSrv(slot, resource, byteOffset, sizeBytes);
        }

        u32 BindlessHeap::CreateTextureSrv(ID3D12Resource* resource, DXGI_FORMAT format,
                                           u32 mostDetailedMip, u32 mipLevels) noexcept
        {
            if (!IsValid() || (resource == nullptr)) return kInvalidSlot;
            if ((mipLevels == 0u) || (format == DXGI_FORMAT_UNKNOWN)) return kInvalidSlot;

            const u32 slot = FindFreeSlot();
            if (slot == kInvalidSlot) return kInvalidSlot;

            D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
            desc.Format = format;
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            desc.Texture2D.MostDetailedMip = mostDetailedMip;
            desc.Texture2D.MipLevels = mipLevels;
            desc.Texture2D.PlaneSlice = 0;
            desc.Texture2D.ResourceMinLODClamp = 0.0f;

            m_Device->CreateShaderResourceView(resource, &desc, CpuHandle(slot));

            m_Occupied[slot >> 6] |= (u64(1) << (slot & 63u));
            ++m_Allocated;
            return slot;
        }

        u32 BindlessHeap::CreateTextureArraySrv(ID3D12Resource* resource, DXGI_FORMAT format,
                                                u32 arraySize, u32 mostDetailedMip,
                                                u32 mipLevels) noexcept
        {
            if (!IsValid() || (resource == nullptr)) return kInvalidSlot;
            if ((mipLevels == 0u) || (format == DXGI_FORMAT_UNKNOWN) || (arraySize == 0u))
            {
                return kInvalidSlot;
            }

            // The view must fit inside what the resource actually is: an array SRV over a
            // plain 2D texture (or past its last slice) is a silent misread at best, so it
            // is refused here rather than handed to the shader.
            const D3D12_RESOURCE_DESC resourceDesc = resource->GetDesc();
            if ((resourceDesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
                (resourceDesc.DepthOrArraySize < arraySize) ||
                ((mostDetailedMip + mipLevels) > resourceDesc.MipLevels))
            {
                return kInvalidSlot;
            }

            const u32 slot = FindFreeSlot();
            if (slot == kInvalidSlot) return kInvalidSlot;

            D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
            desc.Format = format;
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            desc.Texture2DArray.MostDetailedMip = mostDetailedMip;
            desc.Texture2DArray.MipLevels = mipLevels;
            desc.Texture2DArray.FirstArraySlice = 0;
            desc.Texture2DArray.ArraySize = arraySize;
            desc.Texture2DArray.PlaneSlice = 0;
            desc.Texture2DArray.ResourceMinLODClamp = 0.0f;

            m_Device->CreateShaderResourceView(resource, &desc, CpuHandle(slot));

            m_Occupied[slot >> 6] |= (u64(1) << (slot & 63u));
            ++m_Allocated;
            return slot;
        }

        u32 BindlessHeap::CreateTextureUav(ID3D12Resource* resource, DXGI_FORMAT format,
                                           u32 mipSlice) noexcept
        {
            if (!IsValid() || (resource == nullptr)) return kInvalidSlot;
            if (format == DXGI_FORMAT_UNKNOWN) return kInvalidSlot;

            const u32 slot = FindFreeSlot();
            if (slot == kInvalidSlot) return kInvalidSlot;

            D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
            desc.Format = format;
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            desc.Texture2D.MipSlice = mipSlice;
            desc.Texture2D.PlaneSlice = 0;

            m_Device->CreateUnorderedAccessView(resource, nullptr, &desc, CpuHandle(slot));

            m_Occupied[slot >> 6] |= (u64(1) << (slot & 63u));
            ++m_Allocated;
            return slot;
        }

        void BindlessHeap::UpdateTextureSrv(u32 slot, ID3D12Resource* resource,
                                           DXGI_FORMAT format) noexcept
        {
            if ((slot == kInvalidSlot) || (m_Device == nullptr) || (resource == nullptr)) return;
            if ((slot >= m_Capacity) || ((m_Occupied[slot >> 6] & (u64(1) << (slot & 63u))) == 0)) return;

            D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
            desc.Format = format;
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            desc.Texture2D.MostDetailedMip = 0;
            desc.Texture2D.MipLevels = 1;
            desc.Texture2D.PlaneSlice = 0;
            desc.Texture2D.ResourceMinLODClamp = 0.0f;

            m_Device->CreateShaderResourceView(resource, &desc, CpuHandle(slot));
        }

        void BindlessHeap::Release(u32 slot) noexcept
        {
            if (slot == kInvalidSlot) return;
            if ((slot >= m_Capacity) || (m_Occupied[slot >> 6] & (u64(1) << (slot & 63u))) == 0) return;

            m_Occupied[slot >> 6] &= ~(u64(1) << (slot & 63u));
            --m_Allocated;
        }

        void BindlessHeap::Bind(ID3D12GraphicsCommandList* commandList) const noexcept
        {
            if ((commandList == nullptr) || (m_Heap == nullptr)) return;

            ID3D12DescriptorHeap* heaps[] = { m_Heap };
            commandList->SetDescriptorHeaps(1, heaps);
        }
    }
}
