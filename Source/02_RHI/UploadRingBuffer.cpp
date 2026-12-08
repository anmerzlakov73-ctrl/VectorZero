#include "02_RHI/UploadRingBuffer.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")

//
// UploadRingBuffer.cpp - UPLOAD-heap ring with persistent mapping.
//
// The mapping is never undone between frames (Unmap is called once in Shutdown),
// which is legal for upload-heap resources as long as the CPU keeps a single
// writer and the GPU only ever reads. Segment bookkeeping is what keeps a
// still-in-flight frame from being overwritten by the one after it.
//

namespace VZ
{
    namespace Rhi
    {
        bool UploadRingBuffer::Initialize(ID3D12Device* device, u64 capacityBytes, const wchar_t* debugName) noexcept
        {
            Shutdown();

            if ((device == nullptr) || (capacityBytes == 0)) return false;

            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_UPLOAD;
            heap.CreationNodeMask = 1;
            heap.VisibleNodeMask = 1;

            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = capacityBytes;
            desc.Height = 1;
            desc.DepthOrArraySize = 1;
            desc.MipLevels = 1;
            desc.Format = DXGI_FORMAT_UNKNOWN;
            desc.SampleDesc.Count = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

            if (FAILED(device->CreateCommittedResource(&heap,
                                                       D3D12_HEAP_FLAG_NONE,
                                                       &desc,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ,
                                                       nullptr,
                                                       IID_PPV_ARGS(&m_Resource))))
            {
                return false;
            }
            if (debugName != nullptr) (void)m_Resource->SetName(debugName);

            // The CPU writes sequentially and never reads back: an empty read range
            // tells the driver not to bother with cache coherency for reads.
            const D3D12_RANGE readRange{ 0, 0 };
            void* mapped = nullptr;
            if (FAILED(m_Resource->Map(0, &readRange, &mapped)) || (mapped == nullptr))
            {
                m_Resource->Release();
                m_Resource = nullptr;
                return false;
            }

            m_Mapped = static_cast<u8*>(mapped);
            m_Capacity = capacityBytes;
            m_Head = 0;
            m_Tail = 0;
            m_ActiveSegment = 0;
            m_LiveSegments = 0;
            for (u32 i = 0; i < kFramesInFlight; ++i) m_Segments[i] = Segment{};
            return true;
        }

        void UploadRingBuffer::Shutdown() noexcept
        {
            if (m_Resource != nullptr)
            {
                if (m_Mapped != nullptr) m_Resource->Unmap(0, nullptr);
                m_Resource->Release();
                m_Resource = nullptr;
            }

            m_Mapped = nullptr;
            m_Capacity = 0;
            m_Head = 0;
            m_Tail = 0;
            m_ActiveSegment = 0;
            m_LiveSegments = 0;
            for (u32 i = 0; i < kFramesInFlight; ++i) m_Segments[i] = Segment{};
        }

        void UploadRingBuffer::BeginFrame(u64 completedFenceValue) noexcept
        {
            if (m_Mapped == nullptr) return;

            // The segment we are about to write into is the oldest live one; its
            // space can only be recycled once the GPU finished that frame.
            const u32 nextSegment = (m_ActiveSegment + 1u) % kFramesInFlight;
            Segment& target = m_Segments[nextSegment];

            if (target.Live && (target.FenceValue != 0) && (completedFenceValue >= target.FenceValue))
            {
                // Retire every completed segment, in submission order.
                for (u32 i = 0; i < kFramesInFlight; ++i)
                {
                    Segment& segment = m_Segments[i];
                    if (!segment.Live) continue;
                    if ((segment.FenceValue == 0) || (completedFenceValue < segment.FenceValue)) continue;
                    segment.Live = false;
                    if (segment.End > m_Tail) m_Tail = segment.End;
                    if (m_LiveSegments > 0) --m_LiveSegments;
                }
            }

            m_ActiveSegment = nextSegment;
            target.Begin = m_Head;
            target.End = m_Head;
            target.FenceValue = 0;
            target.Live = true;
            ++m_LiveSegments;
        }

        UploadRingBuffer::Allocation UploadRingBuffer::Allocate(u64 sizeBytes, u64 alignment) noexcept
        {
            Allocation allocation{};

            if ((m_Mapped == nullptr) || (sizeBytes == 0)) return allocation;
            if ((alignment == 0) || (alignment > m_Capacity)) return allocation;

            const u64 alignedHead = AlignUp(m_Head, alignment);

            if (alignedHead + sizeBytes > m_Capacity)
            {
                // Only safe to wrap when nothing is in flight any more.
                if (m_LiveSegments != 0) return allocation;
                m_Head = 0;
                m_Tail = 0;
                for (u32 i = 0; i < kFramesInFlight; ++i) m_Segments[i] = Segment{};

                const u64 wrappedHead = AlignUp(m_Head, alignment);
                if (wrappedHead + sizeBytes > m_Capacity) return allocation;

                allocation.Cpu = m_Mapped + wrappedHead;
                allocation.Gpu = m_Resource->GetGPUVirtualAddress() + wrappedHead;
                allocation.Size = sizeBytes;
                allocation.Offset = wrappedHead;
                m_Head = wrappedHead + sizeBytes;
                return allocation;
            }

            allocation.Cpu = m_Mapped + alignedHead;
            allocation.Gpu = m_Resource->GetGPUVirtualAddress() + alignedHead;
            allocation.Size = sizeBytes;
            allocation.Offset = alignedHead;
            m_Head = alignedHead + sizeBytes;
            return allocation;
        }

        void UploadRingBuffer::EndFrame(u64 fenceValueForCurrentFrame) noexcept
        {
            if (m_Mapped == nullptr) return;

            Segment& segment = m_Segments[m_ActiveSegment];
            segment.End = m_Head;
            segment.FenceValue = fenceValueForCurrentFrame;
        }
    }
}
