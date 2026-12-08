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
        namespace
        {
            // Every window starts on a 256-byte boundary: that is the D3D12 constant
            // buffer alignment, and the largest alignment any per-frame traffic uses.
            constexpr u64 uploadAlignmentBytes = UploadRingBuffer::kDefaultAlignment;
        }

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
            m_WindowBytes = UploadRingWindow::WindowBytes(capacityBytes, kFramesInFlight,
                                                          uploadAlignmentBytes);
            m_SlotBase = 0;
            m_SlotUsed = 0;
            m_FrameOverflowed = false;
            m_ReusedInFlight = false;
            m_ActiveWindow = 0;
            for (u32 i = 0; i < kFramesInFlight; ++i) m_Windows[i] = Window{};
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
            m_WindowBytes = 0;
            m_SlotBase = 0;
            m_SlotUsed = 0;
            m_FrameOverflowed = false;
            m_ReusedInFlight = false;
            m_ActiveWindow = 0;
            for (u32 i = 0; i < kFramesInFlight; ++i) m_Windows[i] = Window{};
        }

        void UploadRingBuffer::BeginFrame(u64 completedFenceValue) noexcept
        {
            if (m_Mapped == nullptr) return;

            // One window per back buffer, rotating in lockstep with the swap chain:
            // the window we are about to write is the one the same back buffer used
            // kFramesInFlight frames ago, so its GPU work is done exactly when the
            // swap chain's own wait says so.
            m_ActiveWindow = (m_ActiveWindow + 1u) % kFramesInFlight;
            m_SlotBase = static_cast<u64>(m_ActiveWindow) * m_WindowBytes;
            m_SlotUsed = 0;
            m_FrameOverflowed = false;

            Window& window = m_Windows[m_ActiveWindow];
            m_ReusedInFlight = window.Live && (window.FenceValue != 0ull) &&
                               (completedFenceValue < window.FenceValue);

            window.FenceValue = 0;      // EndFrame() tags it with this frame's value
            window.Live = true;
        }

        UploadRingBuffer::Allocation UploadRingBuffer::Allocate(u64 sizeBytes, u64 alignment) noexcept
        {
            Allocation allocation{};

            if (m_Mapped == nullptr) return allocation;

            const u64 offsetInWindow = UploadRingWindow::Reserve(m_WindowBytes, m_SlotUsed,
                                                                sizeBytes, alignment);
            if (offsetInWindow == UploadRingWindow::kInvalidOffset)
            {
                // The frame is larger than capacity / kFramesInFlight. Say so once,
                // through FrameOverflowed(), instead of degrading over time.
                m_FrameOverflowed = true;
                return allocation;
            }

            const u64 offset = m_SlotBase + offsetInWindow;
            allocation.Cpu = m_Mapped + offset;
            allocation.Gpu = m_Resource->GetGPUVirtualAddress() + offset;
            allocation.Size = sizeBytes;
            allocation.Offset = offset;

            m_SlotUsed = offsetInWindow + sizeBytes;
            return allocation;
        }

        void UploadRingBuffer::EndFrame(u64 fenceValueForCurrentFrame) noexcept
        {
            if (m_Mapped == nullptr) return;

            Window& window = m_Windows[m_ActiveWindow];
            window.FenceValue = fenceValueForCurrentFrame;
        }
    }
}
