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
            m_WindowWaits = 0;
            m_WindowRejects = 0;
            m_ActiveWindow = 0;
            for (u32 i = 0; i < kFramesInFlight; ++i) m_Windows[i] = Window{};
        }

        bool UploadRingBuffer::BeginFrame(u32 frameSlot,
                                         u64 completedFenceValue,
                                         FenceWaiter waiter,
                                         void* waiterContext) noexcept
        {
            if (m_Mapped == nullptr) return false;

            // The window is the frame context's slot, not a counter of our own: the same
            // index selects the command allocator, the back buffer and the fence value
            // the GPU will signal for this frame. Rotating independently is how a ring
            // drifts from the swap chain and starts writing over a live window.
            m_ActiveWindow = frameSlot % kFramesInFlight;
            m_SlotBase = static_cast<u64>(m_ActiveWindow) * m_WindowBytes;
            m_SlotUsed = 0;
            m_FrameOverflowed = false;

            Window& window = m_Windows[m_ActiveWindow];

            // Its own fence decides, and it decides *before* a single byte is written.
            if (UploadRingWindow::NeedsWait(window.FenceValue, completedFenceValue))
            {
                // No waiter means the caller cannot prove the window is free. Refusing is
                // the only honest answer: writing would corrupt a frame that is still in
                // the GPU's queue, and the failure surfaces far away - a device removal
                // at Present, which is exactly the bug this exists to prevent.
                const bool freed = (waiter != nullptr) && waiter(waiterContext, window.FenceValue);
                if (freed) ++m_WindowWaits;
                if (!freed)
                {
                    ++m_WindowRejects;
                    return false;
                }
            }

            // Cleared *after* the window was proven free, never before: from here on the
            // window is only unsafe again once EndFrame() tags it with this frame's
            // fence value, and an untagged window is one whose work has not been
            // submitted yet.
            window.FenceValue = 0;
            return true;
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
