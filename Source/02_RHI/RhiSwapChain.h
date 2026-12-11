#pragma once

#include <cstdint>
#include <cstddef>
#include <d3d12.h>

//
// RhiSwapChain.h - flip-model swap chain, render targets and frame pacing.
//
// Created from an existing RhiDevice (factory + device + direct queue) and a
// native window handle:
//   * IDXGISwapChain4 with triple buffering (BufferCount = 3),
//     DXGI_SWAP_EFFECT_FLIP_DISCARD and DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
//     (only when DXGI reports tearing support);
//   * one RTV descriptor per back buffer in a non-shader-visible
//     ID3D12DescriptorHeap, plus a D32_FLOAT depth buffer (with its own DSV heap)
//     sized to the client area;
//   * per-frame command allocators + command lists, and an ID3D12Fence paired
//     with a CreateEventEx event for GPU/CPU synchronisation.
//
// Synchronisation is frame-paced, not pipeline-flushing: the CPU only waits when
// it is about to reuse a back buffer the GPU has not finished with, so up to
// kBufferCount frames can be in flight simultaneously.
//
// Header hygiene: the D3D12/DXGI interfaces are forward-declared only; every
// platform call (and <Windows.h>) stays in RhiSwapChain.cpp.
//

struct IDXGISwapChain4;
struct ID3D12Device;
struct ID3D12CommandQueue;
struct ID3D12Resource;
struct ID3D12DescriptorHeap;
struct ID3D12CommandAllocator;
struct ID3D12GraphicsCommandList;
struct ID3D12Fence;

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration is fine, so this
    // header stays self-contained).
    using i8  = std::int8_t;
    using u8  = std::uint8_t;
    using i16 = std::int16_t;
    using u16 = std::uint16_t;
    using i32 = std::int32_t;
    using u32 = std::uint32_t;
    using i64 = std::int64_t;
    using u64 = std::uint64_t;
    using f32 = float;
    using f64 = double;
    using usize = std::size_t;

    namespace Rhi
    {
        class RhiDevice;

        class RhiSwapChain
        {
        public:
            // Triple buffering.
            static constexpr u32 kBufferCount = 3;

            RhiSwapChain() noexcept = default;
            ~RhiSwapChain() noexcept { Shutdown(); }

            RhiSwapChain(const RhiSwapChain&) = delete;
            RhiSwapChain& operator=(const RhiSwapChain&) = delete;

            // windowHandle is the native HWND (see Window::NativeHandle()).
            bool Initialize(RhiDevice& device, void* windowHandle, u32 width, u32 height) noexcept;
            void Shutdown() noexcept;

            // Splits a frame in two halves so the renderer can record arbitrary
            // work in the middle.
            //
            // BeginFrame(): waits only for the back buffer being reused, resets
            // that frame's allocator/list, transitions PRESENT -> RENDER_TARGET,
            // binds RTV + DSV with a full-area viewport/scissor and clears both.
            // Returns nullptr when no frame can be started (already recording,
            // or the swap chain is invalid).
            ID3D12GraphicsCommandList* BeginFrame(const f32 clearColor[4]) noexcept;

            // Closes the list opened by BeginFrame(), restores the PRESENT
            // barrier, executes, presents and signals the frame fence.
            bool EndFrame() noexcept;

            // BeginFrame() + EndFrame(): clear-only frame, kept for the smoke
            // test path.
            bool ClearAndPresent(const f32 clearColor[4]) noexcept;

            // Flushes the queue and waits until the GPU is idle.
            void WaitForGpu() noexcept;

            bool IsValid() const noexcept { return m_SwapChain != nullptr; }

            // ---- why the last EndFrame() failed ------------------------------
            // A present failure used to be a bare `return false`, which the caller
            // could only report as "exit code 43". These accessors say which call
            // refused, with what HRESULT, and whether the GPU was lost.
            enum class FrameStage : u32
            {
                None = 0,
                Close,          // ID3D12GraphicsCommandList::Close
                Present,        // IDXGISwapChain::Present
                Signal,         // ID3D12CommandQueue::Signal
                Ok
            };

            FrameStage LastFrameStage() const noexcept { return m_LastFrameStage; }
            long       LastFrameResult() const noexcept { return m_LastFrameResult; }
            long       DeviceRemovedReason() const noexcept { return m_DeviceRemovedReason; }

            // DXGI_STATUS_OCCLUDED: the frame was submitted but Windows is not
            // showing it (covered, locked session, remote desktop). Not an error -
            // the loop should idle instead of spinning.
            bool IsOccluded() const noexcept { return m_Occluded; }

            // True once present switched to another mode because the preferred one
            // was refused (tearing present rejected, or no vblank to wait for).
            bool PresentFellBack() const noexcept { return m_PresentFellBack; }

            // Vsynchronised presentation (default). An automated one-frame run
            // turns this off: waiting for a vblank can block indefinitely when the
            // window is never composited (hidden window, headless session).
            void SetVsyncEnabled(bool enabled) noexcept;
            bool VsyncEnabled() const noexcept { return m_Vsync; }
            bool TearingSupported() const noexcept { return m_TearingSupported; }
            u32  Width() const noexcept { return m_Width; }
            u32  Height() const noexcept { return m_Height; }
            u32  CurrentFrameIndex() const noexcept { return m_FrameIndex; }

            IDXGISwapChain4* SwapChain() const noexcept { return m_SwapChain; }

            // The back buffer BeginFrame() is recording into. Only valid between
            // BeginFrame() and EndFrame(); used by the image self-check, which
            // copies it while it is still in RENDER_TARGET state.
            ID3D12Resource* CurrentBackBuffer() const noexcept
            {
                return (m_FrameIndex < kBufferCount) ? m_BackBuffers[m_FrameIndex] : nullptr;
            }
            ID3D12DescriptorHeap* RtvHeap() const noexcept { return m_RtvHeap; }
            ID3D12Resource* DepthBuffer() const noexcept { return m_DepthBuffer; }
            DXGI_FORMAT RenderTargetFormat() const noexcept { return DXGI_FORMAT_R8G8B8A8_UNORM; }
            DXGI_FORMAT DepthStencilFormat() const noexcept { return DXGI_FORMAT_D32_FLOAT; }
            bool IsRecordingFrame() const noexcept { return m_FrameRecording; }

            // Fence bookkeeping exposed for the upload ring: the value the last
            // EndFrame() signalled, and what the GPU has already completed.
            u64 LastSignalledFenceValue() const noexcept;
            u64 CompletedFenceValue() const noexcept;

            // Blocks until `fenceValue` is complete. True when it is (immediately,
            // when the GPU is already past it), false when the wait timed out or the
            // device is gone - a caller that is about to overwrite memory the GPU may
            // still be reading must treat false as "do not touch it". This is the
            // upload ring's only way to prove a window is free, so it is public.
            bool WaitForFenceValue(u64 fenceValue) noexcept;

            // How many waits actually blocked (the fence was not retired when asked).
            // The one number that says the CPU was ahead of the GPU: zero for a whole
            // run means the CPU never caught up and nothing contended.
            u32 FenceBlockCount() const noexcept { return m_FenceBlocks; }

        private:
            // Blocks until the GPU finished the frame that used back buffer
            // `frameIndex` (no-op when that buffer has no work pending). False when the
            // wait timed out: the slot cannot be reset and the frame must be refused.
            bool WaitForFrame(u32 frameIndex) noexcept;

            // Depth buffer + DSV heap for the current client area.
            bool CreateDepthBuffer(ID3D12Device* device, u32 width, u32 height) noexcept;

            // All COM objects below are owned by this class (released in
            // Shutdown()); the device and queue are borrowed from RhiDevice.
            ID3D12Device*           m_Device = nullptr;          // borrowed
            ID3D12CommandQueue*     m_CommandQueue = nullptr;    // borrowed
            IDXGISwapChain4*        m_SwapChain = nullptr;
            ID3D12DescriptorHeap*   m_RtvHeap = nullptr;
            ID3D12Resource*         m_BackBuffers[kBufferCount] = {};
            ID3D12CommandAllocator* m_CommandAllocators[kBufferCount] = {};
            ID3D12GraphicsCommandList* m_CommandLists[kBufferCount] = {};
            ID3D12Fence*            m_Fence = nullptr;
            void*                   m_FenceEvent = nullptr;      // HANDLE

            // Depth target (R32_TYPELESS, so the Hi-Z pass can view it as an SRV),
            // kept in DEPTH_WRITE except while the pyramid is copied out, so
            // no per-frame barrier is needed for it.
            ID3D12Resource*         m_DepthBuffer = nullptr;
            ID3D12DescriptorHeap*   m_DsvHeap = nullptr;
            bool                    m_FrameRecording = false;
            bool                    m_Vsync = true;

            u64 m_FenceValues[kBufferCount] = {};   // last signaled value per back buffer
            u64 m_NextFenceValue = 1;
            u32 m_FrameIndex = 0;
            u32 m_Width = 0;
            u32 m_Height = 0;
            u32 m_RtvDescriptorSize = 0;
            bool m_TearingSupported = false;

            FrameStage m_LastFrameStage = FrameStage::None;
            long       m_LastFrameResult = 0;
            long       m_DeviceRemovedReason = 0;
            bool       m_Occluded = false;
            bool       m_PresentFellBack = false;

            // Present parameters currently in use; changed when a mode is refused.
            u32        m_FenceBlocks = 0;
            UINT       m_PresentSyncInterval = 1;
            UINT       m_PresentFlags = 0;
        };
    }
}
