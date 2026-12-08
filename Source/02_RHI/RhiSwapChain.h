#pragma once

#include <cstdint>
#include <cstddef>

//
// RhiSwapChain.h - flip-model swap chain, render targets and frame pacing.
//
// Created from an existing RhiDevice (factory + device + direct queue) and a
// native window handle:
//   * IDXGISwapChain4 with triple buffering (BufferCount = 3),
//     DXGI_SWAP_EFFECT_FLIP_DISCARD and DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
//     (only when DXGI reports tearing support);
//   * one RTV descriptor per back buffer in a non-shader-visible
//     ID3D12DescriptorHeap;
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

            // Records a clear of the current back buffer (with the required
            // PRESENT -> RENDER_TARGET -> PRESENT barriers), executes it and
            // presents. Waits only for the back buffer being reused.
            bool ClearAndPresent(const f32 clearColor[4]) noexcept;

            // Flushes the queue and waits until the GPU is idle.
            void WaitForGpu() noexcept;

            bool IsValid() const noexcept { return m_SwapChain != nullptr; }
            bool TearingSupported() const noexcept { return m_TearingSupported; }
            u32  Width() const noexcept { return m_Width; }
            u32  Height() const noexcept { return m_Height; }
            u32  CurrentFrameIndex() const noexcept { return m_FrameIndex; }

            IDXGISwapChain4* SwapChain() const noexcept { return m_SwapChain; }
            ID3D12DescriptorHeap* RtvHeap() const noexcept { return m_RtvHeap; }

        private:
            // Blocks until the GPU finished the frame that used back buffer
            // `frameIndex` (no-op when that buffer has no work pending).
            void WaitForFrame(u32 frameIndex) noexcept;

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

            u64 m_FenceValues[kBufferCount] = {};   // last signaled value per back buffer
            u64 m_NextFenceValue = 1;
            u32 m_FrameIndex = 0;
            u32 m_Width = 0;
            u32 m_Height = 0;
            u32 m_RtvDescriptorSize = 0;
            bool m_TearingSupported = false;
        };
    }
}
