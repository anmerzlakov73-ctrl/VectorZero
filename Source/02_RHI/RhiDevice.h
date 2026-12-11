#pragma once

#include <cstdint>
#include <cstddef>

//
// RhiDevice.h - Direct3D 12 device bootstrap for the RHI layer.
//
// Responsibilities:
//   * create IDXGIFactory6 (with the debug layer + DXGI debug factory in _DEBUG);
//   * pick the high-performance adapter (DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
//     and fall back to the WARP software rasterizer when no hardware adapter can
//     be used (CI runners, VMs, headless machines);
//   * create ID3D12Device and the direct command queue
//     (D3D12_COMMAND_LIST_TYPE_DIRECT).
//
// Header hygiene: the DXGI/D3D12 interfaces are only forward-declared here, so
// this header includes neither <d3d12.h>/<dxgi1_6.h> nor <Windows.h>. Every
// platform call lives in RhiDevice.cpp; callers that need the real COM types
// include the DX headers themselves.
//

struct IDXGIFactory6;
struct ID3D12Device;
struct ID3D12CommandQueue;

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
        // What the device can actually do, as reported by CheckFeatureSupport.
        // The draw path is chosen from this instead of being assumed: bindless
        // through ResourceDescriptorHeap[] needs Shader Model 6.6 *and* resource
        // binding tier 3, while an unbounded descriptor table works from tier 2.
        struct DeviceCapabilities
        {
            u32  ShaderModelMajor = 5;
            u32  ShaderModelMinor = 1;
            u32  ResourceBindingTier = 1;       // 1, 2 or 3
            bool DirectHeapIndexing = false;    // ResourceDescriptorHeap[] (SM 6.6 + tier 3)
            bool DescriptorTable = false;       // unbounded SRV array (tier 2+)

            // D3D12_OPTIONS1. WaveOps is the one the culling pass cannot work without:
            // WaveActiveCountBits / WavePrefixCountBits / WaveIsFirstLane /
            // WaveReadLaneFirst are what make the append one atomic per wave instead of
            // one per thread. It is a *device* capability, not a shader-model one - a
            // device can advertise SM 6.0 and still answer FALSE here - so it is asked
            // for rather than assumed, and the wave width is reported because the
            // compaction is per wave, not per group: 32 and 64 both work, and the
            // numbers differ.
            bool WaveOps = false;
            u32  WaveLaneCountMin = 0;
            u32  WaveLaneCountMax = 0;
        };

        class RhiDevice
        {
        public:
            static constexpr u32 kAdapterNameLength = 128;

            RhiDevice() noexcept = default;
            ~RhiDevice() noexcept { Shutdown(); }

            RhiDevice(const RhiDevice&) = delete;
            RhiDevice& operator=(const RhiDevice&) = delete;

            // Creates the factory, adapter, device and direct command queue.
            // forceWarp skips hardware enumeration and goes straight to WARP
            // (useful for automated tests and for diagnosing driver issues).
            // gpuValidation turns on the debug layer's GPU-based validation, which
            // catches exactly what a WARP run cannot: out-of-range UAV access, reads of
            // uninitialised resources and barrier hazards, i.e. the class of bug that
            // hangs real hardware instead of drawing the wrong pixel.
            // `armDred` turns on Device Removed Extended Data (auto-breadcrumbs, page
            // fault reporting and breadcrumb context) *before* the device is created,
            // which is the only moment the runtime reads those settings. Debug builds
            // pass true; a release build passes it when the run asked for it (--dred),
            // because that is where a device removal is usually seen, and breadcrumbs
            // cost 2-5% of the frame - which is enough to hide a race that only shows
            // up at a few hundred frames per second.
            bool Initialize(bool forceWarp = false, bool gpuValidation = false,
                            bool armDred = false) noexcept;
            void Shutdown() noexcept;

            bool IsValid() const noexcept { return (m_Device != nullptr) && (m_CommandQueue != nullptr); }
            bool IsWarp() const noexcept { return m_IsWarp; }
            bool DebugLayerEnabled() const noexcept { return m_DebugLayer; }
            bool GpuValidationEnabled() const noexcept { return m_GpuValidation; }

            // Adapter description as reported by DXGI (WARP adapter when IsWarp()).
            const wchar_t* AdapterName() const noexcept { return m_AdapterName; }

            // Filled in by Initialize(); all false/1 until a device exists.
            const DeviceCapabilities& Capabilities() const noexcept { return m_Capabilities; }

            IDXGIFactory6* Factory() const noexcept { return m_Factory; }
            ID3D12Device* Device() const noexcept { return m_Device; }
            ID3D12CommandQueue* CommandQueue() const noexcept { return m_CommandQueue; }

            // Blocks until every submission on the direct queue has completed.
            void WaitForIdle() noexcept;

            // ---- Device Removed Extended Data (DRED) ---------------------------
            //
            // Called once the device is gone. Walks the auto-breadcrumbs and the
            // page-fault allocation list and writes them into the trace: which command
            // list, which command (dispatch/draw/copy) was executing, and - when the
            // removal was a fault - the virtual address plus the name of the allocation
            // whose page was not mapped. That is the difference between "the driver
            // reset" and "the triangle stream was read 200 MB past its end".
            //
            // Returns false when DRED is not available (OS older than Windows 10 1903,
            // or a release build with no debug interface): the caller then reports the
            // removal as before.
            bool ReportDeviceRemoval(const wchar_t* stage) noexcept;
            bool DeviceRemovedExtendedDataEnabled() const noexcept { return m_DredEnabled; }

        private:
            IDXGIFactory6*      m_Factory = nullptr;
            ID3D12Device*       m_Device = nullptr;
            ID3D12CommandQueue* m_CommandQueue = nullptr;
            bool                m_IsWarp = false;
            bool                m_DebugLayer = false;
            bool                m_GpuValidation = false;
            bool                m_DredEnabled = false;
            wchar_t             m_AdapterName[kAdapterNameLength] = {};
            DeviceCapabilities  m_Capabilities;

            // Asks the device for its shader model and resource binding tier.
            void QueryCapabilities() noexcept;
        };
    }
}
