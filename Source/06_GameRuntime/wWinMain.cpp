#include <Windows.h>
#include "01_Core/Containers/FlatHashMap.h"
#include "01_Core/Containers/HandleArray.h"
#include "01_Core/Memory/ArenaAllocator.h"
#include "01_Core/Math/Matrix.h"
#include "01_Core/Platform/Input.h"
#include "01_Core/Platform/Window.h"
#include "01_Core/Telemetry/Timer.h"
#include "01_Core/Threading/JobSystem.h"
#include "02_RHI/RhiDevice.h"
#include "02_RHI/RhiSwapChain.h"

#include "06_GameRuntime/DemoRenderer.h"
#include "06_GameRuntime/FlyCamera.h"

namespace
{
    // ---- 01_Core smoke tests (return 0 on success, non-zero error code) ----

    // Payload of the HandleArray test.
    struct PooledObject
    {
        VZ::i32 Value;
        VZ::f32 Weight;
    };

    constexpr VZ::i32 kPoolItems = 512;
    constexpr VZ::u32 kMapEntries = 4096;

    // Backing store for every container below: one static block, no new/delete.
    alignas(64) VZ::u8 g_ArenaMemory[1024 * 1024];

    // Generational handles: recycling, staleness and dense storage.
    int RunHandleArrayTest(VZ::ArenaAllocator& arena)
    {
        using namespace VZ;

        HandleArray<PooledObject> pool;
        if (!pool.Initialize(&arena, 1024)) return 10;

        Handle handles[kPoolItems];
        for (i32 i = 0; i < kPoolItems; ++i)
        {
            PooledObject object;
            object.Value = i;
            object.Weight = static_cast<f32>(i) * 0.5f;

            handles[i] = pool.Add(object);
            if (!IsHandleValid(handles[i])) return 11;
        }
        if (pool.Count() != static_cast<u32>(kPoolItems)) return 12;

        // Dense storage: [Data(), Data() + Count()) is packed, no holes.
        const PooledObject* dense = pool.Data();
        i64 denseSum = 0;
        for (u32 i = 0; i < pool.Count(); ++i) denseSum += dense[i].Value;
        if (denseSum != ((static_cast<i64>(kPoolItems) * (kPoolItems - 1)) / 2)) return 13;

        // Drop every other object.
        for (i32 i = 0; i < kPoolItems; i += 2)
        {
            if (!pool.Remove(handles[i])) return 14;
        }
        if (pool.Count() != static_cast<u32>(kPoolItems / 2)) return 15;

        // The removed handles are now stale and must never resolve.
        for (i32 i = 0; i < kPoolItems; i += 2)
        {
            if (pool.Get(handles[i]) != nullptr) return 16;
            if (pool.Contains(handles[i])) return 17;
        }

        // Survivors keep their payload.
        for (i32 i = 1; i < kPoolItems; i += 2)
        {
            const PooledObject* object = pool.Get(handles[i]);
            if ((object == nullptr) || (object->Value != i)) return 18;
        }

        // Freed slots are recycled with a bumped generation, so the *old*
        // handles stay dead even though the slot is live again (no ABA).
        for (i32 i = 0; i < kPoolItems / 2; ++i)
        {
            PooledObject object;
            object.Value = -1 - i;
            object.Weight = 1.0f;

            const Handle handle = pool.Add(object);
            if (!IsHandleValid(handle)) return 19;
            if (pool.Get(handle) == nullptr) return 20;
            if (pool.Contains(handles[i * 2])) return 21;
        }
        if (pool.Count() != static_cast<u32>(kPoolItems)) return 22;

        // Dense index -> handle -> object round-trip.
        const Handle first = pool.HandleAt(0);
        const PooledObject* firstObject = pool.Get(first);
        if ((firstObject == nullptr) || (firstObject != pool.Data())) return 23;

        if (!pool.Remove(first)) return 24;
        if (pool.Get(first) != nullptr) return 25;

        pool.Reset();
        if (pool.Count() != 0) return 26;
        if (pool.Get(handles[1]) != nullptr) return 27;    // Reset invalidates everything

        return 0;
    }

    // Open-addressing map: growth/rehash, overwrite, tombstones, iteration.
    int RunFlatHashMapTest(VZ::ArenaAllocator& arena)
    {
        using namespace VZ;

        FlatHashMap<u32, u32> map;
        if (!map.Initialize(&arena, 64)) return 30;

        // i * 0x9E3779B1 is a bijection on u32 (odd multiplier), so all keys are
        // distinct and the table has to grow well past its initial capacity.
        for (u32 i = 0; i < kMapEntries; ++i)
        {
            if (!map.Insert(i * 2654435761u, i)) return 31;
        }
        if (map.Count() != kMapEntries) return 32;
        if (map.Capacity() < kMapEntries) return 33;            // must have grown

        for (u32 i = 0; i < kMapEntries; ++i)
        {
            const u32* value = map.Find(i * 2654435761u);
            if ((value == nullptr) || (*value != i)) return 34;
        }
        if (map.Contains(2u)) return 35;                        // all stored keys are odd

        // Overwriting must not add an entry.
        if (!map.Insert(1u * 2654435761u, 777u)) return 36;
        const u32* overwritten = map.Find(2654435761u);
        if ((overwritten == nullptr) || (*overwritten != 777u)) return 37;
        if (map.Count() != kMapEntries) return 38;

        // Remove half of the entries: lookups must still traverse tombstones.
        for (u32 i = 0; i < kMapEntries; i += 2)
        {
            if (!map.Remove(i * 2654435761u)) return 39;
        }
        if (map.Count() != (kMapEntries / 2)) return 40;
        if (map.Tombstones() == 0) return 41;

        for (u32 i = 0; i < kMapEntries; i += 2)
        {
            if (map.Find(i * 2654435761u) != nullptr) return 42;
        }
        for (u32 i = 1; i < kMapEntries; i += 2)
        {
            const u32 expected = (i == 1) ? 777u : i;   // i == 1 was overwritten above
            const u32* value = map.Find(i * 2654435761u);
            if ((value == nullptr) || (*value != expected)) return 43;
        }

        // Iteration visits exactly the live entries: values are 1, 3, ..., 4095
        // with the entry for key 0x9E3779B1 overwritten to 777.
        u64 sum = 0;
        map.ForEach([&sum](const u32& key, const u32& value)
        {
            (void)key;
            sum += value;
        });
        if (sum != (4195080ull)) return 44;                      // 2048^2 - 1 + 777

        map.Clear();
        if (map.Count() != 0) return 45;
        if (map.Tombstones() != 0) return 46;
        if (map.Find(2654435761u) != nullptr) return 47;

        return 0;
    }

    // Wall clock (QueryPerformanceCounter) + CPU cycle counter (__rdtsc).
    int RunTimerTest()
    {
        using namespace VZ;

        if (Timer::TicksPerSecond() == 0) return 50;
        if (!Timer::IsHighResolution()) return 51;

        const u64 startTicks = Timer::NowTicks();
        if (startTicks == 0) return 52;

        Timer stopwatch;
        stopwatch.Start();

        CpuTimer cycles;
        cycles.Start();

        // volatile keeps the loop alive; plain assignment (not +=) because
        // compound assignment on a volatile is deprecated in C++20.
        volatile f64 accumulator = 0.0;
        for (i32 i = 0; i < 100000; ++i)
        {
            accumulator = accumulator + (static_cast<f64>(i) * 0.25);
        }

        const f64 elapsedSeconds = stopwatch.ElapsedSeconds();
        const f64 elapsedMilliseconds = stopwatch.ElapsedMilliseconds();
        const u64 elapsedCycles = cycles.ElapsedCycles();
        const f64 restartSeconds = stopwatch.RestartSeconds();
        const u64 restartCycles = cycles.RestartCycles();

        if (Timer::NowTicks() < startTicks) return 53;           // monotonic
        if (!(elapsedSeconds > 0.0)) return 54;
        if (elapsedSeconds > 60.0) return 55;                    // sanity: not minutes
        if (!(elapsedMilliseconds > 0.0)) return 56;
        if (elapsedCycles == 0) return 57;
        if (elapsedCycles > 100000000000ull) return 58;          // sanity bound
        if (!(restartSeconds >= 0.0)) return 59;
        if (restartCycles > 100000000000ull) return 60;
        if (Timer::TicksToSeconds(Timer::TicksPerSecond()) != 1.0) return 61;
        if (!(Timer::SecondsToTicks(1.0) > 0.0)) return 62;

        (void)accumulator;
        return 0;
    }
}

int WINAPI wWinMain(
    _In_ HINSTANCE hInstance,
    _In_opt_ HINSTANCE hPrevInstance,
    _In_ PWSTR pCmdLine,
    _In_ int nCmdShow)
{
    (void)hInstance;
    (void)hPrevInstance;
    (void)pCmdLine;
    (void)nCmdShow;

    using namespace VZ;

    // --- JobSystem smoke test -------------------------------------------------
    // Dispatch N jobs, each incrementing a shared atomic counter and releasing a
    // JobCounter. After Wait() the counter must be exactly N with zero lost
    // updates (validates the lock-free queue + worker pool end to end).
    if (!JobSystem::Initialize())
        return 1;

    constexpr i32 kJobCount = 20000;
    VZ_CACHE_ALIGN i32 sharedSum = 0;
    JobCounter counter;
    counter.Add(kJobCount);

    for (i32 i = 0; i < kJobCount; ++i)
    {
        Job job;
        job.Function = [](void* data) {
            VZ::i32* p = static_cast<VZ::i32*>(data);
            VZ::AtomicFetchAdd(p, 1);
        };
        job.Data = &sharedSum;
        job.Counter = &counter;
        JobSystem::Submit(job);
    }

    counter.Wait();
    JobSystem::Shutdown();

    if (sharedSum != kJobCount) return 2;        // lost update / race detected
    if (JobSystem::IsInitialized()) return 3;    // Shutdown did not complete

    // --- Containers + Telemetry smoke test ------------------------------------
    // One arena feeds both containers; it owns no memory itself and is never
    // new/delete'd - the static block above is the whole backing store.
    ArenaAllocator arena(g_ArenaMemory, sizeof(g_ArenaMemory));
    if (!arena.IsInitialized()) return 4;

    if (const int result = RunHandleArrayTest(arena); result != 0) return result;
    if (const int result = RunFlatHashMapTest(arena); result != 0) return result;
    if (const int result = RunTimerTest(); result != 0) return result;

    if (!arena.Owns(g_ArenaMemory)) return 5;

    // --- Platform window + DirectX 12 render loop -----------------------------
    // The real runtime: a 1280x720 window driving a bindless, vertex-pulling
    // pipeline that draws a spinning cube, with a free-flying camera controlled
    // by WASD/QE + the mouse (Raw Input). Closes on Escape or the title bar X.
    VZ::WindowDesc windowDesc;
    windowDesc.Title = L"VectorZero - bindless DX12 cube (WASD/QE + mouse, Esc to quit)";
    windowDesc.Width = 1280;
    windowDesc.Height = 720;

    VZ::Window window;
    if (!window.Create(windowDesc)) return 40;

    // Input needs the HWND for Raw Input, and the window forwards every message
    // to it (keyboard, mouse buttons, WM_INPUT).
    VZ::Input input;
    if (!input.Initialize(window.NativeHandle()))
    {
        window.Destroy();
        return 44;
    }
    window.AttachInput(&input);
    input.SetMouseLook(true);          // hide the cursor, keep it on the window

    Rhi::RhiDevice rhiDevice;
    if (!rhiDevice.Initialize())                       // hardware GPU, else WARP
    {
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 41;
    }

    Rhi::RhiSwapChain swapChain;
    if (!swapChain.Initialize(rhiDevice, window.NativeHandle(), window.ClientWidth(), window.ClientHeight()))
    {
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 42;
    }

    VZ::DemoRenderer renderer;
    if (!renderer.Initialize(rhiDevice, swapChain))
    {
        swapChain.WaitForGpu();
        swapChain.Shutdown();
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 45;
    }

    VZ::FlyCameraDesc cameraDesc;
    cameraDesc.Position = VZ::Vec3(0.0f, 0.9f, -4.5f);
    cameraDesc.MoveSpeed = 4.0f;

    VZ::FlyCamera camera;
    camera.Initialize(cameraDesc);

    VZ::Timer frameTimer;
    frameTimer.Start();

    const f32 clearColor[4] = { 0.04f, 0.05f, 0.07f, 1.0f };   // dark blue-grey
    f32 cubeAngle = 0.0f;
    bool presented = true;

    while (window.PumpMessages())
    {
        // Minimised or zero-sized client area: nothing to present, do not spin.
        if (window.IsMinimized() || (window.ClientWidth() == 0u) || (window.ClientHeight() == 0u))
        {
            Sleep(16);
            continue;
        }

        // Clamp the delta: a debugging breakpoint or a window drag must not
        // teleport the camera across the map.
        const f32 deltaSeconds = VZ::Math::Clamp(static_cast<f32>(frameTimer.RestartSeconds()), 0.0f, 0.1f);

        camera.Update(input, deltaSeconds);

        const f32 aspect = static_cast<f32>(window.ClientWidth()) / static_cast<f32>(window.ClientHeight());
        const VZ::Mat4 viewProjection = camera.ViewProjection(aspect);

        cubeAngle += deltaSeconds * 0.6f;              // one revolution per ~10s
        const VZ::Mat4 world = VZ::Mat4::RotationY(cubeAngle) * VZ::Mat4::RotationX(cubeAngle * 0.35f);

        VZ::DemoRenderer::FrameMatrices matrices{};
        for (VZ::u32 i = 0; i < 16u; ++i)
        {
            matrices.ViewProjection[i] = viewProjection.m[i];
            matrices.World[i] = world.m[i];
        }

        if (!renderer.RenderFrame(clearColor, matrices))
        {
            presented = false;
            break;
        }

        // Consume this frame's edges / mouse deltas (see Input.h protocol).
        input.EndFrame();
    }

    renderer.Shutdown();
    swapChain.WaitForGpu();     // flush before tearing the objects down
    swapChain.Shutdown();
    rhiDevice.Shutdown();
    input.SetMouseLook(false);
    window.AttachInput(nullptr);
    input.Shutdown();
    window.Destroy();

    return presented ? 0 : 43;
}
