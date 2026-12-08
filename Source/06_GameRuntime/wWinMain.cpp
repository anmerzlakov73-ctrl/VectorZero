#include <Windows.h>
#include <new>          // placement new: the renderer is constructed in arena memory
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
#include "01_Core/Diagnostics/StartupTrace.h"
#include "03_Renderer/RenderCamera.h"

namespace
{
    // ---- Launch options ------------------------------------------------------
    // The default launch has to be a playable application: a visible window that
    // renders until the user closes it. Anything that exits earlier is opt-in.
    struct LaunchOptions
    {
        bool SmokeTest = false;         // --smoke: present one frame, then exit 0
        bool ForceDescriptorTable = false;  // --descriptor-table: portable bindless path
        bool ForceWarp = false;             // --warp: software rasterizer (driver triage)
        VZ::u32 SmokeFrameCount = 1;
    };

    // Case-insensitive comparison of a fixed number of wide characters. Avoids
    // <cwchar>/_wcsicmp so nothing platform-specific leaks into the entry point.
    bool EqualsNoCase(const wchar_t* left, const wchar_t* right, VZ::usize count) noexcept
    {
        for (VZ::usize i = 0; i < count; ++i)
        {
            wchar_t a = left[i];
            wchar_t b = right[i];
            if ((a >= L'A') && (a <= L'Z')) a = static_cast<wchar_t>(a - L'A' + L'a');
            if ((b >= L'A') && (b <= L'Z')) b = static_cast<wchar_t>(b - L'A' + L'a');
            if (a != b) return false;
        }
        return true;
    }

    // True when `commandLine` contains `argument` as a whole token.
    bool HasArgument(const wchar_t* commandLine, const wchar_t* argument) noexcept
    {
        if ((commandLine == nullptr) || (argument == nullptr) || (*argument == L'\0')) return false;

        VZ::usize argumentLength = 0;
        while (argument[argumentLength] != L'\0') ++argumentLength;

        for (VZ::usize i = 0; commandLine[i] != L'\0'; ++i)
        {
            const bool atBoundary = (i == 0)
                || (commandLine[i - 1] == L' ')
                || (commandLine[i - 1] == L'\t')
                || (commandLine[i - 1] == L'"');
            if (!atBoundary) continue;
            if (!EqualsNoCase(&commandLine[i], argument, argumentLength)) continue;

            const wchar_t next = commandLine[i + argumentLength];
            if ((next == L'\0') || (next == L' ') || (next == L'\t') || (next == L'"')) return true;
        }
        return false;
    }

    // Reads the digits after `--frames `; 0 means "not given".
    VZ::u32 ParseFrameCount(const wchar_t* commandLine, bool smokeAlready) noexcept
    {
        if (commandLine == nullptr) return 0u;

        for (const wchar_t* cursor = commandLine; *cursor != L'\0'; ++cursor)
        {
            const wchar_t* name = L"--frames";
            VZ::u32 match = 0;
            while ((name[match] != L'\0') && (cursor[match] == name[match])) ++match;
            if (name[match] != L'\0') continue;

            const wchar_t* digits = cursor + match;
            while ((*digits == L' ') || (*digits == L'=')) ++digits;
            if ((*digits < L'0') || (*digits > L'9')) continue;

            VZ::u32 value = 0;
            while ((*digits >= L'0') && (*digits <= L'9'))
            {
                value = (value * 10u) + static_cast<VZ::u32>(*digits - L'0');
                if (value > 100000u) return 100000u;      // a typo must not hang CI
                ++digits;
            }
            return (value == 0u) ? 1u : value;
        }
        (void)smokeAlready;
        return 0u;
    }

    LaunchOptions ParseLaunchOptions(const wchar_t* commandLine) noexcept
    {
        LaunchOptions options;
        options.SmokeTest = HasArgument(commandLine, L"--smoke");
        // Forces the portable bindless path (unbounded SRV descriptor table): the
        // way to reproduce a machine without SM 6.6 heap indexing on one that has it.
        options.ForceDescriptorTable = HasArgument(commandLine, L"--descriptor-table");
        // WARP is the software rasterizer: the way to tell a driver problem from an
        // engine problem without a second machine.
        options.ForceWarp = HasArgument(commandLine, L"--warp");

        // --frames N: present N frames instead of one and exit. This exists because
        // a one-frame smoke test cannot see a lifetime bug: the upload ring used to
        // die on frame 26, and every check in CI passed because it only ever ran
        // frame 1. Anything that "works at first" needs a run longer than first.
        options.SmokeFrameCount = ParseFrameCount(commandLine, options.SmokeTest);
        if (options.SmokeFrameCount > 1u) options.SmokeTest = true;
        return options;
    }

    // ---- Startup diagnostics ------------------------------------------------
    // A /SUBSYSTEM:WINDOWS process has no console, so a failure would otherwise be
    // a silent non-zero exit. These helpers make the reason visible: an error box
    // for the interactive run and OutputDebugString for everyone (the VS Output
    // window shows it). The dialog is suppressed for --smoke, where a modal box
    // would hang an automated run.
    void AppendText(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, const wchar_t* text) noexcept
    {
        if ((buffer == nullptr) || (text == nullptr) || (capacity == 0u)) return;
        for (VZ::u32 i = 0; (text[i] != L'\0') && ((length + 1u) < capacity); ++i) buffer[length++] = text[i];
        buffer[length] = L'\0';
    }

    // The D3D12 validator speaks ASCII; the dialog speaks UTF-16.
    void AppendAscii(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, const char* text) noexcept
    {
        if ((buffer == nullptr) || (text == nullptr) || (capacity == 0u)) return;
        for (VZ::u32 i = 0; (text[i] != '\0') && ((length + 1u) < capacity); ++i)
        {
            const unsigned char character = static_cast<unsigned char>(text[i]);
            buffer[length++] = static_cast<wchar_t>(character < 0x80u ? character : '?');
        }
        buffer[length] = L'\0';
    }

    void AppendUnsigned(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::u32 value) noexcept
    {
        wchar_t digits[10] = {};
        VZ::u32 count = 0;
        do
        {
            digits[count] = static_cast<wchar_t>(L'0' + static_cast<wchar_t>(value % 10u));
            ++count;
            value /= 10u;
        }
        while ((value != 0u) && (count < 10u));

        while ((count > 0u) && ((length + 1u) < capacity))
        {
            --count;
            buffer[length] = digits[count];
            ++length;
        }
        buffer[length] = L'\0';
    }

    void AppendSigned(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::i32 value) noexcept
    {
        if (value < 0)
        {
            AppendText(buffer, capacity, length, L"-");
            AppendUnsigned(buffer, capacity, length, static_cast<VZ::u32>(-static_cast<VZ::i64>(value)));
        }
        else
        {
            AppendUnsigned(buffer, capacity, length, static_cast<VZ::u32>(value));
        }
    }


    // Thousands-separated integer ("10,000"), because the object count is the
    // number the whole architecture is about and 10000 reads as a mistake.
    void AppendGrouped(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::u32 value) noexcept
    {
        wchar_t digits[16] = {};
        VZ::u32 count = 0;
        do
        {
            digits[count] = static_cast<wchar_t>(L'0' + static_cast<wchar_t>(value % 10u));
            ++count;
            value /= 10u;
        }
        while ((value != 0u) && (count < 16u));

        while (count > 0u)
        {
            --count;

            // One character at a time: digits[] has no NUL between its entries, so
            // appending &digits[count] would append every digit that follows it.
            const wchar_t digit[2] = { digits[count], L'\0' };
            AppendText(buffer, capacity, length, digit);

            if ((count > 0u) && ((count % 3u) == 0u)) AppendText(buffer, capacity, length, L",");
        }
    }

    // One decimal place without <cstdio>: "0.35".
    void AppendFixed2(wchar_t* buffer, VZ::u32 capacity, VZ::u32& length, VZ::f32 value) noexcept
    {
        if (value < 0.0f) value = 0.0f;
        if (value > 99999.0f) value = 99999.0f;

        const VZ::u32 scaled = static_cast<VZ::u32>(value * 100.0f + 0.5f);
        AppendUnsigned(buffer, capacity, length, scaled / 100u);
        AppendText(buffer, capacity, length, L".");
        const VZ::u32 fraction = scaled % 100u;
        if (fraction < 10u) AppendText(buffer, capacity, length, L"0");
        AppendUnsigned(buffer, capacity, length, fraction);
    }

    // The window title is the telemetry channel: a /SUBSYSTEM:WINDOWS process has
    // no console, so the frame budget has to be readable in the one place a user
    // always has - the title bar.
    //
    //   VectorZero | 10,000 objects | 1 indirect draw | 0.35 ms | 2857 fps | 1,204 visible
    void BuildTelemetry(wchar_t* buffer, VZ::u32 capacity,
                        VZ::f32 frameMilliseconds,
                        VZ::u32 objectCount,
                        VZ::u32 drawCount,
                        VZ::u32 visibleCount,
                        bool visibleKnown) noexcept
    {
        VZ::u32 length = 0;
        if ((buffer == nullptr) || (capacity == 0u)) return;

        buffer[0] = L'\0';
        AppendText(buffer, capacity, length, L"VectorZero | ");
        AppendGrouped(buffer, capacity, length, objectCount);
        AppendText(buffer, capacity, length, L" objects | ");
        AppendUnsigned(buffer, capacity, length, drawCount);
        AppendText(buffer, capacity, length, (drawCount == 1u) ? L" indirect draw | " : L" indirect draws | ");
        AppendFixed2(buffer, capacity, length, frameMilliseconds);
        AppendText(buffer, capacity, length, L" ms");

        if (frameMilliseconds > 0.0f)
        {
            AppendText(buffer, capacity, length, L" | ");
            AppendUnsigned(buffer, capacity, length,
                           static_cast<VZ::u32>((1000.0f / frameMilliseconds) + 0.5f));
            AppendText(buffer, capacity, length, L" fps");
        }

        if (visibleKnown)
        {
            AppendText(buffer, capacity, length, L" | ");
            AppendGrouped(buffer, capacity, length, visibleCount);
            AppendText(buffer, capacity, length, L" visible");
        }
    }

    // Reports a startup/render failure: always to the debugger, and as a message
    // box in the interactive run.
    void ReportFatal(const wchar_t* stage,
                     VZ::i32 code,
                     bool showDialog,
                     const char* detail = nullptr) noexcept
    {
        VZ::StartupTrace::Write(L"VectorZero: FAILED ");
        VZ::StartupTrace::Write(stage);
        VZ::StartupTrace::Write(L"\n");
        if ((detail != nullptr) && (detail[0] != '\0'))
        {
            VZ::StartupTrace::Write(L"  D3D12: ");
            VZ::StartupTrace::WriteAscii(detail);
            VZ::StartupTrace::Write(L"\n");
        }

        if (!showDialog) return;

        wchar_t message[1024] = {};
        VZ::u32 length = 0;
        AppendText(message, 1024, length, L"VectorZero could not start the render loop.\r\n\r\nStage: ");
        AppendText(message, 1024, length, stage);
        AppendText(message, 1024, length, L"\r\nExit code: ");
        AppendSigned(message, 1024, length, code);
        if ((detail != nullptr) && (detail[0] != '\0'))
        {
            AppendText(message, 1024, length, L"\r\n\r\nDirect3D 12 says:\r\n");
            AppendAscii(message, 1024, length, detail);
        }
        AppendText(message, 1024, length, L"\r\n\r\nThe Output window of the debugger carries the same information.");
        (void)MessageBoxW(nullptr, message, L"VectorZero", MB_OK | MB_ICONERROR);
    }

    // ---- 01_Core smoke tests (return 0 on success, non-zero error code) ----

    // Payload of the HandleArray test.
    struct PooledObject
    {
        VZ::i32 Value;
        VZ::f32 Weight;
    };

    constexpr VZ::i32 kPoolItems = 512;
    constexpr VZ::u32 kMapEntries = 4096;

    // Backing store for every container below *and* for the renderer itself: one
    // static block, no new/delete, no large stack frames. The renderer is the big
    // tenant (its scene table alone is 160 KiB, i.e. exactly what C6262 flags), so
    // the block is sized to hold the container tests plus a whole DemoRenderer with
    // room to spare.
    alignas(64) VZ::u8 g_ArenaMemory[2 * 1024 * 1024];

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
    // Installed before anything else: the trace file and the crash filter are
    // what make a headless launch diagnosable at all.
    VZ::StartupTrace::SetLogFileFromEnvironment();
    VZ::StartupTrace::InstallCrashHandler();
    VZ::StartupTrace::Write(L"VectorZero: winmain entered\n");
    (void)hInstance;
    (void)hPrevInstance;
    (void)pCmdLine;
    (void)nCmdShow;

    using namespace VZ;

    // --- JobSystem smoke test -------------------------------------------------
    // Dispatch N jobs, each incrementing a shared atomic counter and releasing a
    // JobCounter. After Wait() the counter must be exactly N with zero lost
    // updates (validates the lock-free queue + worker pool end to end).
    VZ::StartupTrace::Write(L"selftest: job system\n");
    if (!JobSystem::Initialize())
        return 1;

    constexpr i32 kJobCount = 20000;
    VZ_CACHE_ALIGN i32 sharedSum = 0;
    JobCounter counter;
    counter.Add(kJobCount);

    // The queue is bounded (4096 slots), so a tight submit loop outruns the
    // workers on a small machine and Submit reports "full". Retrying is the
    // documented backpressure path - dropping the submission would leave the
    // counter (already armed with kJobCount) waiting for a job that never runs.
    constexpr i64 kSubmitSpinBudget = 200000000;
    i64 submitSpins = 0;

    for (i32 i = 0; i < kJobCount; ++i)
    {
        Job job;
        job.Function = [](void* data) {
            VZ::i32* p = static_cast<VZ::i32*>(data);
            VZ::AtomicFetchAdd(p, 1);
        };
        job.Data = &sharedSum;
        job.Counter = &counter;

        while (!JobSystem::Submit(job))
        {
            if (++submitSpins > kSubmitSpinBudget) return 6;   // pool is not draining
            YieldProcessor();
            if ((submitSpins & 0xFF) == 0) SwitchToThread();
        }
    }

    counter.Wait();
    JobSystem::Shutdown();

    if (sharedSum != kJobCount) return 2;        // lost update / race detected
    if (JobSystem::IsInitialized()) return 3;    // Shutdown did not complete

    // --- Containers + Telemetry smoke test ------------------------------------
    // One arena feeds both containers; it owns no memory itself and is never
    // new/delete'd - the static block above is the whole backing store.
    VZ::StartupTrace::Write(L"selftest: containers and telemetry\n");
    ArenaAllocator arena(g_ArenaMemory, sizeof(g_ArenaMemory));
    if (!arena.IsInitialized()) return 4;

    if (const int result = RunHandleArrayTest(arena); result != 0) return result;
    if (const int result = RunFlatHashMapTest(arena); result != 0) return result;
    if (const int result = RunTimerTest(); result != 0) return result;

    if (!arena.Owns(g_ArenaMemory)) return 5;

    // --- Launch options -------------------------------------------------------
    // No arguments: a visible window running the bindless vertex-pulling cube
    // until the user closes it. `--smoke`: one frame, no window on screen, exit 0
    // - the automation path (and the only way to leave the loop early).
    const LaunchOptions options = ParseLaunchOptions(pCmdLine);
    const bool interactive = !options.SmokeTest;

    // --- Platform window + DirectX 12 render loop -----------------------------
    VZ::WindowDesc windowDesc;
    windowDesc.Title = L"VectorZero - bindless DX12 cube (WASD/QE + mouse, Esc to quit)";
    windowDesc.Width = 1280;
    windowDesc.Height = 720;
    windowDesc.Visible = interactive;      // --smoke still needs an HWND, not a visible window

    VZ::StartupTrace::Write(L"selftest: done\n");
    VZ::StartupTrace::Write(L"VectorZero: creating the window\n");
    VZ::Window window;
    if (!window.Create(windowDesc))
    {
        ReportFatal(L"window creation (RegisterClassExW / CreateWindowExW)", 40, interactive);
        return 40;
    }

    // The whole point of the default launch: a window the user can see. CI asserts
    // this line, so "it exited without showing anything" cannot come back silently.
    VZ::StartupTrace::Write(window.IsVisible() ? L"window: visible\n" : L"window: NOT visible\n");

    // Input needs the HWND for Raw Input, and the window forwards every message
    // to it (keyboard, mouse buttons, WM_INPUT).
    VZ::Input input;
    if (!input.Initialize(window.NativeHandle()))
    {
        ReportFatal(L"input initialisation (Raw Input registration)", 44, interactive);
        window.Destroy();
        return 44;
    }
    window.AttachInput(&input);
    if (interactive) input.SetMouseLook(true);     // hide the cursor, keep it on the window

    VZ::StartupTrace::Write(L"VectorZero: creating the D3D12 device\n");
    Rhi::RhiDevice rhiDevice;
    if (options.ForceWarp) VZ::StartupTrace::Write(L"VectorZero: --warp, software rasterizer\n");
    if (!rhiDevice.Initialize(options.ForceWarp))  // hardware GPU, else WARP
    {
        ReportFatal(L"Direct3D 12 device creation", 41, interactive);
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 41;
    }

    VZ::StartupTrace::Write(L"VectorZero: creating the swap chain\n");
    Rhi::RhiSwapChain swapChain;
    if (!swapChain.Initialize(rhiDevice, window.NativeHandle(), window.ClientWidth(), window.ClientHeight()))
    {
        ReportFatal(L"swap chain creation", 42, interactive);
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 42;
    }

    // A hidden window is never composited, so waiting for a vblank could block
    // forever: the automated run presents without synchronisation.
    if (!interactive) swapChain.SetVsyncEnabled(false);

    VZ::StartupTrace::Write(L"VectorZero: building the GPU-driven scene pipeline\n");

    // The renderer owns the scene table (10 000 x 16 bytes = 160 KiB) and the mesh
    // data around it, so it is the one object in this function that must not be a
    // local: a 167 KiB stack frame is what C6262 reports, and a frame that size is
    // an overflow waiting for the first deep call chain. The arena hands out the
    // storage - the block is static, so this is still no heap allocation - and the
    // placement new only runs the constructor. Destruction is explicit for the same
    // reason: the storage is not owned by anyone's scope.
    // Alignment, not AllocateArray<u8>: the scene table inside is alignas(64), so
    // the storage has to be cache-line aligned even though it is reached through raw
    // bytes. The request is at least 64 and never less than the type asks for, which
    // makes it correct by construction: g_ArenaMemory is alignas(64) and
    // ArenaAllocator aligns every request up from that base. An earlier version
    // instead asserted alignof(DemoRenderer) >= 64 - and a compiler that computes a
    // smaller alignment for the class then failed the build over a property the
    // allocation never actually needed.
    constexpr VZ::usize kRendererAlignment =
        (alignof(VZ::DemoRenderer) > 64u) ? static_cast<VZ::usize>(alignof(VZ::DemoRenderer))
                                          : static_cast<VZ::usize>(64u);
    static_assert(kRendererAlignment >= 64u, "the arena block below is 64-byte aligned");
    void* const rendererMemory = arena.Allocate(sizeof(VZ::DemoRenderer), kRendererAlignment);
    if (rendererMemory == nullptr)
    {
        ReportFatal(L"renderer storage from the arena (DemoRenderer does not fit)", 45, interactive);
        swapChain.WaitForGpu();
        swapChain.Shutdown();
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return 45;
    }

    VZ::DemoRenderer* const renderer = new (rendererMemory) VZ::DemoRenderer();
    VZ::StartupTrace::Write(L"renderer: arena storage, ");
    VZ::StartupTrace::Write(L"remaining after it is in place: ");
    {   // one number, so a too-small arena is visible in the trace instead of a crash
        wchar_t bytes[32] = {};
        VZ::u32 length = 0;
        AppendUnsigned(bytes, 32, length, static_cast<VZ::u32>(arena.Remaining()));
        VZ::StartupTrace::Write(bytes);
    }
    VZ::StartupTrace::Write(L" bytes\n");

    if (!renderer->Initialize(rhiDevice, swapChain, options.ForceDescriptorTable))
    {
        const VZ::u32 failureCode = renderer->LastExitCode();     // 50 + InitStage
        ReportFatal(L"scene pipeline creation (50 shaders, 51 heap, 52 root sig, "
                    L"53 PSO, 54 ring, 55 buffer, 56 upload, 57 descriptors, "
                    L"58 scene, 59 culling, 60 indirect arguments)",
                    static_cast<VZ::i32>(failureCode),
                    interactive,
                    renderer->LastDiagnostic());
        swapChain.WaitForGpu();
        swapChain.Shutdown();
        rhiDevice.Shutdown();
        window.AttachInput(nullptr);
        input.Shutdown();
        window.Destroy();
        return static_cast<int>(failureCode);
    }

    // The camera holds a 64-bit world position: 20 metres above the middle of a
    // ten-kilometre field, looking at it. Everything it draws is rebased against
    // this point in double precision, which is why nothing jitters out here.
    VZ::RenderCameraDesc cameraDesc;
    cameraDesc.WorldPosition = VZ::Vec3d(0.0, 45.0, -900.0);
    cameraDesc.Pitch = -0.12f;                  // angled slightly down at the field
    cameraDesc.MoveSpeed = 40.0f;               // metres per second (a 10 km world)
    cameraDesc.FastMultiplier = 10.0f;
    cameraDesc.FarZ = 12000.0f;

    VZ::RenderCamera camera;
    camera.Initialize(cameraDesc);

    // ---- keyboard self-check (automation path only) --------------------------
    // Posts real WM_KEYDOWN / WM_KEYUP messages, so the whole chain is covered:
    // window procedure -> Input -> RenderCamera. Mouse look arrives through Raw
    // Input, which cannot be synthesised, so that half is only covered by an
    // interactive run.
    if (!interactive)
    {
        VZ::StartupTrace::Write(L"input: posting W to the window\n");

        const VZ::Vec3d before = camera.WorldPosition();
        HWND hwnd = static_cast<HWND>(window.NativeHandle());

        (void)PostMessageW(hwnd, WM_KEYDOWN, static_cast<WPARAM>('W'), 0);
        for (int pump = 0; pump < 4; ++pump) (void)window.PumpMessages();

        camera.Update(input, 1.0f / 60.0f);
        const VZ::Vec3d after = camera.WorldPosition();

        (void)PostMessageW(hwnd, WM_KEYUP, static_cast<WPARAM>('W'), 0);
        for (int pump = 0; pump < 4; ++pump) (void)window.PumpMessages();
        input.EndFrame();

        const VZ::Vec3d moved = after - before;
        if (((moved.x * moved.x) + (moved.y * moved.y) + (moved.z * moved.z)) <= 0.0)
        {
            VZ::StartupTrace::Write(L"input: FAILED - W did not move the camera\n");
            swapChain.WaitForGpu();
            swapChain.Shutdown();
            rhiDevice.Shutdown();
            window.AttachInput(nullptr);
            input.Shutdown();
            window.Destroy();
            return 47;
        }

        VZ::StartupTrace::Write(L"input: keyboard W moved the camera forward\n");
    }

    VZ::Timer frameTimer;
    frameTimer.Start();

    // Frame-time smoothing: a raw per-frame number flickers too fast to read, and
    // an average over the whole run hides a stall. An exponential average with a
    // 1/16 weight is what a profiler overlay would show.
    VZ::f32 smoothedFrameMs = 0.0f;
    HWND telemetryWindow = static_cast<HWND>(window.NativeHandle());

    const f32 clearColor[4] = { 0.04f, 0.05f, 0.07f, 1.0f };   // dark blue-grey
    VZ::u32 framesPresented = 0;
    bool presented = true;

    // An automated run asks for the visible count once: it costs a readback and a
    // GPU wait, which is exactly what an interactive frame must never do.
    if (options.SmokeTest) renderer->RequestStats();

    VZ::StartupTrace::Write(L"VectorZero: entering the render loop\n");

    while (window.PumpMessages())
    {
        // Minimised or zero-sized client area: nothing to present, do not spin.
        if (window.IsMinimized() || (window.ClientWidth() == 0u) || (window.ClientHeight() == 0u))
        {
            input.EndFrame();          // drop this frame's edges/deltas
            Sleep(16);
            continue;
        }

        // Clamp the delta: a debugging breakpoint or a window drag must not
        // teleport the camera across the map.
        const f32 frameSeconds = static_cast<f32>(frameTimer.RestartSeconds());
        const f32 deltaSeconds = VZ::Math::Clamp(frameSeconds, 0.0f, 0.1f);

        // --- camera: WASD/QE + Raw Input mouse look ---
        camera.Update(input, deltaSeconds);

        // --- GPU-driven frame: culling dispatch + one indirect draw ---
        // The automated run captures its frame and inspects it: with back-face
        // culling enabled a winding mistake draws nothing at all, and with GPU-side
        // culling a plane mistake does the same - "nothing at all" looks exactly
        // like a successful launch from the outside.
        const bool captureThisFrame = options.SmokeTest && (framesPresented == 0u);

        // Also ask for the numbers on the very last frame of a long run: the scene
        // disappearing after a while is exactly what a first-frame-only check cannot
        // see, and a visible count of 0 on frame N is unambiguous.
        const bool lastSmokeFrame = options.SmokeTest &&
                                    ((framesPresented + 1u) >= options.SmokeFrameCount);
        if (lastSmokeFrame && !captureThisFrame) renderer->RequestStats();

        if (!renderer->RenderFrame(camera, clearColor, captureThisFrame))
        {
            // The old code broke out of the loop and said nothing, so "the window
            // went black after a second" arrived here as a screenshot instead of a
            // reason. The diagnostic carries the numbers now.
            {
                wchar_t frames[32] = {};
                VZ::u32 framesLength = 0;
                AppendUnsigned(frames, 32, framesLength, framesPresented);

                VZ::StartupTrace::Write(L"render loop: frame failed after ");
                VZ::StartupTrace::Write(frames);
                VZ::StartupTrace::Write(L" presented frame(s): ");
                VZ::StartupTrace::WriteAscii((renderer->LastDiagnostic()[0] != '\0')
                                                 ? renderer->LastDiagnostic()
                                                 : "no diagnostic");
                VZ::StartupTrace::Write(L"\n");
            }
            presented = false;
            break;
        }
        ++framesPresented;

        // Periodic, CPU-side-only status: frames, frame time and how much of the
        // per-frame upload window the frame used. No readback, no stall - but a ring
        // that starts filling up, or a frame rate that collapses, is visible in the
        // trace instead of being inferred from a screenshot.
        if ((framesPresented % 128u) == 0u)
        {
            wchar_t status[160] = {};
            VZ::u32 length = 0;
            AppendText(status, 160, length, L"status: ");
            AppendUnsigned(status, 160, length, framesPresented);
            AppendText(status, 160, length, L" frames | ");
            AppendFixed2(status, 160, length, smoothedFrameMs);
            AppendText(status, 160, length, L" ms | ring ");
            AppendUnsigned(status, 160, length, static_cast<VZ::u32>(renderer->UploadRingFrameUsedBytes()));
            AppendText(status, 160, length, L" of ");
            AppendUnsigned(status, 160, length, static_cast<VZ::u32>(renderer->UploadRingFrameWindowBytes()));
            AppendText(status, 160, length, L" bytes");
            VZ::StartupTrace::Write(status);
            VZ::StartupTrace::Write(L"\n");
        }

        if (captureThisFrame)
        {
            if (renderer->StatsAvailable())
            {
                // The GPU decided this: the CPU never read the draw count to draw.
                wchar_t cullLine[96] = {};
                VZ::u32 cullLength = 0;
                AppendText(cullLine, 96, cullLength, L"cull: ");
                AppendUnsigned(cullLine, 96, cullLength, renderer->VisibleCount());
                AppendText(cullLine, 96, cullLength, L" of ");
                AppendUnsigned(cullLine, 96, cullLength, renderer->ObjectCount());
                AppendText(cullLine, 96, cullLength, L" objects visible, ");
                AppendUnsigned(cullLine, 96, cullLength, renderer->IndirectDrawCount());
                AppendText(cullLine, 96, cullLength, L" indirect draw");
                VZ::StartupTrace::Write(cullLine);
                VZ::StartupTrace::Write(L"\n");
            }

            if (!renderer->ImageCaptured())
            {
                VZ::StartupTrace::Write(L"image: the frame could not be captured for verification\n");
            }
            else
            {
                const VZ::u32 total = renderer->CapturedPixelCount();
                const VZ::u32 drawn = renderer->NonClearPixelCount();
                const VZ::u32 percent = (total > 0u) ? ((drawn * 100u) / total) : 0u;

                VZ::StartupTrace::Write(L"image: ");
                {
                    wchar_t numbers[64] = {};
                    VZ::u32 length = 0;
                    AppendUnsigned(numbers, 64, length, drawn);
                    AppendText(numbers, 64, length, L" of ");
                    AppendUnsigned(numbers, 64, length, total);
                    AppendText(numbers, 64, length, L" pixels drawn (");
                    AppendUnsigned(numbers, 64, length, percent);
                    AppendText(numbers, 64, length, L"%)");
                    VZ::StartupTrace::Write(numbers);
                }
                VZ::StartupTrace::Write(L"\n");

                // Zero drawn pixels means the draw was culled away (or never
                // reached the screen); almost nothing left untouched means we drew
                // over the whole window, which a 2-unit cube cannot do.
                if ((drawn == 0u) || (percent > 95u))
                {
                    VZ::StartupTrace::Write(drawn == 0u
                                                ? L"image: nothing was drawn - everything was culled\n"
                                                : L"image: the whole viewport changed - not the cube\n");
                    presented = false;
                    break;
                }
            }
        }

        // --- telemetry: FPS, frame time and what the GPU decided to draw ------
        // The window title is the telemetry channel of a /SUBSYSTEM:WINDOWS
        // process: there is no console, so the frame budget has to be readable in
        // the one place a user always has. It is updated a few times a second
        // rather than every frame, because SetWindowTextW is a window-manager call
        // and a title bar that changes 300 times a second is unreadable anyway.
        {
            // The delta the simulation just used *is* the frame time; there is no
            // second clock and no second source of truth.
            const VZ::f32 frameMilliseconds = frameSeconds * 1000.0f;

            // Seed on the first frame, then follow with a 1/16 EMA. Seeding matters:
            // an EMA that starts at zero reports a sixteenth of the real frame time
            // for its first sample, which turns the first (and, in a --smoke run, only)
            // telemetry line into a fantasy: 0.01 ms and 150,000 fps.
            if (framesPresented <= 1u)
            {
                smoothedFrameMs = frameMilliseconds;
            }
            else
            {
                smoothedFrameMs += (frameMilliseconds - smoothedFrameMs) * (1.0f / 16.0f);
            }

            wchar_t title[192] = {};
            const bool refreshTitle = (telemetryWindow != nullptr) && ((framesPresented % 8u) == 0u);
            if (refreshTitle || (framesPresented == 1u))
            {
                BuildTelemetry(title, 192, smoothedFrameMs,
                               renderer->ObjectCount(),
                               renderer->IndirectDrawCount(),
                               renderer->VisibleCount(),
                               renderer->StatsAvailable());
            }

            if (refreshTitle) (void)SetWindowTextW(telemetryWindow, title);

            // The first frame's line goes into the trace as well, so a headless run
            // reports the same numbers the title bar does.
            if (framesPresented == 1u)
            {
                VZ::StartupTrace::Write(L"telemetry: ");
                VZ::StartupTrace::Write(title);
                VZ::StartupTrace::Write(L"\n");
            }
        }

        // The final frame of a --frames run reports what the GPU decided then, not
        // what it decided on frame one.
        if (lastSmokeFrame && !captureThisFrame && renderer->StatsAvailable())
        {
            wchar_t line[96] = {};
            VZ::u32 lineLength = 0;
            AppendText(line, 96, lineLength, L"cull(last): ");
            AppendUnsigned(line, 96, lineLength, renderer->VisibleCount());
            AppendText(line, 96, lineLength, L" of ");
            AppendUnsigned(line, 96, lineLength, renderer->ObjectCount());
            AppendText(line, 96, lineLength, L" objects visible");
            VZ::StartupTrace::Write(line);
            VZ::StartupTrace::Write(L"\n");
        }

        // Consume this frame's edges / mouse deltas (see Input.h protocol).
        input.EndFrame();

        // Nothing on screen (covered window, locked session, remote desktop):
        // Windows still accepts the frames but shows none, so idle instead of
        // burning a core on presents nobody sees.
        if (swapChain.IsOccluded()) Sleep(16);

        // The single legitimate early exit: an automated one-frame run.
        if (options.SmokeTest && (framesPresented >= options.SmokeFrameCount))
        {
            if (options.SmokeFrameCount > 1u)
            {
                wchar_t frames[32] = {};
                VZ::u32 framesLength = 0;
                AppendUnsigned(frames, 32, framesLength, framesPresented);
                VZ::StartupTrace::Write(L"VectorZero: --frames presented ");
                VZ::StartupTrace::Write(frames);
                VZ::StartupTrace::Write(L" frame(s), exiting\n");
            }
            else
            {
                VZ::StartupTrace::Write(L"VectorZero: --smoke presented its frame, exiting\n");
            }
            break;
        }
    }

    VZ::StartupTrace::Write(L"VectorZero: leaving the render loop\n");

    renderer->Shutdown();
    renderer->~DemoRenderer();      // storage belongs to the arena, the object does not
    swapChain.WaitForGpu();     // flush before tearing the objects down
    swapChain.Shutdown();
    rhiDevice.Shutdown();
    input.SetMouseLook(false);
    window.AttachInput(nullptr);
    input.Shutdown();
    window.Destroy();

    if (!presented)
    {
        // A lost device is a different beast from an invalid present call, and the
        // diagnostic text carries the HRESULT either way.
        const bool deviceLost = renderer->DeviceWasRemoved();
        const VZ::i32 failureCode = deviceLost ? 48 : 43;
        ReportFatal(deviceLost
                        ? L"the graphics device was removed (driver reset / TDR)"
                        : L"frame presentation (Present failed)",
                    failureCode,
                    interactive,
                    renderer->LastDiagnostic());
        return failureCode;
    }

    // Exit code 0 must mean "the user closed a working window" (or --smoke ran).
    // Anything else is a bug worth surfacing instead of a silent success.
    if (interactive && (framesPresented == 0u))
    {
        ReportFatal(L"the message loop exited before the first frame was presented", 46, interactive);
        return 46;
    }

    return 0;
}
