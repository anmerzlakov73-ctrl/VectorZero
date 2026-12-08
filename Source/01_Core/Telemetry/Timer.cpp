#include "01_Core/Telemetry/Timer.h"

#if defined(_MSC_VER)
// QueryPerformanceCounter / QueryPerformanceFrequency + __rdtsc live only here;
// Timer.h stays free of <Windows.h>. WIN32_LEAN_AND_MEAN and NOMINMAX are
// supplied by Directory.Build.props (re-defining them is a C4005 warning).
#include <intrin.h>
#include <windows.h>
#else
#include <time.h>       // clock_gettime(CLOCK_MONOTONIC) fallback for tooling builds
#endif

//
// Timer.cpp - platform clock back-ends for Timer / CpuTimer.
//
// Win32 path: QueryPerformanceCounter is the highest-resolution monotonic clock
// the OS exposes (typically invariant-TSC on modern x86-64); its frequency is
// queried once and cached.
// Fallback path (non-Windows, used for local tooling / static analysis):
// CLOCK_MONOTONIC with a nominal 1 ns tick, and __builtin_ia32_rdtsc.
//

namespace VZ
{
    namespace
    {
        // Wall-clock ticks per second. Queried lazily and cached; the value never
        // changes for a given machine, so the benign race is harmless.
        u64 g_TicksPerSecond = 0;

#if defined(_MSC_VER)
        constexpr u64 kFallbackFrequency = 10000000ull;     // 10 MHz, only if QPF fails
#else
        constexpr u64 kFallbackFrequency = 1000000000ull;   // 1 ns ticks
#endif

        u64 QueryClockFrequency() noexcept
        {
#if defined(_MSC_VER)
            LARGE_INTEGER frequency;
            if (QueryPerformanceFrequency(&frequency) && (frequency.QuadPart > 0))
            {
                return static_cast<u64>(frequency.QuadPart);
            }
#endif
            return kFallbackFrequency;
        }
    }

    // ---- Timer ----

    u64 Timer::TicksPerSecond() noexcept
    {
        u64 frequency = g_TicksPerSecond;
        if (frequency == 0)
        {
            frequency = QueryClockFrequency();
            g_TicksPerSecond = frequency;
        }
        return frequency;
    }

    bool Timer::IsHighResolution() noexcept
    {
#if defined(_MSC_VER)
        LARGE_INTEGER frequency;
        return QueryPerformanceFrequency(&frequency) != 0;
#else
        return true;        // CLOCK_MONOTONIC is a genuine high-resolution clock
#endif
    }

    u64 Timer::NowTicks() noexcept
    {
#if defined(_MSC_VER)
        LARGE_INTEGER counter;
        QueryPerformanceCounter(&counter);
        return static_cast<u64>(counter.QuadPart);
#else
        timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        return (static_cast<u64>(now.tv_sec) * 1000000000ull) + static_cast<u64>(now.tv_nsec);
#endif
    }

    f64 Timer::TicksToSeconds(u64 ticks) noexcept
    {
        const u64 frequency = TicksPerSecond();
        if (frequency == 0) return 0.0;
        return static_cast<f64>(ticks) / static_cast<f64>(frequency);
    }

    f64 Timer::SecondsToTicks(f64 seconds) noexcept
    {
        const u64 frequency = TicksPerSecond();
        return seconds * static_cast<f64>(frequency);
    }

    // ---- CpuTimer ----

    u64 CpuTimer::ReadCycles() noexcept
    {
#if defined(_MSC_VER)
        return static_cast<u64>(__rdtsc());
#elif defined(__GNUC__) || defined(__clang__)
        return static_cast<u64>(__builtin_ia32_rdtsc());
#else
        return Timer::NowTicks();       // last-resort fallback: wall clock, not cycles
#endif
    }
}
