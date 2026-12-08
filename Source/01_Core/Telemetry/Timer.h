#pragma once

#include <cstdint>
#include <cstddef>

//
// Timer.h - high-resolution timing for the Telemetry module.
//
// Two independent clocks, both with the platform details hidden in Timer.cpp
// (this header never includes <Windows.h>):
//
//   Timer     - wall-clock stopwatch over QueryPerformanceCounter (Win32),
//               i.e. the OS's highest-resolution monotonic counter. Falls back
//               to clock_gettime(CLOCK_MONOTONIC) on non-Windows hosts so the
//               module stays buildable for tooling / static analysis.
//   CpuTimer  - raw CPU cycle counter wrapper around __rdtsc(), for measuring
//               instruction-level cost (cycles per job, per frame section, ...).
//               Cycles are per-core and are NOT a wall-clock unit: use Timer for
//               anything that has to line up between threads or with the OS.
//
// Both types are trivially copyable POD-like values with no allocation.
//
// Usage:
//     Timer t;                 // or t.Start();
//     t.Start();
//     ...work...
//     f64 ms = t.ElapsedMilliseconds();
//
//     CpuTimer c;
//     c.Start();
//     ...work...
//     u64 cycles = c.ElapsedCycles();
//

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

    class Timer
    {
    public:
        Timer() noexcept = default;

        // Captures the current tick count as the reference point.
        void Start() noexcept { m_StartTicks = NowTicks(); }

        u64 ElapsedTicks() const noexcept
        {
            const u64 now = NowTicks();
            return (now >= m_StartTicks) ? (now - m_StartTicks) : 0;
        }

        f64 ElapsedSeconds() const noexcept { return TicksToSeconds(ElapsedTicks()); }

        f64 ElapsedMilliseconds() const noexcept { return ElapsedSeconds() * 1000.0; }

        // Returns the elapsed ticks since Start() and restarts the stopwatch.
        u64 RestartTicks() noexcept
        {
            const u64 now = NowTicks();
            const u64 elapsed = (now >= m_StartTicks) ? (now - m_StartTicks) : 0;
            m_StartTicks = now;
            return elapsed;
        }

        f64 RestartSeconds() noexcept { return TicksToSeconds(RestartTicks()); }

        // ---- Clock access ----
        // Raw counter value; monotonic, unit = 1 / TicksPerSecond() seconds.
        static u64 NowTicks() noexcept;

        // Ticks per second of the underlying clock (cached after the first call,
        // never 0 for a working platform clock).
        static u64 TicksPerSecond() noexcept;

        static f64 TicksToSeconds(u64 ticks) noexcept;
        static f64 SecondsToTicks(f64 seconds) noexcept;

        // True when the platform offers a real high-resolution counter
        // (QueryPerformanceCounter on Win32; always true on the fallback path).
        static bool IsHighResolution() noexcept;

    private:
        u64 m_StartTicks = 0;
    };

    class CpuTimer
    {
    public:
        CpuTimer() noexcept = default;

        void Start() noexcept { m_StartCycles = ReadCycles(); }

        u64 ElapsedCycles() const noexcept
        {
            const u64 now = ReadCycles();
            return (now >= m_StartCycles) ? (now - m_StartCycles) : 0;
        }

        // Returns the elapsed cycles since Start() and restarts the counter.
        u64 RestartCycles() noexcept
        {
            const u64 now = ReadCycles();
            const u64 elapsed = (now >= m_StartCycles) ? (now - m_StartCycles) : 0;
            m_StartCycles = now;
            return elapsed;
        }

        // Raw time-stamp counter (__rdtsc()). Serialising is the caller's job:
        // pair it with a fence (_mm_lfence / CompilerFence) when ordering matters.
        static u64 ReadCycles() noexcept;

    private:
        u64 m_StartCycles = 0;
    };
}
