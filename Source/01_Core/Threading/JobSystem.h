#pragma once

#include "01_Core/Threading/Atomics.h"
#include "01_Core/Threading/LockFreeQueue.h"
#include <cstdint>

#if defined(_MSC_VER)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

//
// JobSystem.h - lock-free fiber-style job system built on native Win32 threads.
//
// Workers pull Jobs from a shared MPMC LockFreeQueue and execute them. A Job may
// optionally carry a JobCounter that is decremented on completion, allowing a
// producer to wait for a batch of work to finish.
//

namespace VZ
{
    using JobFunc = void (*)(void* data);

    // Trivially copyable job descriptor. Must remain POD-like so it can live in
    // the lock-free ring buffer.
    struct Job
    {
        JobFunc     Function = nullptr;
        void*       Data = nullptr;
        JobCounter* Counter = nullptr;
    };

    // Atomic completion counter. Add() reserves work, Decrement() releases it,
    // Wait() spins until everything submitted against it has completed.
    struct JobCounter
    {
        VZ_CACHE_ALIGN i32 Count = 0;

        void Add(i32 n) noexcept;
        i32  Decrement() noexcept;     // returns previous value
        i32  Load() const noexcept;
        void Wait() noexcept;
    };

    class JobSystem
    {
    public:
        // threadCount == 0 selects the hardware concurrency count.
        static bool Initialize(u32 threadCount = 0) noexcept;
        static void Shutdown() noexcept;
        static bool Submit(const Job& job) noexcept;
        static bool IsInitialized() noexcept;
        static u32  ThreadCount() noexcept;

    private:
        static DWORD WINAPI WorkerProc(LPVOID param) noexcept;
    };
}
