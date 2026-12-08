#pragma once

#include "01_Core/Threading/Atomics.h"
#include "01_Core/Threading/LockFreeQueue.h"
#include <cstdint>

//
// JobSystem.h - lock-free fiber-style job system built on native Win32 threads.
//
// Workers pull Jobs from a shared MPMC LockFreeQueue and execute them. A Job may
// optionally carry a JobCounter that is decremented on completion, allowing a
// producer to wait for a batch of work to finish.
//
// This header deliberately does NOT include <Windows.h>:
//   * WIN32_LEAN_AND_MEAN is already supplied by Directory.Build.props, so a
//     local #define here only produced a macro-redefinition warning (C4005);
//   * dragging <Windows.h> into every includer is slow and pollutes the global
//     namespace (min/max, near/far, ...).
// All Win32 types (HANDLE, DWORD, LPVOID, CreateThread, ...) are confined to
// JobSystem.cpp; thread handles are kept as opaque void* pointers here.
//

namespace VZ
{
    using JobFunc = void (*)(void* data);

    // Forward declaration: Job only stores a pointer to the counter, so the full
    // definition can follow Job. Without this, `JobCounter* Counter` would be an
    // unknown type name (C2143 / C4430 / C2238 / C2039).
    struct JobCounter;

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
        // Thread entry point. It is spelled out with the Win32 ABI instead of the
        // DWORD WINAPI / LPVOID syntax so the header needs no <Windows.h>:
        // `unsigned long (__stdcall*)(void*)` is exactly LPTHREAD_START_ROUTINE,
        // so the address can be handed to CreateThread in JobSystem.cpp directly.
        // The signature is only meaningful for MSVC; other compilers (used for
        // static analysis / header syntax checks) get a plain pointer signature.
#if defined(_MSC_VER)
        static unsigned long __stdcall WorkerProc(void* param) noexcept;
#else
        static void* WorkerProc(void* param) noexcept;
#endif
    };
}
