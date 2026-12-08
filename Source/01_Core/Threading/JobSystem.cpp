#include "01_Core/Threading/JobSystem.h"

#if defined(_MSC_VER)
// Win32 API is used only by this translation unit; JobSystem.h stays clean.
// WIN32_LEAN_AND_MEAN / NOMINMAX come from Directory.Build.props, so they must
// not be re-defined here (that only triggers C4005).
#include <windows.h>
#endif

//
// JobSystem.cpp - Win32 worker pool over a lock-free MPMC queue.
// No STL containers: a raw handle array and a heap-allocated ring buffer.
//

namespace VZ
{
    constexpr u32 kMaxThreads = 64;
    constexpr i32 kQueueCapacity = 4096;

    // ---- Module state (no STL, raw globals, cache-line isolated) ----
    static LockFreeQueue<Job>* s_Queue = nullptr;
    static HANDLE*             s_Threads = nullptr;
    static u32                 s_ThreadCount = 0;
    VZ_CACHE_ALIGN static i32  s_Initialized = 0;
    VZ_CACHE_ALIGN static i32  s_Shutdown = 0;

    // ---- JobCounter ----
    void JobCounter::Add(i32 n) noexcept        { AtomicFetchAdd(&Count, n); }
    i32  JobCounter::Decrement() noexcept      { return AtomicFetchSub(&Count, 1); }
    i32  JobCounter::Load() const noexcept      { return AtomicLoadAcquire(&Count); }

    void JobCounter::Wait() noexcept
    {
        // Spin briefly, then hand the CPU back: on a machine with fewer cores than
        // the pool has workers a pure spin starves the very threads that have to
        // decrement the counter, and the wait can outlive any sane timeout.
        u32 spins = 0;
        while (AtomicLoadAcquire(&Count) != 0)
        {
#if defined(_MSC_VER)
            YieldProcessor();
            if ((++spins & 0xFFu) == 0u) SwitchToThread();
#elif defined(__GNUC__) || defined(__clang__)
            __builtin_ia32_pause();
            ++spins;
#endif
        }
        (void)spins;
    }

    // ---- Worker ----
    unsigned long __stdcall JobSystem::WorkerProc(void*) noexcept
    {
        Job job;
        for (;;)
        {
            if (AtomicLoadAcquire(&s_Shutdown) != 0) break;
            if (s_Queue && s_Queue->Dequeue(job))
            {
                if (job.Function) job.Function(job.Data);
                if (job.Counter) job.Counter->Decrement();
            }
            else
            {
                // Re-check shutdown between unsuccessful pops so we never spin
                // forever after Shutdown() is requested.
                if (AtomicLoadAcquire(&s_Shutdown) != 0) break;
#if defined(_MSC_VER)
                YieldProcessor();
                SwitchToThread();
#elif defined(__GNUC__) || defined(__clang__)
                __builtin_ia32_pause();
#endif
            }
        }
        return 0;
    }

    static u32 DefaultThreadCount() noexcept
    {
#if defined(_MSC_VER)
        const u32 n = GetMaximumProcessorCount(ALL_PROCESSOR_GROUPS);
        return n > 0 ? n : 4;
#else
        return 4;
#endif
    }

    bool JobSystem::Initialize(u32 threadCount) noexcept
    {
        if (AtomicLoadAcquire(&s_Initialized) != 0) return true;
        if (threadCount == 0) threadCount = DefaultThreadCount();
        if (threadCount > kMaxThreads) threadCount = kMaxThreads;
        if (threadCount == 0) threadCount = 1;

        AtomicStoreRelease(&s_Shutdown, 0);

        s_Queue = new LockFreeQueue<Job>(kQueueCapacity);
        if (!s_Queue) return false;

        s_Threads = new HANDLE[threadCount];
        if (!s_Threads)
        {
            delete s_Queue;
            s_Queue = nullptr;
            return false;
        }

        u32 created = 0;
        for (u32 i = 0; i < threadCount; ++i)
        {
            HANDLE h = CreateThread(nullptr, 0, &WorkerProc, nullptr, 0, nullptr);
            if (!h) break;
            s_Threads[created++] = h;
        }

        if (created == 0)
        {
            delete[] s_Threads;
            s_Threads = nullptr;
            delete s_Queue;
            s_Queue = nullptr;
            return false;
        }

        s_ThreadCount = created;
        AtomicStoreRelease(&s_Initialized, 1);
        return true;
    }

    void JobSystem::Shutdown() noexcept
    {
        if (AtomicLoadAcquire(&s_Initialized) == 0) return;

        AtomicStoreRelease(&s_Shutdown, 1);

        if (s_Threads && s_ThreadCount > 0)
        {
            WaitForMultipleObjects(static_cast<DWORD>(s_ThreadCount), s_Threads, TRUE, INFINITE);
            for (u32 i = 0; i < s_ThreadCount; ++i) CloseHandle(s_Threads[i]);
            delete[] s_Threads;
        }
        s_Threads = nullptr;
        s_ThreadCount = 0;

        delete s_Queue;
        s_Queue = nullptr;

        AtomicStoreRelease(&s_Initialized, 0);
    }

    bool JobSystem::Submit(const Job& job) noexcept
    {
        if (AtomicLoadAcquire(&s_Initialized) == 0 || !s_Queue) return false;
        return s_Queue->Enqueue(job);
    }

    bool JobSystem::IsInitialized() noexcept { return AtomicLoadAcquire(&s_Initialized) != 0; }
    u32  JobSystem::ThreadCount() noexcept   { return s_ThreadCount; }
}
