#include "01_Core/Threading/JobSystem.h"

#if defined(_MSC_VER)
// Win32 API is used only by this translation unit; JobSystem.h stays clean.
// WIN32_LEAN_AND_MEAN / NOMINMAX come from Directory.Build.props, so they must
// not be re-defined here (that only triggers C4005).
#include <windows.h>
#endif

//
// JobSystem.cpp - Win32 worker pool over a lock-free MPMC queue.
//
// No STL containers and - the point of this file - no heap. The pool used to
// come up with `new LockFreeQueue<Job>(4096)` and `new HANDLE[threadCount]`, two
// allocations taken at startup, before the window and the device existed. They
// were the only `operator new` calls in the whole runtime, which made them the
// only thing in the tree that could throw std::bad_alloc; under /EHsc-_ (no
// exception handling) an escaping bad_alloc is a terminate(), so an allocator
// that refuses a 256 KiB block - an antivirus or EDR hook, a constrained commit
// limit, a machine whose heap is already fragmented - showed up as "the program
// crashes at startup" with no trace and no exit code. Both allocations are now
// static storage: the pool either links or it does not, and it cannot fail to
// start for want of memory.
//

namespace VZ
{
    constexpr u32 kMaxThreads = 64;
    constexpr i32 kQueueCapacity = 4096;

    // ---- Module state (no STL, no heap, cache-line isolated) ----
    using JobQueue = LockFreeQueue<Job>;

    // 4096 cells of 64 bytes: 256 KiB of .bss, laid out by the linker instead of
    // requested from the heap at startup.
    alignas(64) JobQueue::Cell s_QueueCells[JobQueue::CapacityFor(kQueueCapacity)];
    static JobQueue s_Queue(s_QueueCells, kQueueCapacity);

    static HANDLE s_Threads[kMaxThreads] = {};
    static u32    s_ThreadCount = 0;
    VZ_CACHE_ALIGN static i32 s_Initialized = 0;
    VZ_CACHE_ALIGN static i32 s_Shutdown = 0;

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
            if (s_Queue.Dequeue(job))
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

        // The cells are static storage, so the only thing that can be wrong here is
        // the block itself - checked rather than assumed, and it costs a comparison.
        if (!s_Queue.IsValid()) return false;
        s_Queue.Reset();

        AtomicStoreRelease(&s_Shutdown, 0);

        u32 created = 0;
        for (u32 i = 0; i < threadCount && created < kMaxThreads; ++i)
        {
            HANDLE h = CreateThread(nullptr, 0, &WorkerProc, nullptr, 0, nullptr);
            if (!h) break;
            s_Threads[created++] = h;
        }

        // Nothing to undo on failure: no allocation was made, and every handle that
        // was opened is in s_Threads. A pool with no workers is a failed start, not a
        // half-initialised one.
        if (created == 0) return false;

        s_ThreadCount = created;
        AtomicStoreRelease(&s_Initialized, 1);
        return true;
    }

    void JobSystem::Shutdown() noexcept
    {
        if (AtomicLoadAcquire(&s_Initialized) == 0) return;

        AtomicStoreRelease(&s_Shutdown, 1);

        if (s_ThreadCount > 0)
        {
            WaitForMultipleObjects(static_cast<DWORD>(s_ThreadCount), s_Threads, TRUE, INFINITE);
            for (u32 i = 0; i < s_ThreadCount; ++i)
            {
                CloseHandle(s_Threads[i]);
                s_Threads[i] = nullptr;
            }
        }
        s_ThreadCount = 0;

        // The queue is static storage: nothing to free, only to leave re-armable.
        AtomicStoreRelease(&s_Initialized, 0);
    }

    bool JobSystem::Submit(const Job& job) noexcept
    {
        if (AtomicLoadAcquire(&s_Initialized) == 0) return false;
        return s_Queue.Enqueue(job);
    }

    bool JobSystem::IsInitialized() noexcept { return AtomicLoadAcquire(&s_Initialized) != 0; }
    u32  JobSystem::ThreadCount() noexcept   { return s_ThreadCount; }
}
