#include <Windows.h>
#include "01_Core/Threading/JobSystem.h"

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
    return 0;
}
