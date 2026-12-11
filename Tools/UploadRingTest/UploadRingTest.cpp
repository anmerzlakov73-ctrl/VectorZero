// UploadRingTest - drives 02_RHI/UploadRingWindow through the exact allocation
// pattern of the renderer, for tens of thousands of frames, on a machine without a
// GPU. It exists because the previous ring could not be tested this way: its state
// was "head marches forward, tail catches up", and the failure it produced was a
// silent one a second into a run.
//
//   cd Tools/UploadRingTest
//   g++ -std=c++20 -I../../Source UploadRingTest.cpp -o UploadRingTest
//   ./UploadRingTest
//
// Exit code 0 means every case passed; the number of failures otherwise.
//
#include "02_RHI/UploadRingWindow.h"

#include <cstdio>
#include <vector>

namespace
{
    constexpr VZ::u64 kCapacity = 8ull * 1024ull * 1024ull;   // SceneRenderer's ring
    constexpr VZ::u64 kAlignment = 256ull;
    constexpr VZ::u32 kFramesInFlight = 3u;
    constexpr VZ::u64 kObjectBytes = 10000ull * 32ull;        // GpuScene::RelativeBufferBytes()
    constexpr VZ::u64 kConstantBytes = 64ull;

    struct LiveFrame
    {
        VZ::u64 Slot = 0;
        VZ::u64 Begin = 0;
        VZ::u64 End = 0;
    };

    // One frame: two allocations (constants, then the object array), exactly as
    // SceneRenderer::RecordFrame does it.
    bool RecordFrame(VZ::u64 capacityBytes,
                     VZ::u32 slot,
                     VZ::u64 objectBytes,
                     VZ::u64& usedBytes,
                     VZ::u64& begin,
                     VZ::u64& end,
                     VZ::u64& firstOffset)
    {
        const VZ::u64 window = VZ::Rhi::UploadRingWindow::WindowBytes(capacityBytes, kFramesInFlight, kAlignment);
        const VZ::u64 base = static_cast<VZ::u64>(slot) * window;
        usedBytes = 0;

        const VZ::u64 constants = VZ::Rhi::UploadRingWindow::Reserve(window, usedBytes, kConstantBytes, kAlignment);
        if (constants == VZ::Rhi::UploadRingWindow::kInvalidOffset) return false;
        usedBytes = constants + kConstantBytes;

        const VZ::u64 objects = VZ::Rhi::UploadRingWindow::Reserve(window, usedBytes, objectBytes, kAlignment);
        if (objects == VZ::Rhi::UploadRingWindow::kInvalidOffset) return false;
        usedBytes = objects + objectBytes;

        firstOffset = base + constants;
        begin = base + constants;
        end = base + objects + objectBytes;
        return true;
    }
}

int main()
{
    int failures = 0;
    const VZ::u64 window = VZ::Rhi::UploadRingWindow::WindowBytes(kCapacity, kFramesInFlight, kAlignment);

    std::printf("capacity %llu, window %llu per frame (needs %llu)\n",
                static_cast<unsigned long long>(kCapacity),
                static_cast<unsigned long long>(window),
                static_cast<unsigned long long>(kObjectBytes + kConstantBytes));

    if (window < (kObjectBytes + kConstantBytes))
    {
        std::printf("FAIL: a frame does not fit its window\n");
        ++failures;
    }

    // ---- 1. twenty thousand frames, the way the loop runs them ----------------
    {
        std::vector<LiveFrame> live;          // frames the "GPU" has not consumed yet
        VZ::u64 lastUsedBytes = 0;

        for (VZ::u32 frame = 0; frame < 20000u; ++frame)
        {
            const VZ::u32 slot = (frame + 1u) % kFramesInFlight;

            // The swap chain would wait here: retire frames older than slot's lap.
            while ((live.size() > static_cast<std::size_t>(kFramesInFlight - 1u)) && !live.empty())
            {
                live.erase(live.begin());    // the GPU finished that frame
            }

            VZ::u64 used = 0, begin = 0, end = 0, firstOffset = 0;
            if (!RecordFrame(kCapacity, slot, kObjectBytes, used, begin, end, firstOffset))
            {
                std::printf("FAIL: frame %u could not be recorded (ring gave up after %zu live frames)\n",
                            frame, live.size());
                ++failures;
                break;
            }

            if (used > window)
            {
                std::printf("FAIL: frame %u wrote %llu bytes into a %llu-byte window\n", frame,
                            static_cast<unsigned long long>(used), static_cast<unsigned long long>(window));
                ++failures;
                break;
            }

            // No overlap with a window still in flight.
            for (const LiveFrame& other : live)
            {
                if (other.Slot == slot)
                {
                    std::printf("FAIL: frame %u reused window %u while it was live\n", frame, slot);
                    ++failures;
                }
            }

            lastUsedBytes = used;
            live.push_back(LiveFrame{ slot, begin, end });
        }

        std::printf("20000 frames: %s (live windows at end: %zu, window used %llu of %llu bytes)\n",
                    failures == 0 ? "OK" : "FAILURES", live.size(),
                    static_cast<unsigned long long>(lastUsedBytes),
                    static_cast<unsigned long long>(window));
    }

    // ---- 1b. the model this replaced, for the record ---------------------------
    // Old UploadRingBuffer: a monotonic head, a tail that catches up, and a wrap
    // that required *zero* live segments. Segments were live permanently (a frame
    // marks its own live immediately), so the head could never wrap and the ring
    // simply filled up: capacity / bytes-per-frame frames, then every allocation
    // failed for the rest of the process's life.
    {
        VZ::u64 head = 0;                    // the tail existed but nothing consulted it
        VZ::u32 liveSegments = 3;            // always: on
        VZ::u32 framesUntilDeath = 0;

        for (VZ::u32 frame = 0; frame < 10000u; ++frame)
        {
            const VZ::u64 alignedHead = VZ::Rhi::UploadRingWindow::AlignUp(head, kAlignment);
            if ((alignedHead + kObjectBytes) > kCapacity)
            {
                if (liveSegments != 0u) { framesUntilDeath = frame; break; }
                head = 0;
            }
            head = alignedHead + kObjectBytes;
        }

        std::printf("old head/tail model died after %u frames (new model: unbounded)\n", framesUntilDeath);
        if (framesUntilDeath == 0u || framesUntilDeath > 100u)
        {
            std::printf("FAIL: the reproduction did not reproduce the old failure\n");
            ++failures;
        }
    }

    // ---- 2. a frame bigger than one window is refused immediately --------------
    {
        VZ::u64 used = 0, begin = 0, end = 0, firstOffset = 0;
        const bool recorded = RecordFrame(kCapacity, 0u, window + 1ull, used, begin, end, firstOffset);
        std::printf("oversized frame refused: %s\n", recorded ? "FAIL" : "OK");
        if (recorded) ++failures;
    }

    // ---- 3. alignment is honoured ---------------------------------------------
    {
        const VZ::u64 windowBytes = 4096ull;
        VZ::u64 used = 0;
        bool aligned = true;
        VZ::u64 offset = 0;
        for (VZ::u32 item = 0; item < 8u; ++item)
        {
            offset = VZ::Rhi::UploadRingWindow::Reserve(windowBytes, used, 100ull, kAlignment);
            if (offset == VZ::Rhi::UploadRingWindow::kInvalidOffset) break;
            if ((offset % kAlignment) != 0ull) aligned = false;
            used = offset + 100ull;
        }
        std::printf("window offsets are 256-byte aligned: %s\n", aligned ? "OK" : "FAIL");
        if (!aligned) ++failures;
    }

    // ---- 4. degenerate inputs --------------------------------------------------
    {
        const bool zeroCapacity = VZ::Rhi::UploadRingWindow::WindowBytes(0ull, kFramesInFlight, kAlignment) == 0ull;
        const bool zeroFrames = VZ::Rhi::UploadRingWindow::WindowBytes(kCapacity, 0u, kAlignment) == 0ull;
        const bool zeroSize = VZ::Rhi::UploadRingWindow::Reserve(4096ull, 0ull, 0ull, kAlignment) ==
                              VZ::Rhi::UploadRingWindow::kInvalidOffset;
        const bool tooBigAlignment = VZ::Rhi::UploadRingWindow::Reserve(4096ull, 0ull, 16ull, 8192ull) ==
                                     VZ::Rhi::UploadRingWindow::kInvalidOffset;

        const bool ok = zeroCapacity && zeroFrames && zeroSize && tooBigAlignment;
        std::printf("degenerate inputs refused: %s\n", ok ? "OK" : "FAIL");
        if (!ok) ++failures;
    }

    // ---- 5. the window is only free when its own fence says so -----------------
    //
    // The 500 fps / no-vsync crash this exists for: the CPU records frames faster than
    // the GPU retires them, the ring hands out a window whose fence has not moved, and
    // the GPU executes the previous frame against constants a later frame is already
    // overwriting. The policy is one line in UploadRingWindow (NeedsWait); this case is
    // what pins it down without a GPU, by running the same loop twice - once honouring
    // the fence, once the way the ring used to (assume it is done).
    {
        constexpr VZ::u64 kLag = 5ull;      // the GPU retires a frame five frames late

        // (a) with the fence: wait before writing.
        VZ::u64 fence[kFramesInFlight] = {};
        VZ::u64 completed = 0;
        VZ::u64 signalled = 0;
        VZ::u32 waits = 0;
        bool wroteLiveWindow = false;

        for (VZ::u32 frame = 0; frame < 100u; ++frame)
        {
            const VZ::u32 slot = frame % kFramesInFlight;

            if (VZ::Rhi::UploadRingWindow::NeedsWait(fence[slot], completed))
            {
                ++waits;
                completed = fence[slot];       // the wait blocks until that fence retires
            }
            if (VZ::Rhi::UploadRingWindow::NeedsWait(fence[slot], completed)) wroteLiveWindow = true;

            fence[slot] = ++signalled;
            completed = (signalled > kLag) ? (signalled - kLag) : 0ull;
        }

        // (b) without: write anyway, which is what the ring did before it waited - and
        // what a regression would do again. This half has to detect the corruption, or
        // the test is not testing anything.
        VZ::u64 naiveFence[kFramesInFlight] = {};
        VZ::u64 naiveCompleted = 0;
        VZ::u64 naiveSignalled = 0;
        bool naiveWroteLiveWindow = false;

        for (VZ::u32 frame = 0; frame < 100u; ++frame)
        {
            const VZ::u32 slot = frame % kFramesInFlight;

            if (VZ::Rhi::UploadRingWindow::NeedsWait(naiveFence[slot], naiveCompleted))
            {
                naiveWroteLiveWindow = true;
            }

            naiveFence[slot] = ++naiveSignalled;
            naiveCompleted = (naiveSignalled > kLag) ? (naiveSignalled - kLag) : 0ull;
        }

        const bool ok = !wroteLiveWindow && naiveWroteLiveWindow && (waits > 0u);
        std::printf("window fence gates the write: %s (%llu wait(s), the unfenced loop wrote a live window: %s)\n",
                    ok ? "OK" : "FAIL",
                    static_cast<unsigned long long>(waits),
                    naiveWroteLiveWindow ? "yes" : "no");
        if (!ok) ++failures;
    }

    std::printf("\n%s (%d failure(s))\n", (failures == 0) ? "ALL PASS" : "FAILURES", failures);
    return failures;
}
