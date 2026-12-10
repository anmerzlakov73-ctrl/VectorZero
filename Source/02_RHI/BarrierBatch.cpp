#include "02_RHI/BarrierBatch.h"

namespace VZ
{
    namespace Rhi
    {
        bool BarrierBatch::Record(const D3D12_RESOURCE_BARRIER& barrier) noexcept
        {
            if (m_Count == kCapacity)
            {
                // Submit what is pending instead of dropping a barrier: a lost
                // barrier is a corrupted frame that only shows up on someone
                // else's driver.
                (void)Flush();
            }
            if (m_CommandList == nullptr) return false;

            m_Barriers[m_Count] = barrier;
            ++m_Count;
            return true;
        }

        void BarrierBatch::Transition(ID3D12Resource* resource,
                                      D3D12_RESOURCE_STATES& current,
                                      D3D12_RESOURCE_STATES next) noexcept
        {
            if (resource == nullptr) return;
            if (current == next) return;                 // nothing to do, nothing recorded

            // One resource, one transition per ResourceBarrier call. Two transitions of
            // the same resource in one call are at best redundant and at worst a state
            // the runtime resolves differently from the way this class counted it - the
            // debug layer reports it, and a driver is free to do something worse.
            //
            // Consecutive asks for the same resource are folded instead:
            //   (B -> A) followed by (A -> C)  becomes  (B -> C)   - one barrier;
            //   (B -> A) followed by (A -> B)  becomes  nothing    - it never moved.
            for (u32 index = 0; index < m_Count; ++index)
            {
                D3D12_RESOURCE_BARRIER& pending = m_Barriers[index];
                if ((pending.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) ||
                    (pending.Transition.pResource != resource))
                {
                    continue;
                }

                if (pending.Transition.StateBefore == next)
                {
                    // Back where it started inside one call: drop the barrier (the GPU
                    // never sees the round trip) and report the state it really is in.
                    m_Barriers[index] = m_Barriers[m_Count - 1u];
                    --m_Count;
                    current = next;
                    return;
                }

                pending.Transition.StateAfter = next;
                current = next;
                return;
            }

            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
            barrier.Transition.pResource = resource;
            barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barrier.Transition.StateBefore = current;
            barrier.Transition.StateAfter = next;

            if (Record(barrier)) current = next;
        }

        void BarrierBatch::Uav(ID3D12Resource* resource) noexcept
        {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
            barrier.UAV.pResource = resource;
            (void)Record(barrier);
        }

        u32 BarrierBatch::Flush() noexcept
        {
            if ((m_Count == 0u) || (m_CommandList == nullptr))
            {
                m_Count = 0;
                return 0;
            }

            const u32 count = m_Count;
            m_CommandList->ResourceBarrier(count, m_Barriers);
            m_Count = 0;

            m_SubmittedBarriers += count;
            ++m_Submissions;
            return count;
        }
    }
}
