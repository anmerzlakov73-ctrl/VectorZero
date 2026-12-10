#pragma once

#include <cstdint>
#include <d3d12.h>

//
// BarrierBatch.h - several barriers, one ResourceBarrier call.
//
// A frame records resource transitions in bursts: the four culling outputs are
// handed to the draw together, the pyramid and the depth buffer change places in
// one step, phase 2 publishes its list and its arguments at the same moment. Each
// of those used to be a separate ResourceBarrier(1, ...), and every call is a
// point where the driver re-evaluates what the command list has pending - the
// exact thing that turns "twelve cheap transitions" into a stall.
//
// The batch does two things beyond grouping:
//
//   * It skips a transition when the resource is already in the requested state.
//     The renderer tracks resource states itself, so a batch that sees identical
//     state records nothing at all - a no-op batch submits no barrier.
//   * It folds repeated asks for the same resource into one barrier: (B -> A)
//     followed by (A -> C) is recorded as (B -> C), and (B -> A) followed by
//     (A -> B) is dropped entirely. A resource therefore never appears twice in
//     the same ResourceBarrier call, which the runtime does not define - a state
//     that is only ever "pending" in this class would otherwise disagree with the
//     state the GPU ends up in.
//   * It counts what it coalesced, so the frame can report "6 transitions in 1
//     call" instead of leaving the claim to a comment.
//
// A UAV hazard is a barrier with no state change (D3D12_RESOURCE_BARRIER_TYPE_UAV);
// Uav() records one, and a transition *away from* UNORDERED_ACCESS already
// flushes that resource's UAV writes, which is why the two are never recorded
// together for the same resource.
//
// The command list is owned by the caller; the batch only records into it, and it
// flushes on overflow and in its destructor so a missed Flush() can never lose a
// barrier (the destructor runs while the list is still recording, by construction:
// batches live inside RecordFrame's scopes).
//

namespace VZ
{
    namespace Rhi
    {
        using u32 = std::uint32_t;
        using u64 = std::uint64_t;

        class BarrierBatch
        {
        public:
            // Largest burst in the frame is six transitions plus one UAV flush;
            // the ceiling exists so overflow is handled (by submitting early)
            // rather than assumed away.
            static constexpr u32 kCapacity = 24;

            BarrierBatch() noexcept = default;

            explicit BarrierBatch(ID3D12GraphicsCommandList* commandList) noexcept
                : m_CommandList(commandList)
            {
            }

            // Points the batch at a new command list and clears the per-frame
            // accounting.
            //
            // Anything still pending here belongs to the previous recording, whose list
            // is closed by now, so it is dropped rather than recorded - recording into a
            // closed list would be an invalid call. That cannot lose a barrier: every
            // recording flushes in front of the work that depends on it, so a batch is
            // always empty when its frame ends.
            void Reset(ID3D12GraphicsCommandList* commandList) noexcept
            {
                m_Count = 0;
                m_CommandList = commandList;
                m_SubmittedBarriers = 0u;
                m_Submissions = 0u;
            }

            ID3D12GraphicsCommandList* Target() const noexcept { return m_CommandList; }

            // Forgets the list without recording what is pending. Teardown only: the
            // commands were never submitted, so there is nothing to keep in sync, and
            // the list is about to be destroyed.
            void Detach() noexcept
            {
                m_Count = 0;
                m_CommandList = nullptr;
            }

            ~BarrierBatch() noexcept { (void)Flush(); }

            BarrierBatch(const BarrierBatch&) = delete;
            BarrierBatch& operator=(const BarrierBatch&) = delete;

            // Records a transition and updates the caller's tracked state. A
            // resource already in `next` records nothing.
            void Transition(ID3D12Resource* resource,
                            D3D12_RESOURCE_STATES& current,
                            D3D12_RESOURCE_STATES next) noexcept;

            // UAV hazard. `resource` null means "every UAV the list has written".
            void Uav(ID3D12Resource* resource = nullptr) noexcept;

            // Submits everything recorded since the last call. Returns the number
            // of barriers that went out (0 when nothing was recorded).
            u32 Flush() noexcept;

            u32 Count() const noexcept { return m_Count; }
            bool Empty() const noexcept { return m_Count == 0u; }

            // Accounting for the frame's trace: barriers submitted, calls made, and
            // the difference between the two is what the batching saved.
            u64 SubmittedBarriers() const noexcept { return m_SubmittedBarriers; }
            u64 Submissions() const noexcept { return m_Submissions; }

        private:
            bool Record(const D3D12_RESOURCE_BARRIER& barrier) noexcept;

            ID3D12GraphicsCommandList* m_CommandList = nullptr;
            D3D12_RESOURCE_BARRIER m_Barriers[kCapacity] = {};
            u32 m_Count = 0;
            u64 m_SubmittedBarriers = 0;
            u64 m_Submissions = 0;
        };
    }
}
