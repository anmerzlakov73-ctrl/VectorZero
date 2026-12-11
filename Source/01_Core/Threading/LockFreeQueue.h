#pragma once

#include "01_Core/Threading/Atomics.h"
#include <cstdint>

//
// LockFreeQueue.h - bounded MPMC / SPSC lock-free ring buffer.
//
// Implements the classic Vyukov bounded MPMC queue: a power-of-two ring of
// cache-line-padded cells, each carrying a sequence number that arbitrates
// producer/consumer ownership. This makes the same type correct for both
// single-producer/single-consumer and multi-producer/multi-consumer use.
//
// T must be trivially copyable (it is stored/copied by assignment).
//
// The cells come from the caller, never from the heap. That is not a style
// preference: `operator new` is the only thing in this tree that can throw
// std::bad_alloc, and with /EHsc-_ (no exception handling, _HAS_EXCEPTIONS=0) an
// escaping bad_alloc is a std::terminate() - a process that dies at startup with
// no trace, on exactly the machines where an allocator hook (antivirus, EDR, a
// constrained commit limit) refuses the block. A queue whose storage is a static
// array cannot fail that way: it either compiles or it does not.
//
//   alignas(64) LockFreeQueue<T>::Cell cells[LockFreeQueue<T>::CapacityFor(n)];
//   LockFreeQueue<T> queue(cells, n);
//
// False sharing is eliminated by:
//   * VZ_CACHE_ALIGN on the producer/consumer indices (separate cache lines)
//   * VZ_CACHE_ALIGN on each cell (one cell per cache line)
//

namespace VZ
{
    template <typename T>
    class LockFreeQueue
    {
    public:
        // One ring cell: the sequence number that arbitrates ownership plus the
        // value itself. Public only so the storage can be declared by the caller.
        struct alignas(64) Cell
        {
            i64 Seq = 0;
            T   Value{};
        };

        // Capacity is rounded up to the next power of two; this is how many cells
        // the caller's array must hold.
        static constexpr i32 CapacityFor(i32 capacity) noexcept
        {
            i32 rounded = 1;
            while ((rounded < capacity) && (rounded < (1 << 30))) rounded <<= 1;
            return rounded;
        }

        // No allocation, no destructor work: the caller owns the cells.
        LockFreeQueue(Cell* cells, i32 capacity) noexcept
        {
            const i32 rounded = CapacityFor(capacity);
            m_Buffer = cells;
            m_Capacity = (cells != nullptr) ? rounded : 0;
            m_Mask = (m_Capacity > 0) ? (m_Capacity - 1) : 0;
            if (m_Buffer != nullptr) Reset();
        }

        LockFreeQueue(const LockFreeQueue&) = delete;
        LockFreeQueue& operator=(const LockFreeQueue&) = delete;

        // Re-arms the queue for a fresh run: every cell free, both indices at zero.
        // Only legal when no producer or consumer is inside the queue - the job
        // system calls it after the workers are joined.
        void Reset() noexcept
        {
            if (m_Buffer == nullptr) return;
            for (i32 i = 0; i < m_Capacity; ++i)
            {
                AtomicStoreRelease(&m_Buffer[i].Seq, static_cast<i64>(i));
            }
            AtomicStoreRelease(&m_EnqueuePos.v, 0);
            AtomicStoreRelease(&m_DequeuePos.v, 0);
        }

        i32 Capacity() const noexcept { return m_Capacity; }
        bool IsValid() const noexcept { return (m_Buffer != nullptr) && (m_Capacity > 0); }

        // Returns false when the queue is full.
        bool Enqueue(const T& item) noexcept
        {
            if (m_Buffer == nullptr) return false;

            Cell* c = nullptr;
            i64 pos = AtomicLoadAcquire(&m_EnqueuePos.v);
            for (;;)
            {
                c = &m_Buffer[pos & m_Mask];
                const i64 seq = AtomicLoadAcquire(&c->Seq);
                const i64 dif = seq - pos;
                if (dif == 0)
                {
                    if (AtomicCompareExchange(&m_EnqueuePos.v, &pos, pos + 1))
                        break;
                }
                else if (dif < 0)
                {
                    return false;   // full
                }
                else
                {
                    pos = AtomicLoadAcquire(&m_EnqueuePos.v);
                }
            }
            c->Value = item;
            AtomicStoreRelease(&c->Seq, pos + 1);
            return true;
        }

        // Returns false when the queue is empty.
        bool Dequeue(T& out) noexcept
        {
            if (m_Buffer == nullptr) return false;

            Cell* c = nullptr;
            i64 pos = AtomicLoadAcquire(&m_DequeuePos.v);
            for (;;)
            {
                c = &m_Buffer[pos & m_Mask];
                const i64 seq = AtomicLoadAcquire(&c->Seq);
                const i64 dif = seq - (pos + 1);
                if (dif == 0)
                {
                    if (AtomicCompareExchange(&m_DequeuePos.v, &pos, pos + 1))
                        break;
                }
                else if (dif < 0)
                {
                    return false;   // empty
                }
                else
                {
                    pos = AtomicLoadAcquire(&m_DequeuePos.v);
                }
            }
            out = c->Value;
            AtomicStoreRelease(&c->Seq, pos + m_Capacity);   // == pos + mask + 1
            return true;
        }

    private:
        // One index per cache line so producers and consumers never bounce the
        // same line.
        struct alignas(64) PaddedI64
        {
            i64 v = 0;
        };

        Cell*   m_Buffer = nullptr;
        i32     m_Capacity = 0;
        i32     m_Mask = 0;
        PaddedI64 m_EnqueuePos;
        PaddedI64 m_DequeuePos;
    };
}
