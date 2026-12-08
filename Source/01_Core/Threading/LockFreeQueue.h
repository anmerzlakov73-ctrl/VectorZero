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
        // capacity is rounded up to the next power of two.
        explicit LockFreeQueue(i32 capacity)
        {
            m_Capacity = 1;
            while (m_Capacity < capacity) m_Capacity <<= 1;
            m_Mask = m_Capacity - 1;

            m_Buffer = new Cell[m_Capacity];
            for (i32 i = 0; i < m_Capacity; ++i)
            {
                AtomicStoreRelease(&m_Buffer[i].Seq, static_cast<i64>(i));
            }
            AtomicStoreRelease(&m_EnqueuePos.v, 0);
            AtomicStoreRelease(&m_DequeuePos.v, 0);
        }

        ~LockFreeQueue()
        {
            delete[] m_Buffer;
        }

        LockFreeQueue(const LockFreeQueue&) = delete;
        LockFreeQueue& operator=(const LockFreeQueue&) = delete;

        i32 Capacity() const noexcept { return m_Capacity; }

        // Returns false when the queue is full.
        bool Enqueue(const T& item) noexcept
        {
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
        struct alignas(64) Cell
        {
            i64 Seq = 0;
            T   Value{};
        };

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
