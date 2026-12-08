#pragma once

#include <cstdint>
#include <cstddef>

//
// Atomics.h - STL-free atomic operations and memory barriers.
//
// The engine forbids heavy STL usage, so this wraps the compiler's native
// interlocked built-ins instead of <atomic>. Two back-ends are provided:
//   * MSVC  : _Interlocked* intrinsics + _mm_mfence / _ReadWriteBarrier
//   * GCC/Clang : __atomic_* built-ins
// Both expose the same small, acquire/release-aware API used by the lock-free
// structures in this module.
//
// MSVC pointer-cast notes:
//   The generic intrinsics are declared as
//       long    _InterlockedOr(long volatile*, long);
//       __int64 _InterlockedOr64(__int64 volatile*, __int64);
//   so every call site needs a `volatile long*` / `volatile __int64*`.
//   A single reinterpret_cast cannot drop `const` (that is error C2440), so the
//   read-only overloads strip it with const_cast FIRST and reinterpret after:
//       reinterpret_cast<volatile long*>(const_cast<volatile i32*>(p))
//   The mutable overloads are already non-const and need no const_cast.
//

#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>   // _mm_mfence
#endif

namespace VZ
{
    // Engine-wide scalar aliases (mirrors Math.h; identical redeclaration is fine
    // so this header is self-contained and free of module cross-dependencies).
    using i8  = std::int8_t;
    using u8  = std::uint8_t;
    using i16 = std::int16_t;
    using u16 = std::uint16_t;
    using i32 = std::int32_t;
    using u32 = std::uint32_t;
    using i64 = std::int64_t;
    using u64 = std::uint64_t;
    using f32 = float;
    using f64 = double;
    using usize = std::size_t;

    // Cache line size on all x86/x64 targets we target.
    constexpr std::size_t kCacheLineSize = 64;

    // Hard alignment to a cache line; use on hot, concurrently-accessed fields
    // (queue indices, counters) to eliminate false sharing.
#ifndef VZ_CACHE_ALIGN
#define VZ_CACHE_ALIGN alignas(64)
#endif

#if defined(_MSC_VER)
    // The MSVC intrinsics below only work through a `volatile long*` /
    // `volatile __int64*`; assert that the engine aliases map onto them exactly.
    static_assert(sizeof(i32) == sizeof(long), "MSVC interlocked intrinsics require a 32-bit long");
    static_assert(sizeof(i64) == sizeof(__int64), "MSVC interlocked intrinsics require a 64-bit __int64");
#endif

    // ---- Memory barriers ----
    inline void CompilerFence() noexcept
    {
#if defined(_MSC_VER)
        _ReadWriteBarrier();
#elif defined(__GNUC__) || defined(__clang__)
        __asm__ __volatile__("" ::: "memory");
#endif
    }

    inline void ThreadFenceAcquire() noexcept
    {
#if defined(_MSC_VER)
        _ReadWriteBarrier();
#elif defined(__GNUC__) || defined(__clang__)
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
    }

    inline void ThreadFenceRelease() noexcept
    {
#if defined(_MSC_VER)
        _ReadWriteBarrier();
#elif defined(__GNUC__) || defined(__clang__)
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    }

    inline void ThreadFenceSeqCst() noexcept
    {
#if defined(_MSC_VER)
        _mm_mfence();
#elif defined(__GNUC__) || defined(__clang__)
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#else
        CompilerFence();
#endif
    }

    // ---- 32-bit atomics ----
    inline i32 AtomicLoadAcquire(const volatile i32* p) noexcept
    {
#if defined(_MSC_VER)
        return static_cast<i32>(_InterlockedOr(
            reinterpret_cast<volatile long*>(const_cast<volatile i32*>(p)), 0));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
    }

    inline void AtomicStoreRelease(volatile i32* p, i32 v) noexcept
    {
#if defined(_MSC_VER)
        _InterlockedExchange(reinterpret_cast<volatile long*>(p), v);
#elif defined(__GNUC__) || defined(__clang__)
        __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
    }

    // Returns the previous value.
    inline i32 AtomicFetchAdd(volatile i32* p, i32 v) noexcept
    {
#if defined(_MSC_VER)
        return static_cast<i32>(_InterlockedExchangeAdd(
            reinterpret_cast<volatile long*>(p), v));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL);
#endif
    }

    // Returns the previous value.
    inline i32 AtomicFetchSub(volatile i32* p, i32 v) noexcept
    {
#if defined(_MSC_VER)
        return static_cast<i32>(_InterlockedExchangeAdd(
            reinterpret_cast<volatile long*>(p), -v));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_fetch_sub(p, v, __ATOMIC_ACQ_REL);
#endif
    }

    // Returns the previous value.
    inline i32 AtomicExchange(volatile i32* p, i32 v) noexcept
    {
#if defined(_MSC_VER)
        return static_cast<i32>(_InterlockedExchange(
            reinterpret_cast<volatile long*>(p), v));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_exchange_n(p, v, __ATOMIC_ACQ_REL);
#endif
    }

    // CAS. On failure, *expected is updated to the observed value. Returns true on success.
    inline bool AtomicCompareExchange(volatile i32* p, i32* expected, i32 desired) noexcept
    {
#if defined(_MSC_VER)
        const i32 found = static_cast<i32>(_InterlockedCompareExchange(
            reinterpret_cast<volatile long*>(p), desired, *expected));
        if (found == *expected) return true;
        *expected = found;
        return false;
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_compare_exchange_n(
            p, expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#endif
    }

    // ---- 64-bit atomics ----
    inline i64 AtomicLoadAcquire(const volatile i64* p) noexcept
    {
#if defined(_MSC_VER)
        return static_cast<i64>(_InterlockedOr64(
            reinterpret_cast<volatile __int64*>(const_cast<volatile i64*>(p)), 0));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
    }

    inline void AtomicStoreRelease(volatile i64* p, i64 v) noexcept
    {
#if defined(_MSC_VER)
        _InterlockedExchange64(reinterpret_cast<volatile __int64*>(p), v);
#elif defined(__GNUC__) || defined(__clang__)
        __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
    }

    inline i64 AtomicFetchAdd(volatile i64* p, i64 v) noexcept
    {
#if defined(_MSC_VER)
        return static_cast<i64>(_InterlockedExchangeAdd64(
            reinterpret_cast<volatile __int64*>(p), v));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL);
#endif
    }

    inline i64 AtomicFetchSub(volatile i64* p, i64 v) noexcept
    {
#if defined(_MSC_VER)
        return static_cast<i64>(_InterlockedExchangeAdd64(
            reinterpret_cast<volatile __int64*>(p), -v));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_fetch_sub(p, v, __ATOMIC_ACQ_REL);
#endif
    }

    inline i64 AtomicExchange(volatile i64* p, i64 v) noexcept
    {
#if defined(_MSC_VER)
        return static_cast<i64>(_InterlockedExchange64(
            reinterpret_cast<volatile __int64*>(p), v));
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_exchange_n(p, v, __ATOMIC_ACQ_REL);
#endif
    }

    inline bool AtomicCompareExchange(volatile i64* p, i64* expected, i64 desired) noexcept
    {
#if defined(_MSC_VER)
        const i64 found = static_cast<i64>(_InterlockedCompareExchange64(
            reinterpret_cast<volatile __int64*>(p), desired, *expected));
        if (found == *expected) return true;
        *expected = found;
        return false;
#elif defined(__GNUC__) || defined(__clang__)
        return __atomic_compare_exchange_n(
            p, expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#endif
    }
}
