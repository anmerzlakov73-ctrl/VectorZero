#pragma once

#include <cstdint>
#include "01_Core/Math/Math.h"

// AVX2 intrinsics. The whole engine is compiled with
// EnableEnhancedInstructionSet=AdvancedVectorExtensions2, so 256-bit SIMD is
// always available. We still keep a runtime HasAvx2() query for defensive code
// paths (e.g. picking a scalar fallback on unknown hardware).
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <immintrin.h>

//
// Simd.h - AVX2 lane wrappers.
//
//   * F32x8 : 8 packed single-precision lanes  (__m256)
//   * F64x4 : 4 packed double-precision lanes (__m256d)
//
// These mirror the engine's SoA (Structure-of-Arrays) layout: a hot loop
// processes 8 floats or 4 doubles per instruction. The WorldPos rebaser
// (WorldPos::RebaseSoA) is the primary consumer.
//

namespace VZ
{
    namespace Simd
    {
        // Runtime AVX2 capability probe (cross-compiler).
        inline bool HasAvx2() noexcept
        {
#if defined(__GNUC__) || defined(__clang__)
            return __builtin_cpu_supports("avx2") != 0;
#elif defined(_MSC_VER)
            int cpuInfo[4] = { 0, 0, 0, 0 };
            __cpuid(cpuInfo, 7);
            return (cpuInfo[1] & (1 << 5)) != 0; // EBX bit 5 = AVX2
#else
            return false;
#endif
        }

        // ----------------------------------------------------------------
        // F32x8 - 8 x float
        // ----------------------------------------------------------------
        struct alignas(32) F32x8
        {
            __m256 v;

            F32x8() noexcept = default;
            explicit F32x8(__m256 val) noexcept : v(val) {}
            F32x8(f32 a, f32 b, f32 c, f32 d, f32 e, f32 f, f32 g, f32 h) noexcept
                : v(_mm256_set_ps(h, g, f, e, d, c, b, a)) {}
            explicit F32x8(f32 s) noexcept : v(_mm256_set1_ps(s)) {}

            static F32x8 Load(const f32* p) noexcept { return F32x8(_mm256_loadu_ps(p)); }
            static F32x8 LoadAligned(const f32* p) noexcept { return F32x8(_mm256_load_ps(p)); }
            void Store(f32* p) const noexcept { _mm256_storeu_ps(p, v); }
            void StoreAligned(f32* p) const noexcept { _mm256_store_ps(p, v); }

            static F32x8 Zero() noexcept { return F32x8(_mm256_setzero_ps()); }

            F32x8 operator+(const F32x8& o) const noexcept { return F32x8(_mm256_add_ps(v, o.v)); }
            F32x8 operator-(const F32x8& o) const noexcept { return F32x8(_mm256_sub_ps(v, o.v)); }
            F32x8 operator*(const F32x8& o) const noexcept { return F32x8(_mm256_mul_ps(v, o.v)); }
            F32x8 operator/(const F32x8& o) const noexcept { return F32x8(_mm256_div_ps(v, o.v)); }
            F32x8 operator-()               const noexcept { return F32x8(_mm256_sub_ps(_mm256_setzero_ps(), v)); }

            F32x8 operator*(f32 s) const noexcept { return F32x8(_mm256_mul_ps(v, _mm256_set1_ps(s))); }
            F32x8 operator/(f32 s) const noexcept { return F32x8(_mm256_div_ps(v, _mm256_set1_ps(s))); }
        };

        inline F32x8 Min(F32x8 a, F32x8 b) noexcept { return F32x8(_mm256_min_ps(a.v, b.v)); }
        inline F32x8 Max(F32x8 a, F32x8 b) noexcept { return F32x8(_mm256_max_ps(a.v, b.v)); }
        inline F32x8 Abs(F32x8 a)  noexcept { return Max(a, -a); }
        inline F32x8 Sqrt(F32x8 a) noexcept { return F32x8(_mm256_sqrt_ps(a.v)); }
        inline F32x8 Rcp(F32x8 a)  noexcept { return F32x8(_mm256_rcp_ps(a.v)); }
        inline F32x8 Floor(F32x8 a) noexcept { return F32x8(_mm256_floor_ps(a.v)); }

        inline F32x8 Lerp(F32x8 a, F32x8 b, F32x8 t) noexcept { return a + (b - a) * t; }
        inline F32x8 Clamp(F32x8 v, F32x8 lo, F32x8 hi) noexcept { return Min(Max(v, lo), hi); }

        // Horizontal sum of all 8 lanes.
        inline f32 HorizontalSum(F32x8 a) noexcept
        {
            const __m128 low  = _mm256_castps256_ps128(a.v);
            const __m128 high = _mm256_extractf128_ps(a.v, 1);
            __m128 s = _mm_add_ps(low, high);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            return _mm_cvtss_f32(s);
        }

        // ----------------------------------------------------------------
        // F64x4 - 4 x double
        // ----------------------------------------------------------------
        struct alignas(32) F64x4
        {
            __m256d v;

            F64x4() noexcept = default;
            explicit F64x4(__m256d val) noexcept : v(val) {}
            F64x4(f64 a, f64 b, f64 c, f64 d) noexcept : v(_mm256_set_pd(d, c, b, a)) {}
            explicit F64x4(f64 s) noexcept : v(_mm256_set1_pd(s)) {}

            static F64x4 Load(const f64* p) noexcept { return F64x4(_mm256_loadu_pd(p)); }
            static F64x4 LoadAligned(const f64* p) noexcept { return F64x4(_mm256_load_pd(p)); }
            void Store(f64* p) const noexcept { _mm256_storeu_pd(p, v); }
            void StoreAligned(f64* p) const noexcept { _mm256_store_pd(p, v); }

            static F64x4 Zero() noexcept { return F64x4(_mm256_setzero_pd()); }

            F64x4 operator+(const F64x4& o) const noexcept { return F64x4(_mm256_add_pd(v, o.v)); }
            F64x4 operator-(const F64x4& o) const noexcept { return F64x4(_mm256_sub_pd(v, o.v)); }
            F64x4 operator*(const F64x4& o) const noexcept { return F64x4(_mm256_mul_pd(v, o.v)); }
            F64x4 operator/(const F64x4& o) const noexcept { return F64x4(_mm256_div_pd(v, o.v)); }
            F64x4 operator-()               const noexcept { return F64x4(_mm256_sub_pd(_mm256_setzero_pd(), v)); }

            F64x4 operator*(f64 s) const noexcept { return F64x4(_mm256_mul_pd(v, _mm256_set1_pd(s))); }
            F64x4 operator/(f64 s) const noexcept { return F64x4(_mm256_div_pd(v, _mm256_set1_pd(s))); }
        };

        inline F64x4 Min(F64x4 a, F64x4 b) noexcept { return F64x4(_mm256_min_pd(a.v, b.v)); }
        inline F64x4 Max(F64x4 a, F64x4 b) noexcept { return F64x4(_mm256_max_pd(a.v, b.v)); }
        inline F64x4 Sqrt(F64x4 a) noexcept { return F64x4(_mm256_sqrt_pd(a.v)); }

        inline f64 HorizontalSum(F64x4 a) noexcept
        {
            const __m128d low  = _mm256_castpd256_pd128(a.v);
            const __m128d high = _mm256_extractf128_pd(a.v, 1);
            __m128d s = _mm_add_pd(low, high);
            s = _mm_hadd_pd(s, s);
            return _mm_cvtsd_f64(s);
        }
    }
}
