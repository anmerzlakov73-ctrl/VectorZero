#include "01_Core/Math/WorldPos.h"
#include "01_Core/Math/Simd.h"

#include <immintrin.h>

//
// WorldPos.cpp - out-of-line implementation of the AVX2 batch rebaser.
// All other WorldPos methods are trivial and kept inline in the header.
//

    namespace VZ
    {
#if defined(__AVX2__) || defined(_M_AVX2)
        // AVX2 has no 4-wide int64 -> double conversion (that is AVX-512). We emulate
        // it by splitting each int64 into its high/low 32-bit signed parts, converting
        // both with the AVX2 _mm256_cvtepi32_pd, then reassembling:
        //     value = hi * 2^32 + lo_u      (lo_u = low 32 bits treated as unsigned)
        static inline __m256d Cvtepi64x4Pd(__m256i v) noexcept
        {
            // Gather the low / high 32-bit dwords of the four int64 lanes.
            const __m256i lo = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0));
            const __m256i hi = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(1, 3, 5, 7, 0, 0, 0, 0));

            const __m256d loD = _mm256_cvtepi32_pd(_mm256_castsi256_si128(lo));   // low 32 bits, signed
            const __m256d hiD = _mm256_cvtepi32_pd(_mm256_castsi256_si128(hi));   // high 32 bits, signed

            // Treat the low 32 bits as unsigned: add 2^32 when the signed value was
            // negative. Computed with integer sign-extension (0 or -1) and float math
            // so no reinterpret-cast bit tricks are needed.
            const __m256i loNeg = _mm256_srai_epi32(lo, 31);   // 0 or -1 (int32)
            const __m256d loU = _mm256_add_pd(
                loD,
                _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(loNeg)), _mm256_set1_pd(-4294967296.0)));

            return _mm256_add_pd(_mm256_mul_pd(hiD, _mm256_set1_pd(4294967296.0)), loU);
        }
#endif

        void WorldPos::RebaseSoA(
            const i64* xs, const i64* ys, const i64* zs,
            usize count,
            const WorldPos& origin,
            Vec3* out) noexcept
        {
            const f64 inv = 1.0 / static_cast<f64>(Math::kWorldUnitsPerMeter);
            const __m256d invV = _mm256_set1_pd(inv);

            usize i = 0;

#if defined(__AVX2__) || defined(_M_AVX2)
            if (Simd::HasAvx2())
            {
                // 4-wide i64 broadcast of the camera origin on each axis.
                const __m256i ox = _mm256_set1_epi64x(origin.X);
                const __m256i oy = _mm256_set1_epi64x(origin.Y);
                const __m256i oz = _mm256_set1_epi64x(origin.Z);

                // SoA layout: X values are contiguous, so a 256-bit load grabs 4 of them.
                for (; i + 4 <= count; i += 4)
                {
                    const __m256i xi = _mm256_sub_epi64(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&xs[i])), ox);
                    const __m256i yi = _mm256_sub_epi64(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ys[i])), oy);
                    const __m256i zi = _mm256_sub_epi64(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&zs[i])), oz);

                    // int64 -> double -> meters, four lanes at once.
                    const __m256d xf = _mm256_mul_pd(Cvtepi64x4Pd(xi), invV);
                    const __m256d yf = _mm256_mul_pd(Cvtepi64x4Pd(yi), invV);
                    const __m256d zf = _mm256_mul_pd(Cvtepi64x4Pd(zi), invV);

                    // Truncate doubles to floats (render offsets only need single precision).
                    f32 fx[4], fy[4], fz[4];
                    _mm_storeu_ps(fx, _mm256_cvtpd_ps(xf));
                    _mm_storeu_ps(fy, _mm256_cvtpd_ps(yf));
                    _mm_storeu_ps(fz, _mm256_cvtpd_ps(zf));

                    out[i + 0] = Vec3(fx[0], fy[0], fz[0]);
                    out[i + 1] = Vec3(fx[1], fy[1], fz[1]);
                    out[i + 2] = Vec3(fx[2], fy[2], fz[2]);
                    out[i + 3] = Vec3(fx[3], fy[3], fz[3]);
                }
            }
#endif

        // Scalar tail (also the full path when AVX2 is unavailable).
        for (; i < count; ++i)
        {
            out[i] = WorldPos(xs[i], ys[i], zs[i]).RelativeTo(origin);
        }
    }
}
