#pragma once

#include <cstdint>
#include <immintrin.h>            // __m128 / SSE intrinsics for Vec4
#include "01_Core/Math/Math.h"

//
// Vector.h - Lightweight float vector types.
//
//   * Vec2 / Vec3 / Vec3d are scalar, trivially copyable, cache friendly.
//   * Vec4 is implemented on top of __m128 (SSE/AVX2 era) with explicit
//     intrinsics for add / sub / scale / dot / length / normalize.
//   * All types use member load/store to a contiguous float array, which is
//     the sanctioned, well-defined way to move data through SIMD registers
//     (no type-punning unions), so they stay Level4-clean.
//

namespace VZ
{
    // ---------------------------------------------------------------------
    // Vec2
    // ---------------------------------------------------------------------
    struct alignas(8) Vec2
    {
        f32 x = 0.0f;
        f32 y = 0.0f;

        Vec2() noexcept = default;
        constexpr Vec2(f32 x_, f32 y_) noexcept : x(x_), y(y_) {}

        static constexpr Vec2 Zero() noexcept { return Vec2(0.0f, 0.0f); }
        static constexpr Vec2 One()  noexcept { return Vec2(1.0f, 1.0f); }

        f32 LengthSq() const noexcept { return x * x + y * y; }
        f32 Length()   const noexcept { return Math::Sqrt(LengthSq()); }
        f32 Dot(const Vec2& o) const noexcept { return x * o.x + y * o.y; }

        Vec2 Normalized() const noexcept
        {
            const f32 l = Length();
            return l > 0.0f ? Vec2(x / l, y / l) : Vec2(0.0f, 0.0f);
        }

        Vec2 operator+(const Vec2& o) const noexcept { return Vec2(x + o.x, y + o.y); }
        Vec2 operator-(const Vec2& o) const noexcept { return Vec2(x - o.x, y - o.y); }
        Vec2 operator*(f32 s)        const noexcept { return Vec2(x * s, y * s); }
        Vec2 operator/(f32 s)        const noexcept { const f32 r = 1.0f / s; return Vec2(x * r, y * r); }

        Vec2& operator+=(const Vec2& o) noexcept { x += o.x; y += o.y; return *this; }
        Vec2& operator-=(const Vec2& o) noexcept { x -= o.x; y -= o.y; return *this; }
        Vec2& operator*=(f32 s)       noexcept { x *= s; y *= s; return *this; }

        bool operator==(const Vec2& o) const noexcept { return Math::NearlyEqual(x, o.x) && Math::NearlyEqual(y, o.y); }
        bool operator!=(const Vec2& o) const noexcept { return !(*this == o); }
    };

    // ---------------------------------------------------------------------
    // Vec3 (single precision)
    // ---------------------------------------------------------------------
    struct alignas(16) Vec3
    {
        f32 x = 0.0f;
        f32 y = 0.0f;
        f32 z = 0.0f;

        Vec3() noexcept = default;
        constexpr Vec3(f32 x_, f32 y_, f32 z_) noexcept : x(x_), y(y_), z(z_) {}

        static constexpr Vec3 Zero() noexcept { return Vec3(0.0f, 0.0f, 0.0f); }
        static constexpr Vec3 One()  noexcept { return Vec3(1.0f, 1.0f, 1.0f); }
        static constexpr Vec3 UnitX() noexcept { return Vec3(1.0f, 0.0f, 0.0f); }
        static constexpr Vec3 UnitY() noexcept { return Vec3(0.0f, 1.0f, 0.0f); }
        static constexpr Vec3 UnitZ() noexcept { return Vec3(0.0f, 0.0f, 1.0f); }

        f32 LengthSq() const noexcept { return x * x + y * y + z * z; }
        f32 Length()   const noexcept { return Math::Sqrt(LengthSq()); }
        f32 Dot(const Vec3& o) const noexcept { return x * o.x + y * o.y + z * o.z; }

        Vec3 Cross(const Vec3& o) const noexcept
        {
            return Vec3(
                y * o.z - z * o.y,
                z * o.x - x * o.z,
                x * o.y - y * o.x);
        }

        Vec3 Normalized() const noexcept
        {
            const f32 l = Length();
            return l > 0.0f ? Vec3(x / l, y / l, z / l) : Vec3(0.0f, 0.0f, 0.0f);
        }

        Vec3 operator+(const Vec3& o) const noexcept { return Vec3(x + o.x, y + o.y, z + o.z); }
        Vec3 operator-(const Vec3& o) const noexcept { return Vec3(x - o.x, y - o.y, z - o.z); }
        Vec3 operator*(f32 s)        const noexcept { return Vec3(x * s, y * s, z * s); }
        Vec3 operator/(f32 s)        const noexcept { const f32 r = 1.0f / s; return Vec3(x * r, y * r, z * r); }

        Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
        Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
        Vec3& operator*=(f32 s)       noexcept { x *= s; y *= s; z *= s; return *this; }

        bool operator==(const Vec3& o) const noexcept
        {
            return Math::NearlyEqual(x, o.x) && Math::NearlyEqual(y, o.y) && Math::NearlyEqual(z, o.z);
        }
        bool operator!=(const Vec3& o) const noexcept { return !(*this == o); }
    };

    inline Vec3 Clamp(const Vec3& v, const Vec3& lo, const Vec3& hi) noexcept
    {
        return Vec3(
            Math::Clamp(v.x, lo.x, hi.x),
            Math::Clamp(v.y, lo.y, hi.y),
            Math::Clamp(v.z, lo.z, hi.z));
    }
    inline Vec3 Lerp(const Vec3& a, const Vec3& b, f32 t) noexcept
    {
        return Vec3(
            Math::Lerp(a.x, b.x, t),
            Math::Lerp(a.y, b.y, t),
            Math::Lerp(a.z, b.z, t));
    }

    // ---------------------------------------------------------------------
    // Vec3d (double precision) - used for high-precision world deltas.
    // ---------------------------------------------------------------------
    struct alignas(16) Vec3d
    {
        f64 x = 0.0;
        f64 y = 0.0;
        f64 z = 0.0;

        Vec3d() noexcept = default;
        constexpr Vec3d(f64 x_, f64 y_, f64 z_) noexcept : x(x_), y(y_), z(z_) {}

        static constexpr Vec3d Zero() noexcept { return Vec3d(0.0, 0.0, 0.0); }

        f64 LengthSq() const noexcept { return x * x + y * y + z * z; }
        f64 Length()   const noexcept { return Math::Sqrt(LengthSq()); }
        f64 Dot(const Vec3d& o) const noexcept { return x * o.x + y * o.y + z * o.z; }

        Vec3d Cross(const Vec3d& o) const noexcept
        {
            return Vec3d(
                y * o.z - z * o.y,
                z * o.x - x * o.z,
                x * o.y - y * o.x);
        }

        Vec3d Normalized() const noexcept
        {
            const f64 l = Length();
            return l > 0.0 ? Vec3d(x / l, y / l, z / l) : Vec3d(0.0, 0.0, 0.0);
        }

        Vec3d operator+(const Vec3d& o) const noexcept { return Vec3d(x + o.x, y + o.y, z + o.z); }
        Vec3d operator-(const Vec3d& o) const noexcept { return Vec3d(x - o.x, y - o.y, z - o.z); }
        Vec3d operator*(f64 s)        const noexcept { return Vec3d(x * s, y * s, z * s); }

        Vec3d& operator+=(const Vec3d& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
        Vec3d& operator-=(const Vec3d& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }

        bool operator==(const Vec3d& o) const noexcept
        {
            return Math::NearlyEqual(x, o.x) && Math::NearlyEqual(y, o.y) && Math::NearlyEqual(z, o.z);
        }
    };

    // ---------------------------------------------------------------------
    // Vec4 - single-precision 4-vector backed by __m128.
    // ---------------------------------------------------------------------
    struct alignas(16) Vec4
    {
        f32 x = 0.0f;
        f32 y = 0.0f;
        f32 z = 0.0f;
        f32 w = 0.0f;

        Vec4() noexcept = default;
        Vec4(f32 x_, f32 y_, f32 z_, f32 w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}

        static Vec4 Zero() noexcept { return Vec4(0.0f, 0.0f, 0.0f, 0.0f); }
        static Vec4 Set(f32 s) noexcept
        {
            Vec4 r; _mm_store_ps(&r.x, _mm_set1_ps(s)); return r;
        }

        // Load/store the four components through a 16-byte aligned register.
        __m128 M() const noexcept { return _mm_load_ps(&x); }
        static Vec4 FromM(__m128 m) noexcept { Vec4 r; _mm_store_ps(&r.x, m); return r; }

        f32 Dot(const Vec4& o) const noexcept
        {
            // 4-lane dot product (SSE4.1 dp.ps): multiply then horizontal-sum.
            const __m128 d = _mm_dp_ps(M(), o.M(), 0xFF);
            return _mm_cvtss_f32(d);
        }
        f32 LengthSq() const noexcept { return Dot(*this); }
        f32 Length()   const noexcept { return Math::Sqrt(LengthSq()); }

        Vec4 Normalized() const noexcept
        {
            const f32 l = Length();
            return l > 0.0f ? (*this / l) : Zero();
        }

        Vec4 operator+(const Vec4& o) const noexcept { return FromM(_mm_add_ps(M(), o.M())); }
        Vec4 operator-(const Vec4& o) const noexcept { return FromM(_mm_sub_ps(M(), o.M())); }
        Vec4 operator*(const Vec4& o) const noexcept { return FromM(_mm_mul_ps(M(), o.M())); }
        Vec4 operator*(f32 s)        const noexcept { return FromM(_mm_mul_ps(M(), _mm_set1_ps(s))); }
        Vec4 operator/(f32 s)        const noexcept { return FromM(_mm_div_ps(M(), _mm_set1_ps(s))); }

        Vec4& operator+=(const Vec4& o) noexcept { *this = *this + o; return *this; }
        Vec4& operator-=(const Vec4& o) noexcept { *this = *this - o; return *this; }
        Vec4& operator*=(f32 s)       noexcept { *this = *this * s; return *this; }

        bool operator==(const Vec4& o) const noexcept
        {
            return Math::NearlyEqual(x, o.x) && Math::NearlyEqual(y, o.y) &&
                   Math::NearlyEqual(z, o.z) && Math::NearlyEqual(w, o.w);
        }
    };
}
