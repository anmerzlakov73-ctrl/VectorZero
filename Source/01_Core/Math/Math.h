#pragma once

#include <cstdint>
#include <cmath>
#include <cfloat>
#include <limits>
#include <type_traits>

//
// Math.h - Engine-wide scalar foundation for the 01_Core/Math module.
//
// Conventions (see instructions.txt / Directory.Build.props):
//   * No exceptions, no RTTI, fast-math friendly, Level4 warnings as errors.
//   * All #include paths are relative to the Source/ root.
//   * Types are kept trivially copyable so they are SIMD / SoA friendly.
//

namespace VZ
{
    // ---- Fundamental scalar type aliases (engine-wide convention) ----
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

    namespace Math
    {
        // ---- Constants ----
        constexpr f64 Pi         = 3.14159265358979323846;
        constexpr f64 TwoPi      = 6.28318530717958647692;
        constexpr f64 HalfPi     = 1.57079632679489661923;
        constexpr f64 Sqrt2      = 1.41421356237309504880;
        constexpr f64 DegToRad   = Pi / 180.0;
        constexpr f64 RadToDeg   = 180.0 / Pi;

        constexpr f32 Epsilon    = 1.0e-5f;   // generic single-precision tolerance
        constexpr f32 EpsilonBig = 1.0e-3f;   // tolerance after world-space transforms
        constexpr f64 EpsilonD   = 1.0e-9;    // double-precision tolerance

        // ---- World coordinate resolution ----
        // 1 world unit == 1 / kWorldUnitsPerMeter meters. Using 64-bit signed
        // components this yields a range of roughly +/-9.0e15 meters with
        // sub-millimeter precision near the origin (see WorldPos.h).
        constexpr i64 kWorldUnitsPerMeter = 1024;

        // ---- Scalar helpers (constexpr where possible) ----
        template <typename T>
        requires std::is_arithmetic_v<T>
        constexpr T Min(T a, T b) noexcept { return a < b ? a : b; }

        template <typename T>
        requires std::is_arithmetic_v<T>
        constexpr T Max(T a, T b) noexcept { return a > b ? a : b; }

        template <typename T>
        requires std::is_arithmetic_v<T>
        constexpr T Clamp(T v, T lo, T hi) noexcept { return Min(Max(v, lo), hi); }

        template <typename T>
        requires std::is_arithmetic_v<T>
        constexpr T Lerp(T a, T b, T t) noexcept { return a + (b - a) * t; }

        template <typename T>
        requires std::is_arithmetic_v<T>
        constexpr T Abs(T v) noexcept { return v < T(0) ? -v : v; }

        template <typename T>
        requires std::is_arithmetic_v<T>
        constexpr T Sign(T v) noexcept { return static_cast<T>((v > T(0)) - (v < T(0))); }

        template <typename T>
        constexpr T Square(T v) noexcept { return v * v; }

        inline f32 Sqrt(f32 v) noexcept { return std::sqrt(v); }
        inline f64 Sqrt(f64 v) noexcept { return std::sqrt(v); }

        // Reciprocal square root. Accurate (1/sqrt), no division in hot expand paths
        // if a caller chains it; kept simple for Level4-clean, portable code.
        inline f32 InvSqrt(f32 v) noexcept { return 1.0f / std::sqrt(v); }
        inline f64 InvSqrt(f64 v) noexcept { return 1.0 / std::sqrt(v); }

        inline f32 Radians(f32 deg) noexcept { return deg * static_cast<f32>(DegToRad); }
        inline f64 Radians(f64 deg) noexcept { return deg * DegToRad; }
        inline f32 Degrees(f32 rad) noexcept { return rad * static_cast<f32>(RadToDeg); }
        inline f64 Degrees(f64 rad) noexcept { return rad * RadToDeg; }

        template <typename T>
        requires std::is_floating_point_v<T>
        constexpr bool NearlyEqual(T a, T b, T eps = static_cast<T>(Epsilon)) noexcept
        {
            return Abs(a - b) <= eps;
        }

        template <typename T>
        requires std::is_floating_point_v<T>
        bool IsFinite(T v) noexcept { return std::isfinite(v); }

        // Returns true when the whole 01_Core/Math module passes its internal
        // sanity checks. Intended for an early boot assertion in GameRuntime.
        bool SelfTest() noexcept;
    }
}
