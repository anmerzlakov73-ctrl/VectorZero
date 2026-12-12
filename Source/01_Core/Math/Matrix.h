#pragma once

#include "01_Core/Math/Math.h"
#include "01_Core/Math/Vector.h"

//
// Matrix.h - 4x4 matrix used by the renderer and the camera.
//
// Layout: row-major storage, column vectors, i.e. a point is transformed as
// v' = M * v and element (row, column) lives at m[row * 4 + column]. The
// translation therefore sits in the last *column*: m[3], m[7], m[11] - not in
// m[12..14], which would be the row-vector convention. This matches HLSL's
// mul(matrix, vector), which is how the shaders consume the matrices.
//
// Handedness: left-handed, z grows *into* the screen, clip depth maps to
// [0, 1] - the Direct3D convention. The matching HLSL declarations must be
// marked `row_major`, so the engine can upload this array byte-for-byte.
//
// Everything here is header-only and noexcept; the trigonometric builders are
// `inline` (not constexpr) because std::sin/std::cos only became constexpr in
// C++26.
//

namespace VZ
{
    struct alignas(16) Mat4
    {
        f32 m[16] = {};

        // ---- Element access ---------------------------------------------------
        constexpr f32  At(u32 row, u32 column) const noexcept { return m[row * 4u + column]; }
        constexpr f32& At(u32 row, u32 column) noexcept { return m[row * 4u + column]; }

        // ---- Common transforms ------------------------------------------------
        static constexpr Mat4 Identity() noexcept
        {
            Mat4 r;
            r.m[0] = 1.0f;
            r.m[5] = 1.0f;
            r.m[10] = 1.0f;
            r.m[15] = 1.0f;
            return r;
        }

        static constexpr Mat4 Zero() noexcept { return Mat4{}; }

        static constexpr Mat4 Translation(f32 x, f32 y, f32 z) noexcept
        {
            Mat4 r = Identity();
            r.m[3] = x;
            r.m[7] = y;
            r.m[11] = z;
            return r;
        }

        static constexpr Mat4 Translation(const Vec3& t) noexcept { return Translation(t.x, t.y, t.z); }

        static constexpr Mat4 Scale(f32 uniform) noexcept { return Scale(uniform, uniform, uniform); }

        static constexpr Mat4 Scale(f32 x, f32 y, f32 z) noexcept
        {
            Mat4 r;
            r.m[0] = x;
            r.m[5] = y;
            r.m[10] = z;
            r.m[15] = 1.0f;
            return r;
        }

        // Left-handed rotations: a positive angle turns the axis that follows it
        // cyclically (X -> Y -> Z -> X), so RotationX sends +Y to +Z, RotationY
        // sends +Z to +X and RotationZ sends +X to +Y. This is the same
        // convention as DirectXMath's XMMatrixRotation*, expressed for column
        // vectors.
        static inline Mat4 RotationX(f32 radians) noexcept
        {
            const f32 s = static_cast<f32>(std::sin(radians));
            const f32 c = static_cast<f32>(std::cos(radians));
            Mat4 r = Identity();
            r.m[5] = c;
            r.m[6] = -s;
            r.m[9] = s;
            r.m[10] = c;
            return r;
        }

        static inline Mat4 RotationY(f32 radians) noexcept
        {
            const f32 s = static_cast<f32>(std::sin(radians));
            const f32 c = static_cast<f32>(std::cos(radians));
            Mat4 r = Identity();
            r.m[0] = c;
            r.m[2] = s;
            r.m[8] = -s;
            r.m[10] = c;
            return r;
        }

        static inline Mat4 RotationZ(f32 radians) noexcept
        {
            const f32 s = static_cast<f32>(std::sin(radians));
            const f32 c = static_cast<f32>(std::cos(radians));
            Mat4 r = Identity();
            r.m[0] = c;
            r.m[1] = -s;
            r.m[4] = s;
            r.m[5] = c;
            return r;
        }

        // ---- Projection / view ------------------------------------------------

        // Left-handed perspective projection, vertical field of view in radians,
        // depth mapped to [0, farZ]. Aspect = width / height.
        static inline Mat4 PerspectiveFovLH(f32 fovYRadians, f32 aspect, f32 nearZ, f32 farZ) noexcept
        {
            const f32 yScale = 1.0f / static_cast<f32>(std::tan(fovYRadians * 0.5f));
            const f32 xScale = yScale / aspect;

            // Column-vector layout: row 2 produces clip z, row 3 produces w (= the
            // view-space depth), so the result is (z * f/(f-n) - nf/(f-n), z) and
            // the perspective divide maps near -> 0 and far -> 1.
            const f32 depthScale = farZ / (farZ - nearZ);
            const f32 depthBias = -(nearZ * farZ) / (farZ - nearZ);

            Mat4 r;
            r.m[0] = xScale;
            r.m[5] = yScale;
            r.m[10] = depthScale;
            r.m[11] = depthBias;
            r.m[14] = 1.0f;
            r.m[15] = 0.0f;
            return r;
        }

        // Left-handed view matrix from an eye position and a *direction*.
        //
        // The basis is exactly the one RenderCamera::Forward()/Right() build, and it
        // is left-handed by construction:
        //
        //   zAxis = normalize(direction)             forward, +Z into the screen
        //   xAxis = normalize(Cross(up, zAxis))      right: Cross((0,1,0), (0,0,1)) = (1,0,0)
        //   yAxis = Cross(zAxis, xAxis)              up:    Cross((0,0,1), (1,0,0)) = (0,1,0)
        //
        // Storage is the same as everywhere else in this class: column-vector maths,
        // so row r of the matrix holds the r-th basis vector and column 3 holds the
        // translation that moves the eye to the origin. Writing the basis vectors
        // into *columns* instead (as this function used to) stores the transpose:
        // that is the inverse rotation, so the world turned the wrong way and points
        // came out at the wrong depth whenever the camera was not axis-aligned.
        static inline Mat4 LookToLH(const Vec3& eye, const Vec3& direction, const Vec3& up) noexcept
        {
            const Vec3 zAxis = direction.Normalized();               // forward
            const Vec3 xAxis = up.Cross(zAxis).Normalized();         // right
            const Vec3 yAxis = zAxis.Cross(xAxis);                   // true up

            Mat4 r = Identity();
            r.m[0] = xAxis.x;  r.m[1] = xAxis.y;  r.m[2]  = xAxis.z;  r.m[3]  = -xAxis.Dot(eye);
            r.m[4] = yAxis.x;  r.m[5] = yAxis.y;  r.m[6]  = yAxis.z;  r.m[7]  = -yAxis.Dot(eye);
            r.m[8] = zAxis.x;  r.m[9] = zAxis.y;  r.m[10] = zAxis.z;  r.m[11] = -zAxis.Dot(eye);
            r.m[15] = 1.0f;
            return r;
        }

        // Left-handed look-at: same matrix, expressed with a target point.
        static inline Mat4 LookAtLH(const Vec3& eye, const Vec3& target, const Vec3& up) noexcept
        {
            return LookToLH(eye, target - eye, up);
        }

        // ---- Frustum planes ---------------------------------------------------

        // Writes the six planes of this view-projection as (normal.xyz, distance),
        // normalised, pointing *inwards*: a point is inside when
        //     dot(normal, point) + distance >= 0
        // `outPlanes` must hold 24 floats; the order is left, right, bottom, top, near,
        // far. In the space the matrix maps *from*, so a camera-relative matrix gives
        // camera-relative planes.
        //
        // It lives on Mat4 rather than on RenderCamera because it is pure matrix
        // algebra - the planes of a matrix, no camera state - and because the terrain's
        // culling test is compiled and run without a device (see the clipmap harness),
        // which a RenderCamera method would drag a .cpp into. RenderCamera::ExtractFrustumPlanes
        // is this function with the camera's name on it.
        //
        // Gribb/Hartmann: with v' = M*v and clip space (x, y, z, w), a point is inside
        // when -w <= x <= w (likewise y) and 0 <= z <= w. Each of those half-spaces is a
        // plane whose coefficients are a sum of matrix rows, because a row of the matrix
        // *is* the coefficient vector of one clip coordinate.
        void FrustumPlanes(f32* outPlanes) const noexcept
        {
            if (outPlanes == nullptr) return;

            // rows: r0 = clip x, r1 = clip y, r2 = clip z, r3 = clip w
            const f32 left[4]      = { m[0] + m[12], m[1] + m[13], m[2] + m[14], m[3] + m[15] };
            const f32 right[4]     = { m[12] - m[0], m[13] - m[1], m[14] - m[2], m[15] - m[3] };
            const f32 bottom[4]    = { m[4] + m[12], m[5] + m[13], m[6] + m[14], m[7] + m[15] };
            const f32 top[4]       = { m[12] - m[4], m[13] - m[5], m[14] - m[6], m[15] - m[7] };
            const f32 nearPlane[4] = { m[8], m[9], m[10], m[11] };
            const f32 farPlane[4]  = { m[12] - m[8], m[13] - m[9], m[14] - m[10], m[15] - m[11] };

            const f32* source[6] = { left, right, bottom, top, nearPlane, farPlane };
            for (u32 plane = 0u; plane < 6u; ++plane)
            {
                f32* destination = outPlanes + (plane * 4u);
                for (u32 component = 0u; component < 4u; ++component)
                {
                    destination[component] = source[plane][component];
                }

                // Normalised so that the distance term is metres: a degenerate plane (a
                // zero normal) is left as all zeros, which reads as "inside" and so never
                // culls on a broken matrix.
                const f32 lengthSquared = (destination[0] * destination[0]) +
                                          (destination[1] * destination[1]) +
                                          (destination[2] * destination[2]);
                if (lengthSquared > 0.0f)
                {
                    const f32 inverseLength = 1.0f / Math::Sqrt(lengthSquared);
                    destination[0] *= inverseLength;
                    destination[1] *= inverseLength;
                    destination[2] *= inverseLength;
                    destination[3] *= inverseLength;
                }
            }
        }

        // ---- Arithmetic -------------------------------------------------------
        Mat4 operator*(const Mat4& rhs) const noexcept
        {
            Mat4 r;
            for (u32 row = 0; row < 4u; ++row)
            {
                for (u32 column = 0; column < 4u; ++column)
                {
                    f32 sum = 0.0f;
                    for (u32 k = 0; k < 4u; ++k)
                        sum += m[row * 4u + k] * rhs.m[k * 4u + column];
                    r.m[row * 4u + column] = sum;
                }
            }
            return r;
        }

        // Applies the matrix to a point (w = 1) and drops w *without* the
        // perspective divide. Valid for affine matrices (translation, rotation,
        // scale, view); for a projection use the clip-space variant below.
        Vec3 TransformPoint(const Vec3& p) const noexcept
        {
            return Vec3(
                m[0] * p.x + m[1] * p.y + m[2]  * p.z + m[3],
                m[4] * p.x + m[5] * p.y + m[6]  * p.z + m[7],
                m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
        }

        // Full homogeneous transform: writes clip x/y/z/w for the point (p, 1).
        void TransformClip(const Vec3& p, f32 outXyzw[4]) const noexcept
        {
            outXyzw[0] = m[0] * p.x + m[1] * p.y + m[2]  * p.z + m[3];
            outXyzw[1] = m[4] * p.x + m[5] * p.y + m[6]  * p.z + m[7];
            outXyzw[2] = m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11];
            outXyzw[3] = m[12] * p.x + m[13] * p.y + m[14] * p.z + m[15];
        }
    };
}
