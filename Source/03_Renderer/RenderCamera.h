#pragma once

#include "01_Core/Math/Matrix.h"
#include "01_Core/Math/Vector.h"
#include "01_Core/Math/WorldPos.h"

//
// RenderCamera.h - the camera the renderer draws with, in a 64-bit world.
//
// The problem this class exists to solve: a float position at ten kilometres is
// quantised to about a millimetre, and every matrix multiply then amplifies that
// into visible vertex jitter ("shimmer") that grows with distance from the origin.
// Storing the position in 32-bit floats therefore caps the usable world size no
// matter how good the projection is.
//
// Two rules make the jitter impossible instead of small:
//
//   1. The camera position is a 64-bit quantity. The authoritative value is a
//      Vec3d (double precision, metres); WorldPoint() exposes the same point as
//      the engine's fixed-point WorldPos (64-bit integer, 1/1024 m) for systems
//      that need exact integers.
//
//   2. The view matrix never contains the camera position. The camera is always
//      at (0, 0, 0) in view space, and object positions are rebased against the
//      camera *before* they are converted to float - see RelativeTo(), which
//      subtracts in double and only then narrows. A vertex ten kilometres away is
//      therefore translated by a small number (the offset to the camera), not by
//      a large one that float cannot represent.
//
// Geometry is left-handed, matching Mat4::PerspectiveFovLH / Mat4::LookAtLH:
// yaw 0 looks along +Z, yaw grows towards +X, pitch grows upwards.
//

namespace VZ
{
    // Engine-wide scalar aliases (identical redeclaration is fine, so this
    // header stays self-contained).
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

    class Input;

    struct RenderCameraDesc
    {
        Vec3d WorldPosition = Vec3d(0.0, 2.0, -60.0);   // metres, double precision
        f32   Yaw = 0.0f;                               // radians
        f32   Pitch = 0.0f;                             // radians
        f32   FovYDegrees = 60.0f;
        f32   NearZ = 0.1f;
        f32   FarZ = 12000.0f;                          // 12 km, so a 10 km field fits
        f32   MoveSpeed = 20.0f;                        // metres per second
        f32   FastMultiplier = 8.0f;                    // with LeftShift held
        f32   LookSensitivity = 0.0022f;                // radians per raw mouse unit
    };

    class RenderCamera
    {
    public:
        // View-space depth at which a point counts as "behind the camera". The
        // frustum planes are built from the projection, so this only guards the
        // degenerate case of an object exactly at the eye.
        static constexpr f64 kMinViewDepth = 0.0001;

        RenderCamera() noexcept = default;

        void Initialize(const RenderCameraDesc& desc) noexcept;

        // Consumes one frame of input (WASD/QE, mouse look, wheel speed).
        // `deltaSeconds` is clamped by the caller.
        void Update(const Input& input, f32 deltaSeconds) noexcept;

        // ---- position (64 bit) ----------------------------------------------
        const Vec3d& WorldPosition() const noexcept { return m_WorldPosition; }

        // The same point as exact fixed-point world coordinates (1/1024 m).
        WorldPos WorldPoint() const noexcept
        {
            return WorldPos::FromMeters(m_WorldPosition.x, m_WorldPosition.y, m_WorldPosition.z);
        }

        void SetWorldPosition(const Vec3d& position) noexcept { m_WorldPosition = position; }
        void Translate(const Vec3d& delta) noexcept { m_WorldPosition += delta; }

        // ---- rebasing --------------------------------------------------------
        // (worldPoint - camera) as a float vector: the subtraction happens in
        // double precision, so the result keeps full float accuracy no matter how
        // far from the origin both points are. This is the only place world
        // geometry is allowed to become float.
        Vec3 RelativeTo(const Vec3d& worldPoint) const noexcept
        {
            return Vec3(static_cast<f32>(worldPoint.x - m_WorldPosition.x),
                        static_cast<f32>(worldPoint.y - m_WorldPosition.y),
                        static_cast<f32>(worldPoint.z - m_WorldPosition.z));
        }

        f64 DistanceTo(const Vec3d& worldPoint) const noexcept;

        // ---- matrices (camera at the origin) ---------------------------------
        // Rotation only: the camera sits at (0,0,0), so nothing is ever translated
        // by a large amount inside float matrices.
        Mat4 View() const noexcept;
        Mat4 Projection(f32 aspect) const noexcept;
        Mat4 ViewProjection(f32 aspect) const noexcept;

        // ---- frustum ---------------------------------------------------------
        // Writes six planes as (normal.xyz, distance) with xyz already normalised,
        // pointing *inwards*: a sphere is inside when
        //     dot(normal, centre) + distance + radius >= 0
        // `outPlanes` must hold 24 floats. Order: left, right, bottom, top, near, far.
        // The planes are in the same camera-relative space as RelativeTo(), which is
        // exactly why the GPU culler can use them unchanged.
        static void ExtractFrustumPlanes(const Mat4& viewProjection, f32* outPlanes) noexcept;

        // ---- orientation -----------------------------------------------------
        Vec3 Forward() const noexcept;
        Vec3 Right() const noexcept;
        f32  Yaw() const noexcept { return m_Yaw; }

        // Turns the camera without an input device. This exists for the automated
        // lifetime run: a turning camera is exactly when phase 1's previous-frame
        // pyramid is stale and phase 2 has to rescue what opened up, so it is the
        // only way to prove the second phase does anything at all.
        void AddYaw(f32 radians) noexcept;
        f32  Pitch() const noexcept { return m_Pitch; }

        f32 MoveSpeed() const noexcept { return m_MoveSpeed; }
        void SetMoveSpeed(f32 metresPerSecond) noexcept;

        f32 NearZ() const noexcept { return m_NearZ; }
        f32 FarZ() const noexcept { return m_FarZ; }

    private:
        Vec3d m_WorldPosition = Vec3d(0.0, 2.0, -60.0);
        f32   m_Yaw = 0.0f;
        f32   m_Pitch = 0.0f;
        f32   m_FovYDegrees = 60.0f;
        f32   m_NearZ = 0.1f;
        f32   m_FarZ = 12000.0f;
        f32   m_MoveSpeed = 20.0f;
        f32   m_FastMultiplier = 8.0f;
        f32   m_LookSensitivity = 0.0022f;
    };
}
