#pragma once

#include "01_Core/Math/Matrix.h"
#include "01_Core/Math/Vector.h"

//
// FlyCamera.h - free-flying (6-DoF minus roll) debug camera.
//
// Controls, as wired in wWinMain.cpp:
//   W/S        - forward / backward along the view direction
//   A/D        - strafe left / right
//   Q/E        - down / up along world +Y
//   LeftShift  - move faster (FastMultiplier)
//   Mouse      - look around (Raw Input deltas, no pointer acceleration)
//   Wheel      - adjust the movement speed
//
// Orientation is yaw/pitch in radians (no roll), pitch clamped just short of
// straight up/down to keep the view matrix from degenerating.
//
// Left-handed to match Mat4::PerspectiveFovLH / LookAtLH: yaw 0 looks along +Z,
// yaw grows towards +X, pitch grows upwards.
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

    struct FlyCameraDesc
    {
        Vec3 Position = Vec3(0.0f, 0.0f, -6.0f);
        f32  Yaw = 0.0f;                        // radians
        f32  Pitch = 0.0f;                      // radians
        f32  FovYDegrees = 60.0f;
        f32  NearZ = 0.05f;
        f32  FarZ = 512.0f;
        f32  MoveSpeed = 6.0f;                  // world units per second
        f32  FastMultiplier = 4.0f;             // with LeftShift held
        f32  LookSensitivity = 0.0022f;         // radians per raw mouse unit
    };

    class FlyCamera
    {
    public:
        FlyCamera() noexcept = default;

        void Initialize(const FlyCameraDesc& desc) noexcept;

        // Consumes one frame of input. `deltaSeconds` must be clamped by the
        // caller (the demo uses the fixed camera update step, not wall clock).
        void Update(const Input& input, f32 deltaSeconds) noexcept;

        // Projection * view, ready to be uploaded as the root CBV.
        Mat4 ViewProjection(f32 aspect) const noexcept;
        Mat4 View() const noexcept;
        Mat4 Projection(f32 aspect) const noexcept;

        Vec3 Position() const noexcept { return m_Position; }
        Vec3 Forward() const noexcept;
        f32  MoveSpeed() const noexcept { return m_MoveSpeed; }
        void SetMoveSpeed(f32 unitsPerSecond) noexcept;

    private:
        Vec3 m_Position = Vec3(0.0f, 0.0f, -6.0f);
        f32  m_Yaw = 0.0f;
        f32  m_Pitch = 0.0f;
        f32  m_FovYDegrees = 60.0f;
        f32  m_NearZ = 0.05f;
        f32  m_FarZ = 512.0f;
        f32  m_MoveSpeed = 6.0f;
        f32  m_FastMultiplier = 4.0f;
        f32  m_LookSensitivity = 0.0022f;
    };
}
