#pragma once

#include <cstdint>
#include <cstddef>

//
// Input.h - keyboard / mouse state for the platform layer.
//
// Two sources feed the same state:
//   * WM_KEYDOWN / WM_KEYUP / WM_SYSKEYDOWN / WM_SYSKEYUP build both the polled
//     "is down" state and the per-frame *edge* state (pressed / released).
//     WM_KILLFOCUS drops every key, so a key released while another window had
//     focus can never stay stuck;
//   * WM_INPUT (Raw Input), used for relative mouse motion: it is unaffected by
//     pointer acceleration / the desktop cursor position and keeps reporting
//     motion when the cursor reaches the screen edge.
//
// Frame protocol expected by the render loop:
//     while (window.PumpMessages())   // messages accumulate edges + motion
//     {
//         ...update the camera using IsDown() / WasPressed() / MouseDeltaX()...
//         input.EndFrame();          // clears edges + motion deltas
//     }
// so edges stay visible for exactly one frame.
//
// No STL, no allocation: the state is a fixed 256-entry bitmap (one bit per
// virtual-key code) held in 64-byte aligned words so the per-frame cost is a
// handful of loads.
//
// <Windows.h> is included strictly by Input.cpp; this header only exposes
// primitive types, and messages travel as plain integers, so the header stays
// Win32-free and includable from anywhere.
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

    // Stable, engine-side key codes. The values are *not* Win32 virtual-key
    // codes on purpose: Input.cpp maps them, so the rest of the engine never
    // sees a VK_ macro.
    enum class Key : u32
    {
        Unknown = 0,
        W, A, S, D,
        Q, E, R, F, O, T, G, L,
        B,                                   // 'B': the terrain's scale references
        V,
        Space,
        LeftShift,
        LeftControl,
        LeftAlt,
        Escape,
        Digit1, Digit2, Digit3, Digit4,      // 1..4: the terrain's levels of detail
        Count
    };

    enum class MouseButton : u32
    {
        Left = 0,
        Right,
        Middle,
        Count
    };

    class Input
    {
    public:
        // One bit per virtual-key code (Win32 has 256 of them).
        static constexpr u32 kKeyCodeCount = 256;
        static constexpr u32 kWordCount = kKeyCodeCount / 64;

        Input() noexcept = default;
        ~Input() noexcept { Shutdown(); }

        Input(const Input&) = delete;
        Input& operator=(const Input&) = delete;

        // Registers Raw Input for the mouse on `windowHandle` (HWND).
        bool Initialize(void* windowHandle) noexcept;
        void Shutdown() noexcept;

        bool IsValid() const noexcept { return m_Initialized; }

        // Fills `state` from the OS and clears the previous frame's edges.
        // Call once per frame, right after the message pump.
        void EndFrame() noexcept;

        // Polled state (survives focus changes because it is re-read from the OS).
        bool IsDown(Key key) const noexcept;
        bool IsDown(MouseButton button) const noexcept;

        // Edge state, valid for the current frame only.
        bool WasPressed(Key key) const noexcept;
        bool WasReleased(Key key) const noexcept;
        bool WasPressed(MouseButton button) const noexcept;
        bool WasReleased(MouseButton button) const noexcept;

        // Raw mouse motion accumulated since the last EndFrame(), in device units.
        f32 MouseDeltaX() const noexcept { return m_MouseDeltaX; }
        f32 MouseDeltaY() const noexcept { return m_MouseDeltaY; }
        // Wheel notches (positive = away from the user), same frame window.
        f32 WheelDelta() const noexcept { return m_WheelDelta; }

        // Drops all motion/edges without touching the polled key state.
        void ResetTransientState() noexcept;

        // Hides the cursor and confines it to the window while the fly camera is
        // active (best effort: both calls are no-ops without a valid HWND).
        void SetMouseLook(bool enabled) noexcept;
        bool MouseLookEnabled() const noexcept { return m_MouseLook; }

        // Internal: called by Window::HandleMessage for every Win32 message.
        // Returns true when the message was consumed; `result` is then passed
        // back to Windows.
        bool HandleMessage(void* nativeHandle, u32 message, u64 wParam, i64 lParam, i64& result) noexcept;

    private:
        template <usize N>
        static void SetBit(u64 (&words)[N], u32 index) noexcept { words[index >> 6] |= (u64(1) << (index & 63u)); }
        template <usize N>
        static void ClearBit(u64 (&words)[N], u32 index) noexcept { words[index >> 6] &= ~(u64(1) << (index & 63u)); }
        template <usize N>
        static bool TestBit(const u64 (&words)[N], u32 index) noexcept { return (words[index >> 6] & (u64(1) << (index & 63u))) != 0; }

        // Raw Input handling for WM_INPUT (GetRawInputData + motion extraction).
        void HandleRawInput(i64 lParam) noexcept;

        void* m_WindowHandle = nullptr;     // HWND, kept for ClipCursor / focus logic

        // Each bitmap is self-contained: "down" is refreshed from the OS, the
        // two edge bitmaps are filled by the message pump.
        alignas(64) u64 m_Down[kWordCount] = {};
        alignas(64) u64 m_Pressed[kWordCount] = {};
        alignas(64) u64 m_Released[kWordCount] = {};
        alignas(64) u64 m_MouseDown[1] = {};
        alignas(64) u64 m_MousePressed[1] = {};
        alignas(64) u64 m_MouseReleased[1] = {};

        // Fixed raw-input staging block: RAWINPUT for a mouse is well under 64
        // bytes, so no heap traffic is needed.
        alignas(8) u8 m_RawInputBuffer[64] = {};

        // Anchor for the WM_MOUSEMOVE fallback path (absolute coordinates).
        f32 m_LastMoveX = 0.0f;
        f32 m_LastMoveY = 0.0f;

        f32 m_MouseDeltaX = 0.0f;
        f32 m_MouseDeltaY = 0.0f;
        f32 m_WheelDelta = 0.0f;
        bool m_HasMoveAnchor = false;
        bool m_Initialized = false;
        bool m_RawMouse = false;        // Raw Input registered for the mouse
        bool m_MouseLook = false;       // cursor hidden + clipped
    };
}
