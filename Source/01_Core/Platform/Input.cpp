#include "01_Core/Platform/Input.h"

#if defined(_MSC_VER)
// The only translation unit besides Window.cpp that is allowed to see
// <Windows.h> in 01_Core; WIN32_LEAN_AND_MEAN/NOMINMAX come from
// Directory.Build.props.
#include <windows.h>
#endif

//
// Input.cpp - Win32 keyboard/mouse state and Raw Input plumbing.
//
// Keyboard: WM_KEYDOWN/WM_KEYUP (plus the WM_SYS* variants for Alt combinations)
// drive both the polled state and the one-frame edges. WM_KILLFOCUS clears every
// key so a release that happened while another window was foreground cannot be
// lost.
//
// Mouse motion: WM_INPUT delivers raw, acceleration-free deltas. The message is
// deliberately *not* consumed (DefWindowProc still has to see it), the motion is
// accumulated into m_MouseDeltaX/Y and reset by EndFrame(). When Raw Input could
// not be registered (rare: no mouse device, or a policy hook) the absolute
// WM_MOUSEMOVE coordinates are used instead, so the fly camera still works.
//

namespace VZ
{
    namespace
    {
        // Win32 virtual-key codes the camera needs. The numeric values are part of
        // the Win32 ABI and never change; spelling them out keeps this mapping
        // compilable in the portable syntax-check build (which includes no
        // <windows.h> at all), while the comment names what each one is.
        constexpr u32 kVkSpace     = 0x20;    // VK_SPACE
        constexpr u32 kVkLeftShift = 0xA0;    // VK_LSHIFT
        constexpr u32 kVkLeftCtrl  = 0xA2;    // VK_LCONTROL
        constexpr u32 kVkLeftAlt   = 0xA4;    // VK_LMENU
        constexpr u32 kVkEscape    = 0x1B;    // VK_ESCAPE

        // Engine key -> Win32 virtual-key code. Only the keys the camera needs.
        constexpr u32 VkFor(Key key) noexcept
        {
            switch (key)
            {
            case Key::W: return 'W';
            case Key::A: return 'A';
            case Key::S: return 'S';
            case Key::D: return 'D';
            case Key::Q: return 'Q';
            case Key::E: return 'E';
            case Key::R: return 'R';
            case Key::F: return 'F';
            case Key::O: return 'O';
            case Key::T: return 'T';
            case Key::G: return 'G';
            case Key::L: return 'L';
            case Key::B: return 'B';
            case Key::V: return 'V';
            case Key::Space: return kVkSpace;
            case Key::LeftShift: return kVkLeftShift;
            case Key::LeftControl: return kVkLeftCtrl;
            case Key::LeftAlt: return kVkLeftAlt;
            case Key::Escape: return kVkEscape;
            case Key::Digit1: return '1';
            case Key::Digit2: return '2';
            case Key::Digit3: return '3';
            case Key::Digit4: return '4';
            case Key::Unknown:
            case Key::Count:
            default: return 0;
            }
        }

        // Virtual-key codes outside 0..255 do not exist, but a stray wParam from a
        // synthetic message must not index out of bounds.
        constexpr bool IsValidKeyCode(u32 code) noexcept { return code < Input::kKeyCodeCount; }
    }

    bool Input::Initialize(void* windowHandle) noexcept
    {
        Shutdown();

        if (windowHandle == nullptr) return false;
        m_WindowHandle = windowHandle;

#if defined(_MSC_VER)
        RAWINPUTDEVICE device{};
        device.usUsagePage = 0x01;    // HID_USAGE_PAGE_GENERIC
        device.usUsage = 0x02;        // HID_USAGE_GENERIC_MOUSE
        device.dwFlags = 0;           // only while this window is in the foreground
        device.hwndTarget = static_cast<HWND>(windowHandle);

        // Missing Raw Input is not fatal: WM_MOUSEMOVE keeps the camera alive.
        m_RawMouse = (RegisterRawInputDevices(&device, 1, sizeof(device)) != FALSE);
#endif

        m_Initialized = true;
        ResetTransientState();
        return true;
    }

    void Input::Shutdown() noexcept
    {
        if (m_MouseLook) SetMouseLook(false);

#if defined(_MSC_VER)
        if (m_RawMouse)
        {
            RAWINPUTDEVICE device{};
            device.usUsagePage = 0x01;
            device.usUsage = 0x02;
            device.dwFlags = RIDEV_REMOVE;
            device.hwndTarget = nullptr;
            (void)RegisterRawInputDevices(&device, 1, sizeof(device));
        }
#endif

        m_WindowHandle = nullptr;
        m_RawMouse = false;
        m_MouseLook = false;
        m_Initialized = false;
        ResetTransientState();
    }

    void Input::EndFrame() noexcept
    {
        for (u32 i = 0; i < kWordCount; ++i)
        {
            m_Pressed[i] = 0;
            m_Released[i] = 0;
        }
        m_MousePressed[0] = 0;
        m_MouseReleased[0] = 0;
        m_MouseDeltaX = 0.0f;
        m_MouseDeltaY = 0.0f;
        m_WheelDelta = 0.0f;
    }

    void Input::ResetTransientState() noexcept
    {
        for (u32 i = 0; i < kWordCount; ++i)
        {
            m_Down[i] = 0;
            m_Pressed[i] = 0;
            m_Released[i] = 0;
        }
        m_MouseDown[0] = 0;
        m_MousePressed[0] = 0;
        m_MouseReleased[0] = 0;
        m_MouseDeltaX = 0.0f;
        m_MouseDeltaY = 0.0f;
        m_WheelDelta = 0.0f;
    }

    bool Input::IsDown(Key key) const noexcept
    {
        const u32 code = VkFor(key);
        return IsValidKeyCode(code) && TestBit(m_Down, code);
    }

    bool Input::IsDown(MouseButton button) const noexcept
    {
        const u32 index = static_cast<u32>(button);
        return (index < static_cast<u32>(MouseButton::Count)) && TestBit(m_MouseDown, index);
    }

    bool Input::WasPressed(Key key) const noexcept
    {
        const u32 code = VkFor(key);
        return IsValidKeyCode(code) && TestBit(m_Pressed, code);
    }

    bool Input::WasReleased(Key key) const noexcept
    {
        const u32 code = VkFor(key);
        return IsValidKeyCode(code) && TestBit(m_Released, code);
    }

    bool Input::WasPressed(MouseButton button) const noexcept
    {
        const u32 index = static_cast<u32>(button);
        return (index < static_cast<u32>(MouseButton::Count)) && TestBit(m_MousePressed, index);
    }

    bool Input::WasReleased(MouseButton button) const noexcept
    {
        const u32 index = static_cast<u32>(button);
        return (index < static_cast<u32>(MouseButton::Count)) && TestBit(m_MouseReleased, index);
    }

    void Input::SetMouseLook(bool enabled) noexcept
    {
        if (enabled == m_MouseLook) return;

#if defined(_MSC_VER)
        // ShowCursor is reference counted, so pair every call exactly once.
        (void)ShowCursor(enabled ? FALSE : TRUE);
        if (enabled)
        {
            // No `const HWND`: const-qualifying a handle typedef is either
            // invalid or means a const *pointee* depending on the SDK.
            HWND window = static_cast<HWND>(m_WindowHandle);
            RECT client{};
            if ((window != nullptr) && GetClientRect(window, &client))
            {
                POINT topLeft{ client.left, client.top };
                POINT bottomRight{ client.right, client.bottom };
                (void)ClientToScreen(window, &topLeft);
                (void)ClientToScreen(window, &bottomRight);
                const RECT clip{ topLeft.x, topLeft.y, bottomRight.x, bottomRight.y };
                (void)ClipCursor(&clip);
            }
        }
        else
        {
            (void)ClipCursor(nullptr);
        }
#endif

        m_MouseLook = enabled;
    }

    void Input::HandleRawInput(i64 lParam) noexcept
    {
#if defined(_MSC_VER)
        if (lParam == 0) return;

        UINT size = 0;
        const HRAWINPUT rawHandle = reinterpret_cast<HRAWINPUT>(static_cast<INT_PTR>(lParam));

        if (GetRawInputData(rawHandle, RID_INPUT, nullptr, &size, sizeof(RAWINPUTHEADER)) != 0u) return;
        if ((size == 0u) || (size > sizeof(m_RawInputBuffer))) return;
        if (GetRawInputData(rawHandle, RID_INPUT, m_RawInputBuffer, &size, sizeof(RAWINPUTHEADER)) != size) return;

        const auto* raw = reinterpret_cast<const RAWINPUT*>(m_RawInputBuffer);
        if (raw->header.dwType != RIM_TYPEMOUSE) return;

        const RAWMOUSE& mouse = raw->data.mouse;

        // MOUSE_MOVE_ABSOLUTE means a remote/tablet style device reports a
        // position, not a delta; converting it would need extra bookkeeping, so
        // those devices simply do not move the camera through this path.
        const bool relative = (mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0;
        if (relative)
        {
            m_MouseDeltaX += static_cast<f32>(mouse.lLastX);
            m_MouseDeltaY += static_cast<f32>(mouse.lLastY);
        }
#else
        (void)lParam;
#endif
    }

    bool Input::HandleMessage(void* nativeHandle, u32 message, u64 wParam, i64 lParam, i64& result) noexcept
    {
        if (!m_Initialized) return false;
        (void)nativeHandle;

#if defined(_MSC_VER)
        switch (message)
        {
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN:
        {
            const u32 code = static_cast<u32>(wParam);
            if (!IsValidKeyCode(code)) return false;
            // Bit 30 of lParam is set for auto-repeated keys: no new edge.
            const bool repeat = (static_cast<u64>(lParam) & (u64(1) << 30)) != 0;
            SetBit(m_Down, code);
            if (!repeat) SetBit(m_Pressed, code);
            return false;   // let DefWindowProc do its Alt/F10 bookkeeping
        }

        case WM_KEYUP:
        case WM_SYSKEYUP:
        {
            const u32 code = static_cast<u32>(wParam);
            if (!IsValidKeyCode(code)) return false;
            ClearBit(m_Down, code);
            SetBit(m_Released, code);
            return false;
        }

        case WM_KILLFOCUS:
            // Every key is "up" as far as this window is concerned.
            for (u32 i = 0; i < kWordCount; ++i) m_Down[i] = 0;
            m_MouseDown[0] = 0;
            return false;

        case WM_LBUTTONDOWN:
        case WM_RBUTTONDOWN:
        case WM_MBUTTONDOWN:
        {
            const u32 index = (message == WM_LBUTTONDOWN) ? 0u
                            : (message == WM_RBUTTONDOWN) ? 1u : 2u;
            SetBit(m_MouseDown, index);
            SetBit(m_MousePressed, index);
            result = 0;
            return true;
        }

        case WM_LBUTTONUP:
        case WM_RBUTTONUP:
        case WM_MBUTTONUP:
        {
            const u32 index = (message == WM_LBUTTONUP) ? 0u
                            : (message == WM_RBUTTONUP) ? 1u : 2u;
            ClearBit(m_MouseDown, index);
            SetBit(m_MouseReleased, index);
            result = 0;
            return true;
        }

        case WM_MOUSEWHEEL:
            m_WheelDelta += static_cast<f32>(GET_WHEEL_DELTA_WPARAM(static_cast<WPARAM>(wParam))) /
                            static_cast<f32>(WHEEL_DELTA);
            return false;

        case WM_INPUT:
            HandleRawInput(lParam);
            return false;    // DefWindowProc must still see WM_INPUT

        case WM_MOUSEMOVE:
            if (!m_RawMouse)
            {
                // Fallback path: absolute client coordinates, 16-bit signed halves.
                const f32 x = static_cast<f32>(static_cast<i16>(LOWORD(static_cast<DWORD_PTR>(lParam))));
                const f32 y = static_cast<f32>(static_cast<i16>(HIWORD(static_cast<DWORD_PTR>(lParam))));
                if (m_HasMoveAnchor)
                {
                    m_MouseDeltaX += x - m_LastMoveX;
                    m_MouseDeltaY += y - m_LastMoveY;
                }
                m_LastMoveX = x;
                m_LastMoveY = y;
                m_HasMoveAnchor = true;
            }
            return false;

        default:
            return false;
        }
#else
        (void)message;
        (void)wParam;
        (void)lParam;
        (void)result;
        return false;
#endif
    }
}
