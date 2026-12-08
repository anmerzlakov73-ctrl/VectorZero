#pragma once

#include <cstdint>
#include <cstddef>

//
// Window.h - native Win32 window wrapper for the platform layer.
//
// Owns a RegisterClassExW / CreateWindowExW pair, pumps the Win32 message queue
// and tracks the client-area size plus the "user wants to close" flag. The
// window is deliberately created without a resizable frame for this milestone:
// the swap chain is sized exactly once, so no resize path is needed yet.
//
// Visibility is explicit: Create() calls ShowWindow(hwnd, SW_SHOW) and then
// UpdateWindow(). SW_SHOWDEFAULT is deliberately *not* used, because it honours
// STARTUPINFO.wShowWindow - a launcher that passes SW_HIDE (some debuggers and
// shell runners do) would otherwise create a window nobody ever sees.
//
// <Windows.h> is included strictly by Window.cpp: this header only exposes
// primitive types, and the native handle travels as an opaque void* (HWND), so
// the platform header can be included by code that must stay Win32-free.
//
// Usage:
//     Window window;
//     WindowDesc desc;            // 1280x720 by default
//     if (!window.Create(desc)) return 1;
//     while (window.PumpMessages())
//     {
//         ...render with window.NativeHandle(), window.ClientWidth()...
//     }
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

    struct WindowDesc
    {
        const wchar_t* Title = L"VectorZero";
        u32 Width = 1280;       // client area, pixels
        u32 Height = 720;       // client area, pixels
        // Shows the window right after creation (SW_SHOW + UpdateWindow). Only an
        // automated run (the --smoke path) turns this off: the swap chain needs a
        // real HWND, but nothing has to be visible on a CI runner.
        bool Visible = true;
    };

    class Window
    {
    public:
        Window() noexcept = default;
        ~Window() noexcept { Destroy(); }

        Window(const Window&) = delete;
        Window& operator=(const Window&) = delete;

        // Registers the window class (once per process) and creates the window.
        bool Create(const WindowDesc& desc) noexcept;
        void Destroy() noexcept;

        // Drains the message queue for the calling thread. Returns false once the
        // window has been closed (WM_CLOSE / WM_DESTROY / WM_QUIT).
        bool PumpMessages() noexcept;

        bool IsCloseRequested() const noexcept { return m_CloseRequested; }
        bool IsMinimized() const noexcept { return m_Minimized; }
        bool IsValid() const noexcept { return m_Handle != nullptr; }

        // Native HWND as an opaque pointer (see Window.cpp for the cast).
        void* NativeHandle() const noexcept { return m_Handle; }

        // Routes every raw message to `input` before the window handles it, so
        // 01_Core/Platform keeps a single message path (keyboard, Raw Input, mouse
        // buttons all arrive here). Pass nullptr to detach.
        void AttachInput(Input* input) noexcept { m_Input = input; }

        // True when Windows considers the window visible. Creation shows the window
        // explicitly (SW_SHOW, with a SW_SHOWNORMAL fallback), so a launch that
        // "worked" but stayed hidden can be detected instead of assumed.
        bool IsVisible() const noexcept;

        // Current client area size, kept in sync with WM_SIZE.
        u32 ClientWidth() const noexcept { return m_Width; }
        u32 ClientHeight() const noexcept { return m_Height; }

        // Internal: invoked by the Win32 window procedure in Window.cpp.
        // `nativeHandle` is the HWND (opaque here). Returns true when the message
        // was consumed; `result` is then handed back to Windows as the LRESULT.
        bool HandleMessage(void* nativeHandle, u32 message, u64 wParam, i64 lParam, i64& result) noexcept;

    private:
        Input* m_Input = nullptr;       // optional, not owned
        void* m_Handle = nullptr;       // HWND
        u32   m_Width = 0;              // client width, pixels
        u32   m_Height = 0;             // client height, pixels
        bool  m_CloseRequested = false;
        bool  m_Minimized = false;
    };
}
