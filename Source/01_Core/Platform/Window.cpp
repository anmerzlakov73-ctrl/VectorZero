#include "01_Core/Platform/Window.h"
#include "01_Core/Platform/Input.h"

#if defined(_MSC_VER)
// The only translation unit in 01_Core that is allowed to see <Windows.h>;
// WIN32_LEAN_AND_MEAN/NOMINMAX come from Directory.Build.props (re-defining
// them here would be a C4005 warning).
#include <windows.h>
#endif

//
// Window.cpp - Win32 window implementation: class registration, creation,
// message pump and the window procedure that feeds Window::HandleMessage.
//
// The window procedure is a free function (it has to match WNDPROC, which is a
// Win32 type and therefore cannot appear in Window.h). The Window instance is
// threaded through GWLP_USERDATA: WM_NCCREATE stores it from CREATESTRUCTW and
// every later message reads it back.
//

namespace VZ
{
    namespace
    {
        constexpr wchar_t kWindowClassName[] = L"VectorZeroPlatformWindow";

        // Fixed-size frame: no WS_THICKFRAME / WS_MAXIMIZEBOX, so the client area
        // never changes size and the swap chain needs no resize path.
        constexpr DWORD kWindowStyle = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;

        ATOM g_WindowClassAtom = 0;

        LRESULT CALLBACK VzWindowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam)
        {
            if (message == WM_NCCREATE)
            {
                const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
            }

            auto* self = reinterpret_cast<Window*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
            if (self != nullptr)
            {
                i64 result = 0;
                if (self->HandleMessage(hwnd,
                                        static_cast<u32>(message),
                                        static_cast<u64>(wParam),
                                        static_cast<i64>(lParam),
                                        result))
                {
                    return static_cast<LRESULT>(result);
                }
            }
            return DefWindowProcW(hwnd, message, wParam, lParam);
        }
    }

    bool Window::Create(const WindowDesc& desc) noexcept
    {
        Destroy();

        HINSTANCE instance = GetModuleHandleW(nullptr);
        if (instance == nullptr) return false;

#if defined(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        // Best effort: must happen before the first window is created. Processes
        // that are already DPI-aware simply fail this call; that is fine.
        (void)SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
#endif

        if (g_WindowClassAtom == 0)
        {
            WNDCLASSEXW windowClass{};
            windowClass.cbSize = sizeof(windowClass);
            windowClass.style = CS_HREDRAW | CS_VREDRAW;
            windowClass.lpfnWndProc = &VzWindowProc;
            windowClass.hInstance = instance;
            windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
            windowClass.hbrBackground = nullptr;        // DX12 owns the client area
            windowClass.lpszClassName = kWindowClassName;

            g_WindowClassAtom = RegisterClassExW(&windowClass);
            if (g_WindowClassAtom == 0) return false;
        }

        // Grow the outer rect so the *client* area is exactly the requested size.
        RECT rect{};
        rect.right = static_cast<LONG>(desc.Width);
        rect.bottom = static_cast<LONG>(desc.Height);
        if (!AdjustWindowRect(&rect, kWindowStyle, FALSE)) return false;

        const i32 windowWidth = static_cast<i32>(rect.right - rect.left);
        const i32 windowHeight = static_cast<i32>(rect.bottom - rect.top);

        HWND window = CreateWindowExW(0,
                                      kWindowClassName,
                                      desc.Title,
                                      kWindowStyle,
                                      CW_USEDEFAULT, CW_USEDEFAULT,
                                      windowWidth, windowHeight,
                                      nullptr, nullptr, instance, this);
        if (window == nullptr) return false;

        // WM_NCCREATE already stored the handle; keep both paths in sync.
        m_Handle = window;
        m_CloseRequested = false;
        m_Minimized = false;

        // Show first, then read the client rect: a window that has never been
        // shown can still report the requested size, but only after the first
        // show are the non-client metrics final.
        if (desc.Visible)
        {
            (void)ShowWindow(window, SW_SHOW);

            // Belt and braces: if the session ignored SW_SHOW (a launcher that
            // forced STARTUPINFO.wShowWindow to SW_HIDE, a locked station, ...)
            // fall back to an explicit normal show so the window is never silently
            // invisible.
            if (!IsWindowVisible(window)) (void)ShowWindow(window, SW_SHOWNORMAL);

            (void)SetForegroundWindow(window);
            (void)UpdateWindow(window);
        }

        RECT client{};
        if (GetClientRect(window, &client))
        {
            m_Width = static_cast<u32>(client.right - client.left);
            m_Height = static_cast<u32>(client.bottom - client.top);
        }

        // A zero client area would make the swap chain impossible to create; ask
        // for a sane fallback instead of failing later with a cryptic code.
        if ((m_Width == 0u) || (m_Height == 0u))
        {
            m_Width = (desc.Width != 0u) ? desc.Width : 1280u;
            m_Height = (desc.Height != 0u) ? desc.Height : 720u;
        }
        return true;
    }

    bool Window::IsVisible() const noexcept
    {
        if (m_Handle == nullptr) return false;
        return IsWindowVisible(static_cast<HWND>(m_Handle)) != FALSE;
    }

    void Window::Destroy() noexcept
    {
        if (m_Handle != nullptr)
        {
            // WM_DESTROY posts WM_QUIT and clears m_Handle.
            (void)DestroyWindow(static_cast<HWND>(m_Handle));
            m_Handle = nullptr;
        }
    }

    bool Window::PumpMessages() noexcept
    {
        MSG message{};
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE))
        {
            if (message.message == WM_QUIT)
            {
                m_CloseRequested = true;
                break;
            }
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        return !m_CloseRequested;
    }

    bool Window::HandleMessage(void* nativeHandle, u32 message, u64 wParam, i64 lParam, i64& result) noexcept
    {
        // Input sees the message first: WM_INPUT and the mouse buttons are not
        // interesting to the window, but the window's own handling (Escape ->
        // close) must still run afterwards.
        if (m_Input != nullptr)
        {
            i64 inputResult = 0;
            if (m_Input->HandleMessage(nativeHandle, message, wParam, lParam, inputResult))
            {
                result = inputResult;
                return true;
            }
        }

        switch (message)
        {
        case WM_NCCREATE:
            // Sent before CreateWindowExW returns: this is where we learn the
            // HWND. Let DefWindowProc finish the non-client setup.
            m_Handle = nativeHandle;
            return false;

        case WM_SIZE:
            m_Width = static_cast<u32>(LOWORD(lParam));
            m_Height = static_cast<u32>(HIWORD(lParam));
            m_Minimized = (wParam == SIZE_MINIMIZED);
            result = 0;
            return true;

        case WM_CLOSE:
            m_CloseRequested = true;
            (void)DestroyWindow(static_cast<HWND>(m_Handle));
            result = 0;
            return true;

        case WM_DESTROY:
            m_Handle = nullptr;
            m_CloseRequested = true;
            PostQuitMessage(0);
            result = 0;
            return true;

        case WM_ERASEBKGND:
            // The back buffer is the background: never let GDI paint over it.
            result = 1;
            return true;

        case WM_PAINT:
        {
            PAINTSTRUCT paint{};
            HDC deviceContext = BeginPaint(static_cast<HWND>(m_Handle), &paint);
            (void)EndPaint(static_cast<HWND>(m_Handle), &paint);
            (void)deviceContext;
            result = 0;
            return true;
        }

        case WM_KEYDOWN:
            if (wParam == VK_ESCAPE)
            {
                (void)PostMessageW(static_cast<HWND>(m_Handle), WM_CLOSE, 0, 0);
                result = 0;
                return true;
            }
            return false;

        default:
            return false;
        }
    }
}
