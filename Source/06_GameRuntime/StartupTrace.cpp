#include "06_GameRuntime/StartupTrace.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

//
// StartupTrace.cpp - stderr + OutputDebugString tracing for startup paths.
//
// The write is deliberately fire-and-forget: tracing must never be the reason a
// launch fails, so every platform call is ignored and there is no buffering. The
// wide string is narrowed to ASCII because every message is ASCII by design.
//

namespace VZ
{
    namespace StartupTrace
    {
        void Write(const wchar_t* text) noexcept
        {
            if (text == nullptr) return;

#if defined(_MSC_VER)
            (void)OutputDebugStringW(text);

            const HANDLE errorHandle = GetStdHandle(STD_ERROR_HANDLE);
            if ((errorHandle == nullptr) || (errorHandle == INVALID_HANDLE_VALUE)) return;

            char ascii[512] = {};
            unsigned int length = 0;
            for (unsigned int i = 0; (text[i] != L'\0') && ((length + 2u) < sizeof(ascii)); ++i)
            {
                const wchar_t character = text[i];
                ascii[length] = (character < 0x80) ? static_cast<char>(character) : '?';
                ++length;
            }

            DWORD written = 0;
            (void)WriteFile(errorHandle, ascii, length, &written, nullptr);
#else
            (void)text;
#endif
        }
    }
}
