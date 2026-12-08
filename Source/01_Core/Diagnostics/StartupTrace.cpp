#include "01_Core/Diagnostics/StartupTrace.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

//
// StartupTrace.cpp - stderr + file + OutputDebugString tracing for startup paths.
//
// The engine has no console (/SUBSYSTEM:WINDOWS), so a headless launch has no
// diagnostics at all unless the process writes them somewhere. Two sinks are
// always fed - the inherited stderr handle and the debugger - and a third,
// optional one is a log file named by the VZ_TRACE_FILE environment variable.
// The file matters for CI: it survives a killed process, while a redirected
// handle of a process that never exits cleanly may not.
//
// Every write is fire-and-forget: tracing must never be the reason a launch
// fails, so all return values are ignored and nothing is buffered.
//

namespace VZ
{
    namespace StartupTrace
    {
#if defined(_MSC_VER)
        namespace
        {
            // Mirror-log handle; INVALID_HANDLE_VALUE when the feature is off.
            HANDLE g_LogFile = INVALID_HANDLE_VALUE;

            void WriteToLogFile(const char* ascii, unsigned int length) noexcept
            {
                if ((g_LogFile == nullptr) || (g_LogFile == INVALID_HANDLE_VALUE)) return;
                DWORD written = 0;
                (void)WriteFile(g_LogFile, ascii, length, &written, nullptr);
            }

            // Narrow a wide string to ASCII (every message in this tree is ASCII).
            unsigned int ToAscii(const wchar_t* text, char* destination, unsigned int capacity) noexcept
            {
                unsigned int length = 0;
                for (unsigned int i = 0; (text[i] != L'\0') && ((length + 2u) < capacity); ++i)
                {
                    const wchar_t character = text[i];
                    destination[length] = (character < 0x80) ? static_cast<char>(character) : '?';
                    ++length;
                }
                return length;
            }
        }

        void SetLogFileFromEnvironment() noexcept
        {
            if ((g_LogFile != nullptr) && (g_LogFile != INVALID_HANDLE_VALUE)) return;

            wchar_t path[512] = {};
            const DWORD length = GetEnvironmentVariableW(L"VZ_TRACE_FILE", path, 512u);
            if ((length == 0u) || (length >= 512u)) return;

            g_LogFile = CreateFileW(path,
                                    GENERIC_WRITE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    nullptr,
                                    CREATE_ALWAYS,
                                    FILE_ATTRIBUTE_NORMAL,
                                    nullptr);
        }

        namespace
        {
            LONG WINAPI CrashFilter(EXCEPTION_POINTERS* info) noexcept
            {
                Write(L"VectorZero: unhandled exception\n");
                if (info != nullptr)
                {
                    if (info->ExceptionRecord != nullptr)
                    {
                        WriteHex(L"  code=",
                                 static_cast<unsigned long>(info->ExceptionRecord->ExceptionCode));
                        WriteHex(L"  address=",
                                 static_cast<unsigned long>(
                                     reinterpret_cast<unsigned long long>(info->ExceptionRecord->ExceptionAddress)));
                    }
                }

                // Skip WER entirely: the exit code carries the exception code and
                // CI sees the failure instead of a 120 s timeout.
                TerminateProcess(GetCurrentProcess(),
                                 (info != nullptr) && (info->ExceptionRecord != nullptr)
                                     ? static_cast<UINT>(info->ExceptionRecord->ExceptionCode)
                                     : 1u);
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }

        void InstallCrashHandler() noexcept
        {
            // No WER dialog, no "critical error" box: this is a game loop, a crash
            // is reported through the trace and the exit code.
            (void)SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
            (void)SetUnhandledExceptionFilter(&CrashFilter);
        }

        void Write(const wchar_t* text) noexcept
        {
            if (text == nullptr) return;

            (void)OutputDebugStringW(text);

            char ascii[512] = {};
            const unsigned int length = ToAscii(text, ascii, static_cast<unsigned int>(sizeof(ascii)));
            if (length == 0u) return;

            const HANDLE errorHandle = GetStdHandle(STD_ERROR_HANDLE);
            if ((errorHandle != nullptr) && (errorHandle != INVALID_HANDLE_VALUE))
            {
                DWORD written = 0;
                (void)WriteFile(errorHandle, ascii, length, &written, nullptr);
            }
            WriteToLogFile(ascii, length);
        }

        void WriteAscii(const char* text) noexcept
        {
            if (text == nullptr) return;

            (void)OutputDebugStringA(text);

            unsigned int length = 0;
            while ((text[length] != '\0') && (length < 2047u)) ++length;
            if (length == 0u) return;

            const HANDLE errorHandle = GetStdHandle(STD_ERROR_HANDLE);
            if ((errorHandle != nullptr) && (errorHandle != INVALID_HANDLE_VALUE))
            {
                DWORD written = 0;
                (void)WriteFile(errorHandle, text, length, &written, nullptr);
            }
            WriteToLogFile(text, length);
        }

        void WriteHex(const wchar_t* prefix, unsigned long value) noexcept
        {
            wchar_t text[64] = {};
            unsigned int length = 0;

            if (prefix != nullptr)
            {
                for (unsigned int i = 0; (prefix[i] != L'\0') && ((length + 1u) < 64u); ++i) text[length++] = prefix[i];
            }

            text[length] = L'0';
            ++length;
            text[length] = L'x';
            ++length;

            const wchar_t digits[16] = { L'0', L'1', L'2', L'3', L'4', L'5', L'6', L'7',
                                         L'8', L'9', L'A', L'B', L'C', L'D', L'E', L'F' };
            for (int shift = 28; shift >= 0; shift -= 4)
            {
                text[length] = digits[(value >> shift) & 0xFu];
                ++length;
            }
            text[length] = L'\n';
            ++length;
            text[length] = L'\0';

            Write(text);
        }
#else
        void SetLogFileFromEnvironment() noexcept {}

        void InstallCrashHandler() noexcept {}

        void Write(const wchar_t* text) noexcept { (void)text; }

        void WriteAscii(const char* text) noexcept { (void)text; }

        void WriteHex(const wchar_t* prefix, unsigned long value) noexcept
        {
            (void)prefix;
            (void)value;
        }
#endif
    }
}
