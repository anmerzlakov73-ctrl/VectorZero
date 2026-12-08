#pragma once

//
// StartupTrace.h - stage tracing for a /SUBSYSTEM:WINDOWS process.
//
// The engine has no console, so a headless launch (CI, a redirected run) has no
// visible diagnostics unless the process writes them to the inherited stderr
// handle. StartupTrace::Write() does exactly that, and mirrors every line to
// OutputDebugString so the Visual Studio Output window shows the same trace.
//
// Kept in its own translation unit because writing to a HANDLE needs <Windows.h>,
// which stays out of every header in this tree.
//

namespace VZ
{
    namespace StartupTrace
    {
        // Appends an ASCII line to stderr (if the handle was inherited) and to the
        // debugger. Null-terminated, no formatting, no allocation.
        void Write(const wchar_t* text) noexcept;

        // Same, for text that is already ASCII (D3D12 debug-layer messages).
        void WriteAscii(const char* text) noexcept;

        // "<prefix>0x1234ABCD\n" - HRESULTs are the only thing that has to be
        // formatted, and hex keeps them recognisable.
        void WriteHex(const wchar_t* prefix, unsigned long value) noexcept;

        // Mirrors every line into this file as well (append). Set once from the
        // environment variable VZ_TRACE_FILE; used by CI, where stderr of a
        // /SUBSYSTEM:WINDOWS process survives a kill far less reliably than a file.
        void SetLogFileFromEnvironment() noexcept;

        // Traces an unhandled SEH exception (access violation, illegal instruction,
        // stack overflow) and terminates with the exception code. Without it the
        // process disappears into Windows Error Reporting: no trace, no exit code,
        // and the launcher waits for the reporting dialog instead of the process.
        void InstallCrashHandler() noexcept;
    }
}
