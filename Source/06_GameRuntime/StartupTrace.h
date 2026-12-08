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
    }
}
