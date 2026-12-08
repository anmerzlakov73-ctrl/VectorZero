#include <Windows.h>

// WIN32_LEAN_AND_MEAN (set for the whole tree in Directory.Build.props) keeps the
// COM headers out of <Windows.h>, and dxcapi.h derives its interfaces from
// IUnknown/IStream - so they have to be pulled in explicitly, before dxcapi.h.
#include <Unknwn.h>
#include <ObjIdl.h>
#include <dxcapi.h>

#include <cstdint>
#include <cstddef>
#include <cstdio>

using i32 = std::int32_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

//
// 05_AssetCooker - offline shader compiler.
//
// Scans Assets/Shaders/shaders.manifest, compiles every listed entry point with
// dxcompiler.dll (loaded at run time, no import library) and writes the DXIL blobs
// into Assets/Cooked/Shaders/*.dxil. The runtime then only reads those files:
//
//   * no dxc.exe on the build machine is needed beyond the Windows SDK,
//   * no HLSL is compiled during a game launch,
//   * the runtime has no dependency on dxcompiler.dll/dxil.dll at all.
//
// usage:
//   AssetCooker.exe [--dxc-dir <dir>] <shadersDir> <cookedDir>
//
// dxcompiler.dll is searched for in this order:
//   1. --dxc-dir
//   2. the VZ_DXC_DIR environment variable
//   3. the directory of the executable itself
//   4. the Windows SDK install paths (bin\10.*\x64)
//   5. the PATH
//
// Exit codes: 0 ok, 1 usage, 2 dxcompiler.dll not found, 3 compile failure,
//             4 file system failure.
//

namespace
{
    constexpr i32 kMaxPath = 512;
    constexpr i32 kMaxLine = 512;

    // ---- error reporting ----------------------------------------------------
    void Fail(const char* message, const wchar_t* detail) noexcept
    {
        char buffer[kMaxPath * 2] = {};
        i32 length = 0;

        for (i32 i = 0; (message[i] != '\0') && (length < kMaxPath); ++i) buffer[length++] = message[i];
        if (detail != nullptr)
        {
            buffer[length++] = ':';
            buffer[length++] = ' ';
            for (i32 i = 0; (detail[i] != L'\0') && (length < (kMaxPath * 2 - 2)); ++i)
            {
                const wchar_t character = detail[i];
                buffer[length++] = (character < 0x80) ? static_cast<char>(character) : '?';
            }
        }
        buffer[length] = '\0';

        OutputDebugStringA(buffer);
        OutputDebugStringA("\n");
        (void)std::fputs(buffer, stderr);
        (void)std::fputs("\n", stderr);
    }

    // ---- dxcompiler.dll ------------------------------------------------------
    using DxcCreateInstanceProc = HRESULT(WINAPI*)(REFCLSID, REFIID, void**);

    struct DxcLibrary
    {
        HMODULE Module = nullptr;
        DxcCreateInstanceProc CreateInstance = nullptr;
        HMODULE Validator = nullptr;        // dxil.dll, if the folder had one

        // dxcompiler.dll calls LoadLibrary("dxil.dll") by plain name to sign and
        // validate the DXIL it produced. That search does *not* look in the folder
        // the compiler came from, so an SDK-hosted dxcompiler would fail with
        // "dxil.dll not found" unless the folder is made searchable first. Loading
        // the validator explicitly and adding the directory to the search path
        // covers both the SDK layout and a hand-copied one.
        void LoadValidator(const wchar_t* directory) noexcept
        {
            wchar_t path[kMaxPath] = {};
            i32 length = 0;
            for (i32 i = 0; (directory[i] != L'\0') && (length < (kMaxPath - 32)); ++i) path[length++] = directory[i];
            if ((length > 0) && (path[length - 1] != L'\\')) path[length++] = L'\\';

            const wchar_t* validatorName = L"dxil.dll";
            for (i32 i = 0; (validatorName[i] != L'\0') && (length < (kMaxPath - 1)); ++i) path[length++] = validatorName[i];
            path[length] = L'\0';

            if (Validator == nullptr)
            {
                Validator = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                                         LOAD_LIBRARY_SEARCH_SYSTEM32);
            }

            // Best effort: a compiler that does not need the validator ignores this.
            (void)SetDllDirectoryW(directory);
        }

        bool LoadFrom(const wchar_t* directory) noexcept
        {
            if ((directory == nullptr) || (directory[0] == L'\0')) return false;

            wchar_t path[kMaxPath] = {};
            i32 length = 0;
            for (i32 i = 0; (directory[i] != L'\0') && (length < (kMaxPath - 32)); ++i) path[length++] = directory[i];
            if ((length > 0) && (path[length - 1] != L'\\')) path[length++] = L'\\';

            const wchar_t* fileName = L"dxcompiler.dll";
            for (i32 i = 0; (fileName[i] != L'\0') && (length < (kMaxPath - 1)); ++i) path[length++] = fileName[i];
            path[length] = L'\0';

            // An explicit directory means exactly that directory: no DLL search path.
            Module = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                                    LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (Module == nullptr) return false;

            CreateInstance = reinterpret_cast<DxcCreateInstanceProc>(
                reinterpret_cast<void*>(GetProcAddress(Module, "DxcCreateInstance")));

            // From the search path the directory is unknown; the loader already
            // handled dependencies, so nothing else to do here.
            return CreateInstance != nullptr;
        }

        bool LoadFromSearchPath() noexcept
        {
            Module = LoadLibraryExW(L"dxcompiler.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                                                             LOAD_LIBRARY_SEARCH_USER_DIRS);
            if (Module == nullptr) return false;

            CreateInstance = reinterpret_cast<DxcCreateInstanceProc>(
                reinterpret_cast<void*>(GetProcAddress(Module, "DxcCreateInstance")));

            // From the search path the directory is unknown; the loader already
            // handled dependencies, so nothing else to do here.
            return CreateInstance != nullptr;
        }

    };

    bool DirectoryOfExecutable(wchar_t* buffer, i32 capacity) noexcept
    {
        const DWORD length = GetModuleFileNameW(nullptr, buffer, static_cast<DWORD>(capacity));
        if ((length == 0) || (length >= static_cast<DWORD>(capacity))) return false;

        for (i32 i = static_cast<i32>(length) - 1; i >= 0; --i)
        {
            if (buffer[i] == L'\\')
            {
                buffer[i] = L'\0';
                return true;
            }
        }
        return false;
    }

    // Looks for dxcompiler.dll in the Windows SDK: <kits>\bin\10.*\x64\.
    bool FindInWindowsSdk(wchar_t* outDirectory, i32 capacity) noexcept
    {
        wchar_t kitsRoot[kMaxPath] = {};
        const DWORD length = GetEnvironmentVariableW(L"ProgramFiles(x86)", kitsRoot,
                                                     static_cast<DWORD>(capacity));
        if ((length == 0) || (length >= static_cast<DWORD>(capacity))) return false;

        wchar_t pattern[kMaxPath] = {};
        i32 cursor = 0;
        for (i32 i = 0; (kitsRoot[i] != L'\0') && (cursor < (kMaxPath - 1)); ++i) pattern[cursor++] = kitsRoot[i];
        const wchar_t* suffix = L"\\Windows Kits\\10\\bin\\10.*";
        for (i32 i = 0; (suffix[i] != L'\0') && (cursor < (kMaxPath - 1)); ++i) pattern[cursor++] = suffix[i];
        pattern[cursor] = L'\0';

        WIN32_FIND_DATAW findData{};
        const HANDLE find = FindFirstFileW(pattern, &findData);
        if (find == INVALID_HANDLE_VALUE) return false;

        bool found = false;
        do
        {
            if ((findData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) continue;

            wchar_t candidate[kMaxPath] = {};
            i32 index = 0;
            for (i32 i = 0; (kitsRoot[i] != L'\0') && (index < (kMaxPath - 1)); ++i) candidate[index++] = kitsRoot[i];
            const wchar_t* middle = L"\\Windows Kits\\10\\bin\\";
            for (i32 i = 0; (middle[i] != L'\0') && (index < (kMaxPath - 1)); ++i) candidate[index++] = middle[i];
            for (i32 i = 0; (findData.cFileName[i] != L'\0') && (index < (kMaxPath - 1)); ++i)
            {
                candidate[index++] = findData.cFileName[i];
            }
            const wchar_t* tail = L"\\x64";
            for (i32 i = 0; (tail[i] != L'\0') && (index < (kMaxPath - 1)); ++i) candidate[index++] = tail[i];
            candidate[index] = L'\0';

            if (findData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
            {
                // Prefer the newest SDK that actually carries the compiler.
                wchar_t probe[kMaxPath] = {};
                i32 probeLength = 0;
                for (i32 i = 0; (candidate[i] != L'\0') && (probeLength < (kMaxPath - 1)); ++i) probe[probeLength++] = candidate[i];
                const wchar_t* fileName = L"\\dxcompiler.dll";
                for (i32 i = 0; (fileName[i] != L'\0') && (probeLength < (kMaxPath - 1)); ++i) probe[probeLength++] = fileName[i];
                probe[probeLength] = L'\0';

                if (GetFileAttributesW(probe) != INVALID_FILE_ATTRIBUTES)
                {
                    i32 copy = 0;
                    while ((copy < (capacity - 1)) && (candidate[copy] != L'\0'))
                    {
                        outDirectory[copy] = candidate[copy];
                        ++copy;
                    }
                    outDirectory[copy] = L'\0';
                    found = true;
                }
            }
        }
        while (FindNextFileW(find, &findData) != FALSE);

        (void)FindClose(find);
        return found;
    }

    // ---- file helpers --------------------------------------------------------
    bool ReadWholeFile(const wchar_t* path, void*& data, u64& size) noexcept
    {
        data = nullptr;
        size = 0;

        const HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;

        LARGE_INTEGER length{};
        if (!GetFileSizeEx(file, &length) || (length.QuadPart <= 0))
        {
            (void)CloseHandle(file);
            return false;
        }

        void* buffer = HeapAlloc(GetProcessHeap(), 0, static_cast<SIZE_T>(length.QuadPart));
        if (buffer == nullptr)
        {
            (void)CloseHandle(file);
            return false;
        }

        DWORD read = 0;
        const bool ok = ReadFile(file, buffer, static_cast<DWORD>(length.QuadPart), &read, nullptr) != FALSE;
        (void)CloseHandle(file);

        if (!ok || (read == 0))
        {
            (void)HeapFree(GetProcessHeap(), 0, buffer);
            return false;
        }

        data = buffer;
        size = read;
        return true;
    }

    bool WriteWholeFile(const wchar_t* path, const void* data, u64 size) noexcept
    {
        const HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;

        DWORD written = 0;
        const bool ok = WriteFile(file, data, static_cast<DWORD>(size), &written, nullptr) != FALSE;
        (void)CloseHandle(file);
        return ok && (written == static_cast<DWORD>(size));
    }

    // Creates every missing component of the path, like `mkdir -p`.
    //
    // Windows needs this one component at a time, and the drive letter is not a
    // directory: `CreateDirectoryW(L"D:")` fails with ACCESS_DENIED, which is why
    // the colon is skipped rather than passed to the API.
    bool EnsureDirectory(const wchar_t* path) noexcept
    {
        if ((path == nullptr) || (path[0] == L'\0')) return false;

        wchar_t partial[kMaxPath] = {};
        i32 length = 0;

        for (i32 i = 0; (path[i] != L'\0') && (length < (kMaxPath - 1)); ++i)
        {
            partial[length++] = path[i];
            partial[length] = L'\0';

            if (path[i] == L':') continue;                              // drive letter
            if ((path[i] != L'\\') && (path[i] != L'/')) continue;      // inside a component

            // "D:\\" is the root of a drive: there is nothing to create.
            if (length <= 3) continue;

            if (CreateDirectoryW(partial, nullptr) == FALSE)
            {
                const DWORD error = GetLastError();
                if ((error != ERROR_ALREADY_EXISTS) && (error != ERROR_PATH_NOT_FOUND)) return false;
            }
        }

        // The leaf itself (the loop above only fires on separators).
        while ((length > 0) && ((partial[length - 1] == L'\\') || (partial[length - 1] == L'/')))
        {
            partial[--length] = L'\0';
        }
        if (length == 0) return true;

        if (CreateDirectoryW(partial, nullptr) != FALSE) return true;
        return GetLastError() == ERROR_ALREADY_EXISTS;
    }

    // ---- text helpers --------------------------------------------------------
    bool EqualsNoCase(const char* left, const char* right) noexcept
    {
        for (i32 i = 0;; ++i)
        {
            char a = left[i];
            char b = right[i];
            if ((a >= 'A') && (a <= 'Z')) a = static_cast<char>(a - 'A' + 'a');
            if ((b >= 'A') && (b <= 'Z')) b = static_cast<char>(b - 'A' + 'a');
            if (a != b) return false;
            if (a == '\0') return true;
        }
    }

    i32 AsciiToWide(const char* text, wchar_t* out, i32 capacity) noexcept
    {
        i32 index = 0;
        while ((text[index] != '\0') && (index < (capacity - 1)))
        {
            out[index] = static_cast<wchar_t>(static_cast<unsigned char>(text[index]));
            ++index;
        }
        out[index] = L'\0';
        return index;
    }

    // Splits a manifest line into whitespace-separated tokens. Returns the count.
    i32 Tokenize(char* line, char** tokens, i32 capacity) noexcept
    {
        i32 count = 0;
        char* cursor = line;

        while ((*cursor != '\0') && (count < capacity))
        {
            while ((*cursor == ' ') || (*cursor == '\t') || (*cursor == '\r') || (*cursor == '\n')) ++cursor;
            if (*cursor == '\0') break;

            tokens[count++] = cursor;
            while ((*cursor != '\0') && (*cursor != ' ') && (*cursor != '\t') &&
                   (*cursor != '\r') && (*cursor != '\n'))
            {
                ++cursor;
            }
            if (*cursor != '\0') *cursor++ = '\0';
        }
        return count;
    }

    // ---- compilation ---------------------------------------------------------
    struct CompileJob
    {
        char Source[kMaxPath] = {};     // file name inside the shader directory
        char Entry[128] = {};
        char Profile[32] = {};
        char Output[kMaxPath] = {};     // file name inside the cooked directory
    };

    bool CompileOne(IDxcCompiler3* compiler,
                    IDxcIncludeHandler* includeHandler,
                    const wchar_t* sourceDirectory,
                    const wchar_t* outputDirectory,
                    const CompileJob& job) noexcept
    {
        wchar_t sourcePath[kMaxPath] = {};
        wchar_t outputPath[kMaxPath] = {};

        {
            i32 length = 0;
            for (i32 i = 0; (sourceDirectory[i] != L'\0') && (length < (kMaxPath - 1)); ++i) sourcePath[length++] = sourceDirectory[i];
            if ((length > 0) && (sourcePath[length - 1] != L'\\')) sourcePath[length++] = L'\\';
            length += AsciiToWide(job.Source, sourcePath + length, kMaxPath - length);
            sourcePath[length] = L'\0';
        }
        {
            i32 length = 0;
            for (i32 i = 0; (outputDirectory[i] != L'\0') && (length < (kMaxPath - 1)); ++i) outputPath[length++] = outputDirectory[i];
            if ((length > 0) && (outputPath[length - 1] != L'\\')) outputPath[length++] = L'\\';
            length += AsciiToWide(job.Output, outputPath + length, kMaxPath - length);
            outputPath[length] = L'\0';
        }

        void* text = nullptr;
        u64 textSize = 0;
        if (!ReadWholeFile(sourcePath, text, textSize))
        {
            Fail("cannot read shader source", sourcePath);
            return false;
        }

        DxcBuffer source{};
        source.Ptr = text;
        source.Size = static_cast<SIZE_T>(textSize);
        source.Encoding = DXC_CP_ACP;

        wchar_t entry[128] = {};
        wchar_t profile[32] = {};
        (void)AsciiToWide(job.Entry, entry, 128);
        (void)AsciiToWide(job.Profile, profile, 32);

        const wchar_t* arguments[] = {
            L"-T", profile,
            L"-E", entry,
            L"-HV", L"2021",       // HLSL 2021: required for the modern template rules
            L"-O3",
            L"-Qstrip_debug",      // no debug info in the shipped blob
            L"-Qstrip_reflect",    // and no reflection data either
            sourcePath             // so #include and error messages name the real file
        };

        IDxcResult* result = nullptr;
        const HRESULT compileResult = compiler->Compile(&source,
                                                       arguments,
                                                       static_cast<UINT32>(sizeof(arguments) / sizeof(arguments[0])),
                                                       includeHandler,
                                                       IID_PPV_ARGS(&result));

        (void)HeapFree(GetProcessHeap(), 0, text);

        if (FAILED(compileResult) || (result == nullptr))
        {
            Fail("dxcompiler failed to start a compile", sourcePath);
            if (result != nullptr) result->Release();
            return false;
        }

        HRESULT status = E_FAIL;
        (void)result->GetStatus(&status);

        if (FAILED(status))
        {
            // The compiler's own words: this is what makes a shader error fixable.
            IDxcBlobUtf8* errors = nullptr;
            if (SUCCEEDED(result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr)) &&
                (errors != nullptr))
            {
                if (errors->GetStringLength() > 0)
                {
                    const char* message = errors->GetStringPointer();
                    OutputDebugStringA(message);
                    OutputDebugStringA("\n");
                    (void)std::fputs(message, stderr);
                    (void)std::fputs("\n", stderr);
                }
                errors->Release();
            }
            result->Release();
            return false;
        }

        IDxcBlob* object = nullptr;
        if (FAILED(result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr)) ||
            (object == nullptr) || (object->GetBufferSize() == 0))
        {
            Fail("dxcompiler produced no DXIL blob", sourcePath);
            if (object != nullptr) object->Release();
            result->Release();
            return false;
        }

        const bool written = WriteWholeFile(outputPath, object->GetBufferPointer(), object->GetBufferSize());
        object->Release();
        result->Release();

        if (!written)
        {
            Fail("cannot write the cooked shader", outputPath);
            return false;
        }

        return true;
    }
}

int main(int argc, char** argv)
{
    const wchar_t* shadersDirectory = nullptr;
    const wchar_t* cookedDirectory = nullptr;
    wchar_t dxcDirectory[kMaxPath] = {};

    // ---- arguments -----------------------------------------------------------
    for (int i = 1; i < argc; ++i)
    {
        if (EqualsNoCase(argv[i], "--dxc-dir") && ((i + 1) < argc))
        {
            (void)AsciiToWide(argv[++i], dxcDirectory, kMaxPath);
            continue;
        }
        if (shadersDirectory == nullptr)
        {
            static wchar_t buffer[kMaxPath];
            (void)AsciiToWide(argv[i], buffer, kMaxPath);
            shadersDirectory = buffer;
            continue;
        }
        if (cookedDirectory == nullptr)
        {
            static wchar_t buffer[kMaxPath];
            (void)AsciiToWide(argv[i], buffer, kMaxPath);
            cookedDirectory = buffer;
        }
    }

    if ((shadersDirectory == nullptr) || (cookedDirectory == nullptr))
    {
        Fail("usage: AssetCooker.exe [--dxc-dir <dir>] <shadersDir> <cookedDir>", nullptr);
        return 1;
    }

    if (!EnsureDirectory(cookedDirectory))
    {
        Fail("cannot create the cooked shader directory", cookedDirectory);
        return 4;
    }

    // ---- locate dxcompiler.dll ----------------------------------------------
    DxcLibrary library;

    if ((dxcDirectory[0] != L'\0') && !library.LoadFrom(dxcDirectory))
    {
        Fail("dxcompiler.dll was not loadable from --dxc-dir", dxcDirectory);
        return 2;
    }

    if (library.Module == nullptr)
    {
        const DWORD environmentLength = GetEnvironmentVariableW(L"VZ_DXC_DIR", dxcDirectory, kMaxPath);
        if ((environmentLength > 0) && (environmentLength < kMaxPath) && library.LoadFrom(dxcDirectory))
        {
            // loaded from VZ_DXC_DIR
        }
    }

    if (library.Module == nullptr)
    {
        wchar_t exeDirectory[kMaxPath] = {};
        if (DirectoryOfExecutable(exeDirectory, kMaxPath)) (void)library.LoadFrom(exeDirectory);
    }

    if (library.Module == nullptr)
    {
        wchar_t sdkDirectory[kMaxPath] = {};
        if (FindInWindowsSdk(sdkDirectory, kMaxPath) && library.LoadFrom(sdkDirectory))
        {
            (void)std::fputs("dxcompiler.dll: Windows SDK\n", stdout);
        }
    }

    if (library.Module == nullptr) (void)library.LoadFromSearchPath();

    if (library.Module == nullptr)
    {
        Fail("dxcompiler.dll was not found (--dxc-dir, VZ_DXC_DIR, exe directory, "
             "the Windows SDK or PATH)", nullptr);
        return 2;
    }

    // ---- the compiler objects -----------------------------------------------
    IDxcUtils* utils = nullptr;
    IDxcCompiler3* compiler = nullptr;
    IDxcIncludeHandler* includeHandler = nullptr;

    if (FAILED(library.CreateInstance(CLSID_DxcUtils, IID_PPV_ARGS(&utils))) || (utils == nullptr))
    {
        Fail("DxcCreateInstance(CLSID_DxcUtils) failed", nullptr);
        return 2;
    }
    if (FAILED(library.CreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))) || (compiler == nullptr))
    {
        Fail("DxcCreateInstance(CLSID_DxcCompiler) failed", nullptr);
        utils->Release();
        return 2;
    }
    if (FAILED(utils->CreateDefaultIncludeHandler(&includeHandler)) || (includeHandler == nullptr))
    {
        Fail("IDxcUtils::CreateDefaultIncludeHandler failed", nullptr);
        compiler->Release();
        utils->Release();
        return 2;
    }

    // ---- read the manifest ---------------------------------------------------
    wchar_t manifestPath[kMaxPath] = {};
    {
        i32 length = 0;
        for (i32 i = 0; (shadersDirectory[i] != L'\0') && (length < (kMaxPath - 1)); ++i) manifestPath[length++] = shadersDirectory[i];
        if ((length > 0) && (manifestPath[length - 1] != L'\\')) manifestPath[length++] = L'\\';
        const wchar_t* fileName = L"shaders.manifest";
        for (i32 i = 0; (fileName[i] != L'\0') && (length < (kMaxPath - 1)); ++i) manifestPath[length++] = fileName[i];
        manifestPath[length] = L'\0';
    }

    void* manifestText = nullptr;
    u64 manifestSize = 0;
    if (!ReadWholeFile(manifestPath, manifestText, manifestSize))
    {
        Fail("cannot read the shader manifest (missing, or empty)", manifestPath);
        includeHandler->Release();
        compiler->Release();
        utils->Release();
        return 4;
    }

    // ---- compile every job ---------------------------------------------------
    char* line = static_cast<char*>(manifestText);
    char* const end = line + manifestSize;
    i32 compiled = 0;
    i32 failed = 0;

    while (line < end)
    {
        char* lineEnd = line;
        while ((lineEnd < end) && (*lineEnd != '\n')) ++lineEnd;
        if (lineEnd < end) *lineEnd++ = '\0';
        char* nextLine = lineEnd;

        char local[kMaxLine] = {};
        i32 copyLength = 0;
        for (char* cursor = line; (*cursor != '\0') && (copyLength < (kMaxLine - 1)); ++cursor)
        {
            local[copyLength++] = *cursor;
        }
        local[copyLength] = '\0';
        line = nextLine;

        char* trimmed = local;
        // '\r' included deliberately: a manifest checked out with CRLF line endings
        // otherwise turns every blank line into a one-token "malformed" line.
        while ((*trimmed == ' ') || (*trimmed == '\t') || (*trimmed == '\r')) ++trimmed;
        if ((*trimmed == '\0') || (*trimmed == '#')) continue;      // blank or comment

        char* tokens[4] = {};
        if (Tokenize(trimmed, tokens, 4) != 4)
        {
            Fail("malformed manifest line (expected: source entry profile output)", nullptr);
            ++failed;
            continue;
        }

        CompileJob job;
        for (i32 i = 0; (tokens[0][i] != '\0') && (i < kMaxPath - 1); ++i) job.Source[i] = tokens[0][i];
        for (i32 i = 0; (tokens[1][i] != '\0') && (i < 127); ++i) job.Entry[i] = tokens[1][i];
        for (i32 i = 0; (tokens[2][i] != '\0') && (i < 31); ++i) job.Profile[i] = tokens[2][i];
        for (i32 i = 0; (tokens[3][i] != '\0') && (i < kMaxPath - 1); ++i) job.Output[i] = tokens[3][i];

        if (CompileOne(compiler, includeHandler,
                       shadersDirectory, cookedDirectory, job))
        {
            ++compiled;
        }
        else
        {
            ++failed;
        }
    }

    (void)HeapFree(GetProcessHeap(), 0, manifestText);
    includeHandler->Release();
    compiler->Release();
    utils->Release();

    // ---- summary -------------------------------------------------------------
    {
        char summary[160] = {};
        i32 length = 0;
        const char* prefix = "cooked ";
        for (i32 i = 0; prefix[i] != '\0'; ++i) summary[length++] = prefix[i];
        summary[length++] = static_cast<char>('0' + (compiled % 10));
        const char* middle = " shader(s), ";
        for (i32 i = 0; middle[i] != '\0'; ++i) summary[length++] = middle[i];
        summary[length++] = static_cast<char>('0' + (failed % 10));
        const char* tail = " failed";
        for (i32 i = 0; tail[i] != '\0'; ++i) summary[length++] = tail[i];
        summary[length] = '\0';
        (void)std::fputs(summary, stdout);
        (void)std::fputs("\n", stdout);
        OutputDebugStringA(summary);
    }

    return (failed == 0) ? 0 : 3;
}
