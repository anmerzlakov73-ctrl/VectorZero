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
#include <cstring>      // memcpy: the height map payload is copied as bytes, not as floats

// The cube and the meshlet builder are the *same* code the runtime uses, by
// design: the cooker bakes a table, the renderer validates it against these very
// tables and then uploads it. Two copies of the geometry would be two chances to
// disagree about what a triangle is.
#include "01_Core/Geometry/UnitCube.h"
#include "01_Core/Geometry/Meshlets.h"
#include "01_Core/Math/HeightField.h"
#include "01_Core/Texture/VTex.h"
#include "05_AssetCooker/TextureCompressor.h"

using i32 = std::int32_t;
using u32 = std::uint32_t;
using i64 = std::int64_t;   // the height map's range line prints signed centimetres
using u64 = std::uint64_t;

//
// 05_AssetCooker - offline shader compiler and geometry baker.
//
// Scans Assets/Shaders/shaders.manifest, compiles every listed entry point with
// dxcompiler.dll (loaded at run time, no import library) and writes the DXIL blobs
// into Assets/Cooked/Shaders/*.dxil. The runtime then only reads those files:
//
//   * no dxc.exe on the build machine is needed beyond the Windows SDK,
//   * no HLSL is compiled during a game launch,
//   * the runtime has no dependency on dxcompiler.dll/dxil.dll at all.
//
// It also bakes the unit cube into a meshlet table - clusters with a bounding
// sphere and a normal cone each - and writes it to
// <cookedDir>/../Meshes/unit_cube.meshlets.bin, next to the shaders it belongs
// with. The culling pass reads that file and nothing else, so the cluster split is
// a build artifact: change the mesh or the clustering, re-run the cooker.
//
// And it bakes the ground: a 2048 x 2048 R32_FLOAT height map over the 4 096 m the
// clipmap draws, written to <cookedDir>/../Terrain/world.heightmap.bin. The source
// is a user heightmap in <shadersDir>/../Terrain/heightmap.f32 (metres),
// heightmap.r16 or heightmap.raw (unsigned 16-bit, 0..65535 spanning -32..+32 m) -
// or, when there is none, the generated archipelago the terrain draws by default. The
// runtime uploads the blob as a texture and Terrain.vs.hlsl samples it; see
// 01_Core/Math/HeightField.h for the grid and the header.
//
// It also bakes two terrain arrays from <shadersDir>/../Terrain/Textures/: the
// albedo (sand, grass, dirt, rock - .tga, .bmp, .png, .jpg, ...) decoded
// with stb_image (a cooker-only dependency, never linked by the runtime),
// mip-mapped in linear light and BC1-encoded into
// <cookedDir>/../Terrain/terrain_albedo.vtex; and the normal maps
// (sand_normal, grass_normal, dirt_normal, rock_normal - same extensions),
// mip-mapped in plain code space and BC5-encoded into terrain_normals.vtex.
// With no files of either kind it writes the neutral stubs, so CI and a fresh
// clone always cook both. See Source/05_AssetCooker/TextureCompressor.h for the
// whole pipeline and 01_Core/Texture/VTex.h for the containers.
//
// usage:
//   AssetCooker.exe [--dxc-dir <dir>] <shadersDir> <cookedDir>
//   AssetCooker.exe --self-test        (in-memory unit tests: parsers, BC1/BC5, mips)
//
// dxcompiler.dll is searched for in this order:
//   1. --dxc-dir
//   2. the VZ_DXC_DIR environment variable
//   3. the directory of the executable itself
//   4. the Windows SDK install paths (bin\10.*\x64)
//   5. the PATH
//
// Exit codes: 0 ok, 1 usage, 2 dxcompiler.dll not found, 3 compile failure,
//             4 file system failure (including a mesh the builder refuses, a
//               height map or texture with the wrong size), 5 self-test failure.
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

    // "<the parent of `directory`>\<relative><fileName>".
    //
    // The cooked assets live in siblings of Assets\Cooked\Shaders - Meshes\, Terrain\ -
    // and both the cooker and the runtime derive them the same way instead of passing a
    // second directory on the command line. An empty `fileName` leaves the trailing
    // separator, which is what a directory path wants.
    bool SiblingPath(const wchar_t* directory, const wchar_t* relative,
                     const wchar_t* fileName, wchar_t (&out)[kMaxPath]) noexcept
    {
        out[0] = L'\0';
        if (directory == nullptr) return false;

        i32 length = 0;
        for (i32 i = 0; (directory[i] != L'\0') && (length < (kMaxPath - 1)); ++i)
        {
            out[length++] = directory[i];
        }
        out[length] = L'\0';

        while ((length > 0) && ((out[length - 1] == L'\\') || (out[length - 1] == L'/')))
        {
            --length;
        }
        while ((length > 0) && (out[length - 1] != L'\\') && (out[length - 1] != L'/'))
        {
            --length;
        }
        if (length == 0)
        {
            out[0] = L'\0';
            return false;
        }

        for (i32 i = 0; (relative != nullptr) && (relative[i] != L'\0') && (length < (kMaxPath - 1)); ++i)
        {
            out[length++] = relative[i];
        }
        for (i32 i = 0; (fileName != nullptr) && (fileName[i] != L'\0') && (length < (kMaxPath - 1)); ++i)
        {
            out[length++] = fileName[i];
        }
        out[length] = L'\0';
        return true;
    }

    // ---- text helpers --------------------------------------------------------
    void AppendText(char*& out, char* const end, const char* text) noexcept
    {
        if (text == nullptr) return;
        while ((*text != '\0') && (out < end)) *out++ = *text++;
        *out = '\0';
    }

    void AppendNumber(char*& out, char* const end, i64 value) noexcept
    {
        char digits[24] = {};
        i32 count = 0;
        const bool negative = (value < 0);
        u64 magnitude = negative ? (0ull - static_cast<u64>(value)) : static_cast<u64>(value);

        do
        {
            digits[count++] = static_cast<char>('0' + (magnitude % 10ull));
            magnitude /= 10ull;
        }
        while ((magnitude != 0ull) && (count < 23));

        if (negative && (out < end)) *out++ = '-';
        while ((count > 0) && (out < end)) *out++ = digits[--count];
        *out = '\0';
    }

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
        char Define[64] = {};           // optional -D name (empty = no define)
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

        wchar_t define[64] = {};
        if (job.Define[0] != '\0') (void)AsciiToWide(job.Define, define, 64);

        const wchar_t* arguments[16] = {};
        u32 argumentCount = 0;
        arguments[argumentCount++] = L"-T";
        arguments[argumentCount++] = profile;
        arguments[argumentCount++] = L"-E";
        arguments[argumentCount++] = entry;
        arguments[argumentCount++] = L"-HV";
        arguments[argumentCount++] = L"2021";     // HLSL 2021: modern template rules
        arguments[argumentCount++] = L"-O3";
        arguments[argumentCount++] = L"-Qstrip_debug";   // no debug info in the blob
        arguments[argumentCount++] = L"-Qstrip_reflect"; // no reflection data either
        if (define[0] != L'\0')
        {
            arguments[argumentCount++] = L"-D";
            arguments[argumentCount++] = define;
        }
        arguments[argumentCount++] = sourcePath;  // so #include and errors name the file

        IDxcResult* result = nullptr;
        const HRESULT compileResult = compiler->Compile(&source,
                                                       arguments,
                                                       argumentCount,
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

    // ---- the meshlet table ---------------------------------------------------
    //
    // <cookedDir> is ...\Assets\Cooked\Shaders, so the meshlets go into its
    // sibling. Same derivation the runtime uses (MeshletAsset::Load), which is why
    // the two can find each other without an environment variable.
    i32 CookUnitCubeMeshlets(const wchar_t* cookedDirectory) noexcept
    {
        wchar_t meshDirectory[kMaxPath] = {};
        i32 length = 0;
        for (i32 i = 0; (cookedDirectory[i] != L'\0') && (length < (kMaxPath - 1)); ++i)
        {
            meshDirectory[length++] = cookedDirectory[i];
        }
        while ((length > 0) && ((meshDirectory[length - 1] == L'\\') || (meshDirectory[length - 1] == L'/')))
        {
            --length;
        }
        while ((length > 0) && (meshDirectory[length - 1] != L'\\') && (meshDirectory[length - 1] != L'/'))
        {
            --length;
        }
        if (length == 0)
        {
            Fail("the cooked directory has no parent (cannot place Meshes)", cookedDirectory);
            return 4;
        }

        const wchar_t* meshes = L"Meshes\\";
        for (i32 i = 0; (meshes[i] != L'\0') && (length < (kMaxPath - 1)); ++i) meshDirectory[length++] = meshes[i];
        meshDirectory[length] = L'\0';

        if (!EnsureDirectory(meshDirectory))
        {
            Fail("cannot create the cooked mesh directory", meshDirectory);
            return 4;
        }

        using namespace VZ::Geometry;

        Meshlet meshlets[16] = {};
        u32 triangles[kUnitCubeIndexCount] = {};

        // The cooker bakes from *decoded* positions: the vertex table is SNORM16 now,
        // and the cluster table must describe the geometry the GPU will actually pull,
        // not the floats it was written from. Decoding is exact (+-1 corners), so the
        // blob below is byte-for-byte what it always was.
        f32 positions[kUnitCubeVertexCount * 3u] = {};
        for (u32 vertex = 0; vertex < kUnitCubeVertexCount; ++vertex)
        {
            DecodePosition(kUnitCubeVertices[vertex], &positions[vertex * 3u]);
        }

        MeshletBuildInput input{};
        input.Positions = positions;
        input.VertexCount = kUnitCubeVertexCount;
        input.PositionStrideFloats = 3;                 // position only: the colour left the vertex
        input.Indices = kUnitCubeIndices;
        input.TriangleCount = kUnitCubeTriangleCount;

        MeshletBuildOutput output{};
        output.Indices = triangles;
        output.Meshlets = meshlets;
        output.MeshletCapacity = 16;

        const u32 clusterCount = BuildMeshlets(input, output);
        if (clusterCount == 0u)
        {
            Fail("the meshlet builder refused the unit cube", nullptr);
            return 4;
        }

        // Header, triangle list, cluster table - one flat blob, so the runtime can
        // read it with a single call and validate it with one size comparison.
        const u64 blobBytes = MeshletBlobBytes(kUnitCubeTriangleCount, clusterCount);
        void* blob = HeapAlloc(GetProcessHeap(), 0, static_cast<SIZE_T>(blobBytes));
        if (blob == nullptr)
        {
            Fail("out of memory building the meshlet blob", nullptr);
            return 4;
        }

        MeshletBlobHeader header{};
        header.Magic = kMeshletBlobMagic;
        header.Version = kMeshletBlobVersion;
        header.VertexCount = kUnitCubeVertexCount;
        header.TriangleCount = kUnitCubeTriangleCount;
        header.MeshletCount = clusterCount;
        header.MaxTrianglesPerCluster = output.MaxTrianglesPerCluster;

        auto* cursor = static_cast<unsigned char*>(blob);
        for (u32 i = 0; i < sizeof(MeshletBlobHeader); ++i)
        {
            cursor[i] = reinterpret_cast<const unsigned char*>(&header)[i];
        }
        cursor += sizeof(MeshletBlobHeader);

        for (u32 i = 0; i < (kUnitCubeTriangleCount * 3u); ++i)
        {
            const unsigned char* source = reinterpret_cast<const unsigned char*>(&triangles[i]);
            for (u32 byte = 0; byte < 4u; ++byte) cursor[(i * 4u) + byte] = source[byte];
        }
        cursor += static_cast<std::size_t>(kUnitCubeTriangleCount) * 3u * 4u;

        for (u32 i = 0; i < clusterCount; ++i)
        {
            const unsigned char* source = reinterpret_cast<const unsigned char*>(&meshlets[i]);
            for (u32 byte = 0; byte < sizeof(Meshlet); ++byte) cursor[(i * sizeof(Meshlet)) + byte] = source[byte];
        }

        wchar_t path[kMaxPath] = {};
        i32 pathLength = 0;
        for (i32 i = 0; (meshDirectory[i] != L'\0') && (pathLength < (kMaxPath - 1)); ++i)
        {
            path[pathLength++] = meshDirectory[i];
        }
        const wchar_t* fileName = L"unit_cube.meshlets.bin";
        for (i32 i = 0; (fileName[i] != L'\0') && (pathLength < (kMaxPath - 1)); ++i)
        {
            path[pathLength++] = fileName[i];
        }
        path[pathLength] = L'\0';

        const bool written = WriteWholeFile(path, blob, blobBytes);
        (void)HeapFree(GetProcessHeap(), 0, blob);

        if (!written)
        {
            Fail("cannot write the cooked meshlet blob", path);
            return 4;
        }

        // One line of evidence, in the same shape as the shader summary: the CI
        // step prints it, and a changed cluster count shows up in the diff of the
        // job log rather than as a mysterious picture.
        char summary[192] = {};
        char* out = summary;
        char* const summaryEnd = summary + sizeof(summary) - 1;
        const char* head = "meshlets: unit cube ";
        while (*head != '\0') *out++ = *head++;
        auto appendNumber = [&out, summaryEnd](u32 value) noexcept
        {
            char digits[10] = {};
            i32 count = 0;
            do
            {
                digits[count++] = static_cast<char>('0' + (value % 10u));
                value /= 10u;
            }
            while ((value != 0u) && (count < 10));

            while ((count > 0) && (out < summaryEnd)) *out++ = digits[--count];
        };
        appendNumber(kUnitCubeVertexCount);
        const char* middle = " vertices, ";
        while (*middle != '\0') *out++ = *middle++;
        appendNumber(kUnitCubeTriangleCount);
        const char* toClusters = " triangles -> ";
        while (*toClusters != '\0') *out++ = *toClusters++;
        appendNumber(clusterCount);
        const char* tail = " clusters (widest ";
        while (*tail != '\0') *out++ = *tail++;
        appendNumber(output.MaxTrianglesPerCluster);
        const char* finish = " triangles), ";
        while (*finish != '\0') *out++ = *finish++;
        appendNumber(static_cast<u32>(blobBytes));
        const char* bytes = " bytes";
        while (*bytes != '\0') *out++ = *bytes++;
        *out = '\0';

        (void)std::fputs(summary, stdout);
        (void)std::fputs("\n", stdout);
        OutputDebugStringA(summary);
        OutputDebugStringA("\n");
        return 0;
    }

    // ---- the world height field ---------------------------------------------
    //
    // <shadersDir>  ...\Assets\Shaders         -> reads ...\Assets\Terrain\heightmap.*
    // <cookedDir>   ...\Assets\Cooked\Shaders  -> writes ...\Assets\Cooked\Terrain\
    //                                                    world.heightmap.bin
    //
    // One 2048 x 2048 R32_FLOAT height map over the 4 096 m the clipmap draws, in the
    // layout 01_Core/Math/HeightField.h defines: a 32-byte header and then the texels,
    // row 0 at z = -2048, x fastest. The runtime uploads it as a texture and its vertex
    // shader samples it, so the file *is* the ground - there is no second description of
    // it anywhere.
    //
    // The source is the first of these that exists:
    //
    //   heightmap.f32   2048*2048 little-endian floats, already in metres (16 MiB)
    //   heightmap.r16   2048*2048 unsigned 16-bit samples, 0..65535 spanning -32..+32 m
    //   heightmap.raw   the same samples under the name tools usually give them
    //
    // and the archipelago (HeightField::FillArchipelago) when none of them is there: the
    // deterministic 4 km tropical world the terrain is drawn in - four macro islands of
    // 1-2 km whose mountain massifs follow the width of the land, islets capped at their
    // 15-50 m hills, lagoons and straits, carved by simulated water and slumped to the
    // angle of repose. The whole pipeline is inline in the shared header, so the runtime's
    // fallback and this bake cannot disagree about the shape of the ground.
    //
    // A source file that exists with the wrong size is a *failure*, not a fallback. A
    // heightmap someone dropped in and believes is being used must never be silently
    // replaced by the generator - that is a bug report nobody can reproduce.
    i32 CookWorldHeightmap(const wchar_t* shadersDirectory, const wchar_t* cookedDirectory) noexcept
    {
        using namespace VZ::HeightField;

        wchar_t terrainDirectory[kMaxPath] = {};
        if (!SiblingPath(cookedDirectory, L"Terrain\\", L"", terrainDirectory))
        {
            Fail("the cooked directory has no parent (cannot place Terrain)", cookedDirectory);
            return 4;
        }
        if (!EnsureDirectory(terrainDirectory))
        {
            Fail("cannot create the cooked terrain directory", terrainDirectory);
            return 4;
        }

        // The field itself, in a static buffer: 16 MiB of a fixed size, in a one-shot
        // process that has no reason to allocate it.
        static f32 heights[kSide * kSide] = {};

        struct Source
        {
            const wchar_t* WideName;
            const char*    AsciiName;       // for the trace line
            bool           HalfPrecision;   // unsigned 16-bit samples rather than floats
        };

        const Source sources[3] = {
            { L"heightmap.f32", "heightmap.f32", false },
            { L"heightmap.r16", "heightmap.r16", true  },
            { L"heightmap.raw", "heightmap.raw", true  },
        };

        const char* provenance = "the archipelago";
        bool found = false;

        for (i32 index = 0; (index < 3) && !found; ++index)
        {
            wchar_t path[kMaxPath] = {};
            if (!SiblingPath(shadersDirectory, L"Terrain\\", sources[index].WideName, path)) break;

            void* bytes = nullptr;
            u64 size = 0;
            if (!ReadWholeFile(path, bytes, size)) continue;    // not there: try the next name

            const u64 expected = sources[index].HalfPrecision
                                     ? (static_cast<u64>(kSide) * static_cast<u64>(kSide) * 2u)
                                     : kPayloadBytes;
            if (size != expected)
            {
                char message[192] = {};
                char* out = message;
                char* const end = message + sizeof(message) - 1;
                AppendText(out, end, "a source height map has the wrong size: expected ");
                AppendNumber(out, end, static_cast<i64>(expected));
                AppendText(out, end, " bytes, got ");
                AppendNumber(out, end, static_cast<i64>(size));
                Fail(message, path);
                (void)HeapFree(GetProcessHeap(), 0, bytes);
                return 4;
            }

            const unsigned char* source = static_cast<const unsigned char*>(bytes);
            if (sources[index].HalfPrecision)
            {
                // 0..65535 spans -32..+32 m: 65 535 steps over 64 m is 0.98 mm, finer
                // than the 0.5 m texel it lands on, so the conversion costs nothing.
                for (u32 texel = 0; texel < (kSide * kSide); ++texel)
                {
                    const u32 sample = static_cast<u32>(source[texel * 2u]) |
                                       (static_cast<u32>(source[(texel * 2u) + 1u]) << 8u);
                    heights[texel] = ((static_cast<f32>(sample) / 65535.0f) - 0.5f) * 64.0f;
                }
            }
            else
            {
                for (u32 texel = 0; texel < (kSide * kSide); ++texel)
                {
                    const u32 word = static_cast<u32>(source[texel * 4u]) |
                                     (static_cast<u32>(source[(texel * 4u) + 1u]) << 8u) |
                                     (static_cast<u32>(source[(texel * 4u) + 2u]) << 16u) |
                                     (static_cast<u32>(source[(texel * 4u) + 3u]) << 24u);
                    f32 value = 0.0f;
                    std::memcpy(&value, &word, sizeof(value));
                    heights[texel] = value;
                }
            }

            provenance = sources[index].AsciiName;
            found = true;
            (void)HeapFree(GetProcessHeap(), 0, bytes);
        }

        if (!found)
        {
            // The generator, whole: base profile, macro-masked massifs, hydraulic and
            // thermal erosion, onto the grid in the header's orientation.
            FillArchipelago(heights);
        }

        f32 minMetres = heights[0];
        f32 maxMetres = heights[0];
        for (u32 texel = 1; texel < (kSide * kSide); ++texel)
        {
            if (heights[texel] < minMetres) minMetres = heights[texel];
            if (heights[texel] > maxMetres) maxMetres = heights[texel];
        }

        void* blob = HeapAlloc(GetProcessHeap(), 0, static_cast<SIZE_T>(kBlobBytes));
        if (blob == nullptr)
        {
            Fail("out of memory building the height map blob", nullptr);
            return 4;
        }

        BlobHeader header{};
        header.Magic = kMagic;
        header.Version = kVersion;
        header.Side = kSide;
        header.Format = kFormatR32Float;
        header.MinMetres = minMetres;
        header.MaxMetres = maxMetres;

        unsigned char* const payload = static_cast<unsigned char*>(blob);
        std::memcpy(payload, &header, sizeof(header));
        std::memcpy(payload + kHeaderBytes, heights, static_cast<std::size_t>(kPayloadBytes));

        wchar_t path[kMaxPath] = {};
        if (!SiblingPath(cookedDirectory, L"Terrain\\", L"world.heightmap.bin", path))
        {
            (void)HeapFree(GetProcessHeap(), 0, blob);
            Fail("the cooked directory has no parent (cannot place Terrain)", cookedDirectory);
            return 4;
        }

        const bool written = WriteWholeFile(path, blob, kBlobBytes);
        (void)HeapFree(GetProcessHeap(), 0, blob);

        if (!written)
        {
            Fail("cannot write the cooked height map", path);
            return 4;
        }

        // One line of evidence, in the same shape as the shader and meshlet summaries: the
        // CI step prints it, so "the ground changed because the height map changed" is a
        // diff in the job log rather than a mystery in a screenshot.
        char summary[224] = {};
        char* out = summary;
        char* const end = summary + sizeof(summary) - 1;
        AppendText(out, end, "heightmap: ");
        AppendNumber(out, end, static_cast<i64>(kSide));
        AppendText(out, end, "x");
        AppendNumber(out, end, static_cast<i64>(kSide));
        AppendText(out, end, " R32_FLOAT, 2 m texels over 4096 m, from ");
        AppendText(out, end, provenance);
        AppendText(out, end, ", range ");
        AppendNumber(out, end, static_cast<i64>(minMetres * 100.0f));
        AppendText(out, end, " .. ");
        AppendNumber(out, end, static_cast<i64>(maxMetres * 100.0f));
        AppendText(out, end, " cm, ");
        AppendNumber(out, end, static_cast<i64>(kBlobBytes));
        AppendText(out, end, " bytes");

        (void)std::fputs(summary, stdout);
        (void)std::fputs("\n", stdout);
        OutputDebugStringA(summary);
        OutputDebugStringA("\n");
        return 0;
    }

    // ---- the terrain's albedo layers ----------------------------------------
    //
    // What one cooked terrain array IS: albedo (BC1, colour mips, no name suffix)
    // or normals (BC5, plain mips, *_normal files). The two cooks differ only in
    // these words - every rule below is shared.
    struct TerrainArrayCook
    {
        const wchar_t* OutputNameW;   // terrain_albedo.vtex / terrain_normals.vtex
        const char*    OutputNameA;   // the same name for Fail()'s message
        const char*    DisplayName;   // "terrain albedo" / "terrain normals"
        const char*    Tag;           // "terrain_albedo" / "terrain_normals"
        const char*    Codec;         // "BC1" / "BC5"
        const char*    FileKind;      // "files" / "normal-map files"
        const wchar_t* SuffixW;       // L"" / L"_normal"
        const char*    SuffixA;       // "" / "_normal"
        VZ::u32        Format;
        bool           AverageInSrgb;
        VZ::u64 (*Stub)(VZ::u8* out, VZ::u64 capacity);
    };

    // <shadersDir>  ...\\Assets\\Shaders         -> reads ...\\Assets\\Terrain\\Textures\\
    // <cookedDir>   ...\\Assets\\Cooked\\Shaders  -> writes ...\\Assets\\Cooked\\Terrain\\
    //                                                    <spec.OutputNameW>
    //
    // Four layers in one array, in the order the shader blends them: sand, grass,
    // dirt, rock - each from the first of <name><suffix>.tga and <name><suffix>.bmp
    // that exists; a missing layer becomes the neutral fill (and stays out of the
    // layer mask), and NO files at all produces the stub from
    // 01_Core/Texture/VTex.h with HasCustomTextures = 0 - which is what CI and a
    // fresh clone cook, and what keeps the build green before anyone drops
    // textures in. A file that exists but is wrong (not a power of two, outside
    // 4 .. 1024, or a different size from its neighbours) is a failure, not a
    // fallback: the same rule the height map follows, for the same reason -
    // somebody believes the file they dropped in is the one being used.
    i32 CookTerrainArray(const wchar_t* shadersDirectory, const wchar_t* cookedDirectory,
                         const TerrainArrayCook& spec) noexcept
    {
        using namespace VZ;

        wchar_t textureDirectory[kMaxPath] = {};
        if (!SiblingPath(shadersDirectory, L"Terrain\\Textures\\", L"", textureDirectory))
        {
            Fail("the shader directory has no parent (cannot find Terrain\\Textures)", shadersDirectory);
            return 4;
        }

        wchar_t outputDirectory[kMaxPath] = {};
        if (!SiblingPath(cookedDirectory, L"Terrain\\", L"", outputDirectory))
        {
            Fail("the cooked directory has no parent (cannot place Terrain)", cookedDirectory);
            return 4;
        }
        if (!EnsureDirectory(outputDirectory))
        {
            Fail("cannot create the cooked terrain directory", outputDirectory);
            return 4;
        }

        wchar_t outputPath[kMaxPath] = {};
        {
            i32 length = 0;
            for (i32 i = 0; (outputDirectory[i] != L'\0') && (length < (kMaxPath - 1)); ++i)
            {
                outputPath[length++] = outputDirectory[i];
            }
            const wchar_t* fileName = spec.OutputNameW;
            for (i32 i = 0; (fileName[i] != L'\0') && (length < (kMaxPath - 1)); ++i)
            {
                outputPath[length++] = fileName[i];
            }
            outputPath[length] = L'\0';
        }

        // The output lives in a static buffer: the worst case is a 1024 x 1024
        // four-layer chain at sixteen bytes a block (BC5, ~5.6 MiB - BC1 is half
        // that) and this is a one-shot process that has no reason to allocate it -
        // the height map's 16 MiB is static for the same reason. Both cooks share
        // this one buffer; they never run at the same time.
        static u8 s_VtexFile[static_cast<u64>(
            VTex::FileBytes(1024u, 1024u, VTex::MipCount(1024u, 1024u), VTex::kLayerCount,
                            16ull))];
        static constexpr u64 kVtexCapacity = sizeof(s_VtexFile);

        const wchar_t* layerBaseW[VTex::kLayerCount] = {
            L"sand", L"grass", L"dirt", L"rock"
        };
        const char* layerBaseA[VTex::kLayerCount] = { "sand", "grass", "dirt", "rock" };
        wchar_t layerNames[VTex::kLayerCount][32] = {};
        char layerAscii[VTex::kLayerCount][40] = {};
        for (u32 layer = 0u; layer < VTex::kLayerCount; ++layer)
        {
            i32 w = 0;
            for (i32 i = 0; (layerBaseW[layer][i] != L'\0') && (w < 24); ++i)
                layerNames[layer][w++] = layerBaseW[layer][i];
            for (i32 i = 0; (spec.SuffixW[i] != L'\0') && (w < 31); ++i)
                layerNames[layer][w++] = spec.SuffixW[i];
            layerNames[layer][w] = L'\0';

            i32 a = 0;
            for (i32 i = 0; (layerBaseA[layer][i] != '\0') && (a < 32); ++i)
                layerAscii[layer][a++] = layerBaseA[layer][i];
            for (i32 i = 0; (spec.SuffixA[i] != '\0') && (a < 39); ++i)
                layerAscii[layer][a++] = spec.SuffixA[i];
            layerAscii[layer][a] = '\0';
        }
        const wchar_t* extensions[2] = { L".tga", L".bmp" };

        TextureCook::Image images[VTex::kLayerCount] = {};
        u32 layerMask = 0u;
        u32 baseWidth = 0u;
        u32 baseHeight = 0u;
        const char* decodeError = nullptr;

        for (u32 layer = 0u; layer < VTex::kLayerCount; ++layer)
        {
            for (u32 extension = 0u; extension < 2u; ++extension)
            {
                wchar_t path[kMaxPath] = {};
                i32 length = 0;
                for (i32 i = 0; (textureDirectory[i] != L'\0') && (length < (kMaxPath - 1)); ++i)
                {
                    path[length++] = textureDirectory[i];
                }
                for (i32 i = 0; (layerNames[layer][i] != L'\0') && (length < (kMaxPath - 1)); ++i)
                {
                    path[length++] = layerNames[layer][i];
                }
                for (i32 i = 0; (extensions[extension][i] != L'\0') && (length < (kMaxPath - 1)); ++i)
                {
                    path[length++] = extensions[extension][i];
                }
                path[length] = L'\0';

                void* bytes = nullptr;
                u64 size = 0ull;
                if (!ReadWholeFile(path, bytes, size)) continue;      // not this name: next

                const bool decoded = TextureCook::DecodeTexture(
                    static_cast<const u8*>(bytes), size, images[layer], decodeError);
                (void)HeapFree(GetProcessHeap(), 0, bytes);

                if (!decoded)
                {
                    char message[kMaxPath] = {};
                    char* out = message;
                    char* const end = message + sizeof(message) - 1;
                    AppendText(out, end, "terrain texture ");
                    AppendText(out, end, layerAscii[layer]);
                    AppendText(out, end, ": ");
                    AppendText(out, end, (decodeError != nullptr) ? decodeError : "cannot be decoded");
                    Fail(message, path);

                    for (u32 done = 0u; done <= layer; ++done) TextureCook::FreeImage(images[done]);
                    return 4;
                }

                layerMask |= (1u << layer);
                break;                                              // layer decoded
            }

            if ((layerMask & (1u << layer)) == 0u) continue;        // absent: neutral fill later

            const TextureCook::Image& image = images[layer];
            const bool plausible =
                (image.Width >= VTex::kMinDimension) &&
                (image.Height >= VTex::kMinDimension) &&
                (image.Width <= VTex::kMaxDimension) &&
                (image.Height <= VTex::kMaxDimension) &&
                ((image.Width & (image.Width - 1u)) == 0u) &&
                ((image.Height & (image.Height - 1u)) == 0u);
            if (!plausible)
            {
                char message[kMaxPath] = {};
                char* out = message;
                char* const end = message + sizeof(message) - 1;
                AppendText(out, end, "terrain texture ");
                AppendText(out, end, layerAscii[layer]);
                AppendText(out, end, " must be a power of two between 4 and 1024 px (got ");
                AppendNumber(out, end, static_cast<i64>(image.Width));
                AppendText(out, end, "x");
                AppendNumber(out, end, static_cast<i64>(image.Height));
                AppendText(out, end, ")");
                Fail(message, textureDirectory);

                for (u32 done = 0u; done <= layer; ++done) TextureCook::FreeImage(images[done]);
                return 4;
            }

            if (baseWidth == 0u)
            {
                baseWidth = image.Width;
                baseHeight = image.Height;
            }
            else if ((image.Width != baseWidth) || (image.Height != baseHeight))
            {
                char message[kMaxPath] = {};
                char* out = message;
                char* const end = message + sizeof(message) - 1;
                AppendText(out, end, "terrain textures disagree on size: layer ");
                AppendText(out, end, layerAscii[layer]);
                AppendText(out, end, " is ");
                AppendNumber(out, end, static_cast<i64>(image.Width));
                AppendText(out, end, "x");
                AppendNumber(out, end, static_cast<i64>(image.Height));
                AppendText(out, end, ", the first file was ");
                AppendNumber(out, end, static_cast<i64>(baseWidth));
                AppendText(out, end, "x");
                AppendNumber(out, end, static_cast<i64>(baseHeight));
                Fail(message, textureDirectory);

                for (u32 done = 0u; done <= layer; ++done) TextureCook::FreeImage(images[done]);
                return 4;
            }
        }

        // ---- no files at all: the stub ---------------------------------------
        if (layerMask == 0u)
        {
            const u64 bytes = spec.Stub(s_VtexFile, kVtexCapacity);
            if (bytes == 0ull)
            {
                char message[kMaxPath] = {};
                char* out = message;
                char* const end = message + sizeof(message) - 1;
                AppendText(out, end, "cannot build the ");
                AppendText(out, end, spec.DisplayName);
                AppendText(out, end, " stub");
                Fail(message, outputPath);
                return 4;
            }
            if (!WriteWholeFile(outputPath, s_VtexFile, bytes))
            {
                char message[kMaxPath] = {};
                char* out = message;
                char* const end = message + sizeof(message) - 1;
                AppendText(out, end, "cannot write the ");
                AppendText(out, end, spec.DisplayName);
                AppendText(out, end, " stub");
                Fail(message, outputPath);
                return 4;
            }

            char summary[224] = {};
            char* out = summary;
            char* const end = summary + sizeof(summary) - 1;
            AppendText(out, end, spec.Tag);
            AppendText(out, end, ": stub, 4 neutral 4x4 ");
            AppendText(out, end, spec.Codec);
            AppendText(out, end, " layers, no user ");
            AppendText(out, end, spec.FileKind);
            AppendText(out, end, " in Terrain\\Textures, ");
            AppendNumber(out, end, static_cast<i64>(bytes));
            AppendText(out, end, " bytes");
            (void)std::fputs(summary, stdout);
            (void)std::fputs("\n", stdout);
            OutputDebugStringA(summary);
            OutputDebugStringA("\n");
            return 0;
        }

        // ---- missing layers: the neutral fill at the shared size --------------
        for (u32 layer = 0u; layer < VTex::kLayerCount; ++layer)
        {
            if ((layerMask & (1u << layer)) != 0u) continue;

            const u64 bytes = static_cast<u64>(baseWidth) * baseHeight * 4ull;
            u8* rgba = static_cast<u8*>(HeapAlloc(GetProcessHeap(), 0, static_cast<SIZE_T>(bytes)));
            if (rgba == nullptr)
            {
                Fail("out of memory filling a missing terrain layer", textureDirectory);
                for (u32 done = 0u; done < VTex::kLayerCount; ++done)
                {
                    TextureCook::FreeImage(images[done]);
                }
                return 4;
            }
            for (u64 texel = 0ull; texel < (bytes / 4ull); ++texel)
            {
                rgba[(texel * 4ull) + 0ull] = 128u;
                rgba[(texel * 4ull) + 1ull] = 128u;
                rgba[(texel * 4ull) + 2ull] = 128u;
                rgba[(texel * 4ull) + 3ull] = 255u;
            }
            images[layer].Rgba = rgba;
            images[layer].Width = baseWidth;
            images[layer].Height = baseHeight;
        }

        // ---- mip chains, encode, assemble ------------------------------------
        TextureCook::MipLevel chains[VTex::kLayerCount][10] = {};
        const TextureCook::MipLevel* layerList[VTex::kLayerCount] = {};
        const char* mipError = nullptr;

        for (u32 layer = 0u; layer < VTex::kLayerCount; ++layer)
        {
            const u32 levels = TextureCook::BuildMipChain(images[layer], chains[layer], 10u,
                                                          spec.AverageInSrgb, mipError);
            const u32 expected = VTex::MipCount(images[layer].Width, images[layer].Height);
            if (levels != expected)
            {
                char message[kMaxPath] = {};
                char* out = message;
                char* const end = message + sizeof(message) - 1;
                AppendText(out, end, "terrain texture ");
                AppendText(out, end, layerAscii[layer]);
                AppendText(out, end, ": ");
                AppendText(out, end, (mipError != nullptr) ? mipError : "mip chain failed");
                Fail(message, textureDirectory);

                for (u32 done = 0u; done < VTex::kLayerCount; ++done)
                {
                    TextureCook::FreeMipChain(chains[done], 10u);
                    TextureCook::FreeImage(images[done]);
                }
                return 4;
            }
            layerList[layer] = chains[layer];
        }

        const char* buildError = nullptr;
        const u64 fileBytes = TextureCook::BuildVTex(layerList, VTex::kLayerCount, layerMask,
                                                     1u, spec.Format, s_VtexFile,
                                                     kVtexCapacity, buildError);
        for (u32 layer = 0u; layer < VTex::kLayerCount; ++layer)
        {
            TextureCook::FreeMipChain(chains[layer], 10u);
            TextureCook::FreeImage(images[layer]);
        }

        if (fileBytes == 0ull)
        {
            char message[kMaxPath] = {};
            char* out = message;
            char* const end = message + sizeof(message) - 1;
            AppendText(out, end, spec.Tag);
            AppendText(out, end, ": ");
            AppendText(out, end, (buildError != nullptr) ? buildError : "cannot assemble the file");
            Fail(message, outputPath);
            return 4;
        }

        if (!WriteWholeFile(outputPath, s_VtexFile, fileBytes))
        {
            char message[kMaxPath] = {};
            char* out = message;
            char* const end = message + sizeof(message) - 1;
            AppendText(out, end, "cannot write ");
            AppendText(out, end, spec.OutputNameA);
            Fail(message, outputPath);
            return 4;
        }

        // One line of evidence, in the same shape as the height map's: which
        // layers were real, what the array is, how big the file is.
        char summary[288] = {};
        char* out = summary;
        char* const end = summary + sizeof(summary) - 1;
        AppendText(out, end, spec.Tag);
        AppendText(out, end, ": 4 ");
        AppendText(out, end, spec.Codec);
        AppendText(out, end, " layers ");
        AppendNumber(out, end, static_cast<i64>(baseWidth));
        AppendText(out, end, "x");
        AppendNumber(out, end, static_cast<i64>(baseHeight));
        AppendText(out, end, ", ");
        AppendNumber(out, end, static_cast<i64>(VTex::MipCount(baseWidth, baseHeight)));
        AppendText(out, end, " mips, from ");
        bool first = true;
        for (u32 layer = 0u; layer < VTex::kLayerCount; ++layer)
        {
            if ((layerMask & (1u << layer)) == 0u) continue;
            if (!first) AppendText(out, end, " ");
            AppendText(out, end, layerAscii[layer]);
            first = false;
        }
        AppendText(out, end, ", ");
        AppendNumber(out, end, static_cast<i64>(fileBytes));
        AppendText(out, end, " bytes");

        (void)std::fputs(summary, stdout);
        (void)std::fputs("\n", stdout);
        OutputDebugStringA(summary);
        OutputDebugStringA("\n");
        return 0;
    }

    // The two arrays, one recipe each. The albedo is BC1 in linear-light mips; the
    // normals are BC5 in plain-code mips (their RG are directions, not light) from
    // the *_normal files, with a flat (128, 128) stub when none exist.
    i32 CookTerrainAlbedo(const wchar_t* shadersDirectory, const wchar_t* cookedDirectory) noexcept
    {
        static constexpr TerrainArrayCook spec = {
            L"terrain_albedo.vtex", "terrain_albedo.vtex", "terrain albedo",
            "terrain_albedo", "BC1", "files", L"", "",
            VZ::VTex::kFormatBc1Srgb, true, &VZ::VTex::BuildStub
        };
        return CookTerrainArray(shadersDirectory, cookedDirectory, spec);
    }

    i32 CookTerrainNormals(const wchar_t* shadersDirectory, const wchar_t* cookedDirectory) noexcept
    {
        static constexpr TerrainArrayCook spec = {
            L"terrain_normals.vtex", "terrain_normals.vtex", "terrain normals",
            "terrain_normals", "BC5", "normal-map files", L"_normal", "_normal",
            VZ::VTex::kFormatBc5Unorm, false, &VZ::VTex::BuildStubBc5
        };
        return CookTerrainArray(shadersDirectory, cookedDirectory, spec);
    }
}

int main(int argc, char** argv)
{
    const wchar_t* shadersDirectory = nullptr;
    const wchar_t* cookedDirectory = nullptr;
    wchar_t dxcDirectory[kMaxPath] = {};
    bool selfTest = false;

    // ---- arguments -----------------------------------------------------------
    for (int i = 1; i < argc; ++i)
    {
        if (EqualsNoCase(argv[i], "--self-test"))
        {
            selfTest = true;
            continue;
        }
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

    // The self-test needs no directories: every input it touches is a buffer it
    // builds itself, which is the point - parsers and codecs testable without a
    // single file on disk.
    if (selfTest)
    {
        const u32 failed = VZ::TextureCook::RunSelfTest();
        return (failed == 0u) ? 0 : 5;
    }

    if ((shadersDirectory == nullptr) || (cookedDirectory == nullptr))
    {
        Fail("usage: AssetCooker.exe [--dxc-dir <dir> | --self-test] <shadersDir> <cookedDir>", nullptr);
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

        char* tokens[5] = {};
        const i32 tokenCount = Tokenize(trimmed, tokens, 5);
        if ((tokenCount < 4) || (tokenCount > 5))
        {
            Fail("malformed manifest line (expected: source entry profile output [define])", nullptr);
            ++failed;
            continue;
        }

        CompileJob job;
        for (i32 i = 0; (tokens[0][i] != '\0') && (i < kMaxPath - 1); ++i) job.Source[i] = tokens[0][i];
        for (i32 i = 0; (tokens[1][i] != '\0') && (i < 127); ++i) job.Entry[i] = tokens[1][i];
        for (i32 i = 0; (tokens[2][i] != '\0') && (i < 31); ++i) job.Profile[i] = tokens[2][i];
        for (i32 i = 0; (tokens[3][i] != '\0') && (i < kMaxPath - 1); ++i) job.Output[i] = tokens[3][i];
        if (tokenCount == 5)
        {
            for (i32 i = 0; (tokens[4][i] != '\0') && (i < 63); ++i) job.Define[i] = tokens[4][i];
        }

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

    // ---- bake the geometry ---------------------------------------------------
    // Independent of dxcompiler: the meshlet table is the same whether or not a
    // shader compiled, and a run that fails on a shader should still leave the
    // geometry in place for the next one.
    const i32 meshStatus = CookUnitCubeMeshlets(cookedDirectory);

    // ---- bake the ground -----------------------------------------------------
    // Also independent of dxcompiler - it is a data conversion, not a compile - so a run
    // that failed on one shader still leaves the height map the next launch needs. The
    // shader that samples it is Terrain.vs.hlsl; the layout is
    // 01_Core/Math/HeightField.h; the file lands in Assets\Cooked\Terrain, next to the
    // shader and mesh directories the same run writes.
    const i32 heightmapStatus = CookWorldHeightmap(shadersDirectory, cookedDirectory);

    // ---- bake the terrain's albedo ------------------------------------------
    // Independent of dxcompiler for the same reason the two bakes above are: it is
    // a decode-and-encode, not a compile, and a run that failed on a shader still
    // leaves a texture file the next launch needs. With no user files it writes
    // the neutral stub - CI never has the source textures, and the build must
    // never depend on files nobody committed.
    const i32 albedoStatus = CookTerrainAlbedo(shadersDirectory, cookedDirectory);

    // ---- bake the terrain's normal maps -------------------------------------
    // The same recipe and the same independence from dxcompiler: BC5 layers from
    // the *_normal files, or the flat stub - CI never has the source files, and
    // an empty Textures folder must still leave a valid array at t3.
    const i32 normalsStatus = CookTerrainNormals(shadersDirectory, cookedDirectory);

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

    if (failed != 0) return 3;
    if (meshStatus != 0) return meshStatus;
    if (heightmapStatus != 0) return heightmapStatus;
    if (albedoStatus != 0) return albedoStatus;
    if (normalsStatus != 0) return normalsStatus;
    return 0;
}
