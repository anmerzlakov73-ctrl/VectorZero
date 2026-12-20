#include "03_Renderer/ShaderCache.h"

#include <Windows.h>

//
// ShaderCache.cpp - Win32 file I/O for the cooked DXIL blobs.
//
// The search order is deliberate: an explicit directory (used by tests and by the
// build, when it knows exactly where it put the files), then the environment
// override, then the executable's own folder, then the repository layout above
// it. A shipped build puts the blobs next to the .exe; a developer running
// straight out of Build\Bin\x64\Debug finds them in <repo>\Assets\Cooked\Shaders;
// CI does the same thing the developer does, on purpose.
//

namespace VZ
{
    namespace
    {
        // How far above the executable the search walks looking for the repository
        // layout (Build\Bin\<platform>\<configuration>\exe is four levels down).
        constexpr u32 kMaxSearchDepth = 8;

        struct Text
        {
            char* Data = nullptr;
            u32   Length = 0;
            u32   Capacity = 0;

            void Reset(char* buffer, u32 capacity) noexcept
            {
                Data = buffer;
                Length = 0;
                Capacity = capacity;
                if ((Data != nullptr) && (Capacity > 0u)) Data[0] = '\0';
            }

            void Append(const char* text) noexcept
            {
                if ((Data == nullptr) || (text == nullptr)) return;
                for (u32 index = 0; text[index] != '\0'; ++index)
                {
                    if (Length >= (Capacity - 1u)) break;
                    Data[Length++] = text[index];
                }
                Data[Length] = '\0';
            }

            void AppendNumber(u32 value) noexcept
            {
                char digits[16] = {};
                u32 count = 0;
                if (value == 0u)
                {
                    digits[count++] = '0';
                }
                else
                {
                    while ((value > 0u) && (count < 15u))
                    {
                        digits[count++] = static_cast<char>('0' + static_cast<char>(value % 10u));
                        value /= 10u;
                    }
                }
                for (u32 index = 0; index < count; ++index)
                {
                    const char single[2] = { digits[count - 1u - index], '\0' };
                    Append(single);
                }
            }

            // Wide file names are ASCII in this project (Mesh.vs.dxil), so a
            // narrowing copy is exact; anything else becomes '?' rather than a
            // silent byte.
            void AppendWide(const wchar_t* text) noexcept
            {
                if (text == nullptr) return;
                for (u32 index = 0; text[index] != L'\0'; ++index)
                {
                    const wchar_t character = text[index];
                    const char single[2] = { (character < 0x80) ? static_cast<char>(character) : '?', '\0' };
                    Append(single);
                }
            }
        };

        // Appends `tail` to `buffer` in place; returns the new length so callers
        // can chain without a temporary buffer.
        u32 AppendPath(wchar_t* buffer, u32 length, u32 capacity, const wchar_t* tail) noexcept
        {
            if ((buffer == nullptr) || (tail == nullptr) || (capacity == 0u)) return length;

            for (u32 index = 0; tail[index] != L'\0'; ++index)
            {
                if (length >= (capacity - 1u)) break;
                buffer[length++] = tail[index];
            }
            buffer[length] = L'\0';
            return length;
        }

        u32 ResetPath(wchar_t* buffer, u32 capacity, const wchar_t* text) noexcept
        {
            if ((buffer == nullptr) || (capacity == 0u)) return 0u;
            buffer[0] = L'\0';
            return AppendPath(buffer, 0u, capacity, text);
        }

        bool FileExists(const wchar_t* path) noexcept
        {
            const DWORD attributes = GetFileAttributesW(path);
            return (attributes != INVALID_FILE_ATTRIBUTES) && ((attributes & FILE_ATTRIBUTE_DIRECTORY) == 0);
        }

        bool DirectoryExists(const wchar_t* path) noexcept
        {
            const DWORD attributes = GetFileAttributesW(path);
            return (attributes != INVALID_FILE_ATTRIBUTES) && ((attributes & FILE_ATTRIBUTE_DIRECTORY) != 0);
        }

        // <directory>\<name> into `out`.
        bool JoinPath(wchar_t* out, u32 capacity, const wchar_t* directory, const wchar_t* name) noexcept
        {
            u32 length = ResetPath(out, capacity, directory);
            if ((length > 0u) && (out[length - 1u] != L'\\') && (out[length - 1u] != L'/'))
            {
                length = AppendPath(out, length, capacity, L"\\");
            }
            (void)AppendPath(out, length, capacity, name);
            return out[0] != L'\0';
        }
    }

    const wchar_t* ShaderCache::FileName(Id id) noexcept
    {
        switch (id)
        {
        case Id::MeshVS:          return L"Mesh.vs.dxil";
        case Id::MeshPS:          return L"Mesh.ps.dxil";
        case Id::MeshTableVS:     return L"MeshTable.vs.dxil";
        case Id::MeshTablePS:     return L"MeshTable.ps.dxil";
        case Id::MeshTrianglesVS:      return L"MeshTriangles.vs.dxil";
        case Id::MeshTableTrianglesVS: return L"MeshTableTriangles.vs.dxil";
        case Id::CullPhase1CS:       return L"Cull.cs.dxil";
        case Id::CullArguments1CS:   return L"CullArgs.cs.dxil";
        case Id::CullPhase2CS:       return L"CullAgain.cs.dxil";
        case Id::CullArguments2CS:   return L"CullArgsAgain.cs.dxil";
        case Id::HiZCopyCS:          return L"BuildHiZ.cs.dxil";
        case Id::HiZDownsampleCS:    return L"BuildHiZMips.cs.dxil";
        case Id::ConeCullCS:             return L"ConeCull.cs.dxil";
        case Id::TriangleCullCS:         return L"TriangleCull.cs.dxil";
        case Id::TriangleArgumentsCS:    return L"TriangleArgs.cs.dxil";
        case Id::TerrainVS:              return L"Terrain.vs.dxil";
        case Id::TerrainPS:              return L"Terrain.ps.dxil";
        case Id::TerrainTablePS:         return L"TerrainTable.ps.dxil";
        case Id::TerrainLandmarkVS:      return L"TerrainLandmark.vs.dxil";
        case Id::TerrainLandmarkPS:      return L"TerrainLandmark.ps.dxil";
        default:                  return L"";
        }
    }

    bool ShaderCache::LoadOne(Id id) noexcept
    {
        const u32 slot = static_cast<u32>(id);
        if (slot >= static_cast<u32>(Id::Count)) return false;

        const wchar_t* fileName = FileName(id);

        wchar_t path[kMaxPath] = {};
        (void)JoinPath(path, kMaxPath, m_Directory, fileName);

        const HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
        {
            // "not found" and "access denied" are very different problems, so the
            // Windows error code travels with the message.
            Text text;
            text.Reset(m_Failure, kMaxDiagnostic);
            text.Append("cannot open ");
            text.AppendWide(fileName);
            text.Append(" (error ");
            text.AppendNumber(static_cast<u32>(GetLastError()));
            text.Append(") in the shader directory");
            return false;
        }

        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file, &size) || (size.QuadPart <= 0) || (size.QuadPart > 0x4000000))
        {
            (void)CloseHandle(file);
            Text text;
            text.Reset(m_Failure, kMaxDiagnostic);
            text.Append("cooked shader has an implausible size: ");
            text.AppendWide(fileName);
            return false;
        }

        void* data = HeapAlloc(GetProcessHeap(), 0, static_cast<SIZE_T>(size.QuadPart));
        if (data == nullptr)
        {
            (void)CloseHandle(file);
            Text text;
            text.Reset(m_Failure, kMaxDiagnostic);
            text.Append("out of memory reading ");
            text.AppendWide(fileName);
            return false;
        }

        DWORD read = 0;
        const BOOL ok = ReadFile(file, data, static_cast<DWORD>(size.QuadPart), &read, nullptr);
        (void)CloseHandle(file);

        if ((ok == FALSE) || (read == 0))
        {
            (void)HeapFree(GetProcessHeap(), 0, data);
            Text text;
            text.Reset(m_Failure, kMaxDiagnostic);
            text.Append("cannot read ");
            text.AppendWide(fileName);
            text.Append(" (error ");
            text.AppendNumber(static_cast<u32>(GetLastError()));
            text.Append(")");
            return false;
        }

        if (m_Data[slot] != nullptr) (void)HeapFree(GetProcessHeap(), 0, m_Data[slot]);
        m_Data[slot] = data;
        m_Size[slot] = read;
        return true;
    }

    bool ShaderCache::TryDirectory(const wchar_t* directory) noexcept
    {
        if ((directory == nullptr) || (directory[0] == L'\0')) return false;

        // Cheap pre-check: the first blob has to be there for the directory to be
        // worth six file opens.
        wchar_t probe[kMaxPath] = {};
        (void)JoinPath(probe, kMaxPath, directory, FileName(Id::MeshVS));
        if (!FileExists(probe)) return false;

        (void)ResetPath(m_Directory, kMaxPath, directory);
        for (u32 slot = 0; slot < static_cast<u32>(Id::Count); ++slot)
        {
            if (!LoadOne(static_cast<Id>(slot))) return false;
        }

        m_Loaded = true;
        return true;
    }

    bool ShaderCache::Load(const wchar_t* directory) noexcept
    {
        Shutdown();
        m_Failure[0] = '\0';

        if (!TryDirectory(directory))
        {
            if (m_Failure[0] == '\0')
            {
                Text text;
                text.Reset(m_Failure, kMaxDiagnostic);
                text.Append("no cooked shaders in ");
                text.AppendWide(directory);
            }
            Shutdown();
            return false;
        }
        return true;
    }

    bool ShaderCache::LoadFromDefaultLocations() noexcept
    {
        Shutdown();

        // 1. explicit override
        wchar_t candidate[kMaxPath] = {};
        const DWORD environmentLength = GetEnvironmentVariableW(L"VZ_SHADER_DIR", candidate, kMaxPath);
        if ((environmentLength > 0u) && (environmentLength < kMaxPath) && TryDirectory(candidate))
        {
            return true;
        }

        // 2. the executable's own folder, then <exe>\Shaders
        wchar_t executable[kMaxPath] = {};
        const DWORD executableLength = GetModuleFileNameW(nullptr, executable, kMaxPath);
        if ((executableLength > 0u) && (executableLength < kMaxPath))
        {
            for (u32 index = executableLength; index > 0u; --index)
            {
                if (executable[index - 1u] == L'\\')
                {
                    executable[index - 1u] = L'\0';
                    break;
                }
            }

            if (TryDirectory(executable)) return true;

            (void)JoinPath(candidate, kMaxPath, executable, L"Shaders");
            if (TryDirectory(candidate)) return true;

            // 3. walk up: <repo>\Build\Bin\x64\Debug\06_GameRuntime.exe finds
            //    <repo>\Assets\Cooked\Shaders
            wchar_t directory[kMaxPath] = {};
            (void)ResetPath(directory, kMaxPath, executable);
            for (u32 depth = 0; depth < kMaxSearchDepth; ++depth)
            {
                wchar_t assetsPath[kMaxPath] = {};
                (void)JoinPath(assetsPath, kMaxPath, directory, L"Assets");
                if (DirectoryExists(assetsPath))
                {
                    wchar_t cookedPath[kMaxPath] = {};
                    wchar_t shaderPath[kMaxPath] = {};
                    (void)JoinPath(cookedPath, kMaxPath, assetsPath, L"Cooked");
                    (void)JoinPath(shaderPath, kMaxPath, cookedPath, L"Shaders");
                    if (TryDirectory(shaderPath)) return true;
                }

                // Drop the last path component and try again.
                u32 length = 0;
                while ((directory[length] != L'\0') && (length < (kMaxPath - 1u))) ++length;
                while ((length > 0u) && (directory[length - 1u] != L'\\')) --length;
                if (length == 0u) break;
                directory[length - 1u] = L'\0';
            }
        }

        // 4. the working directory, for a launched-from-anywhere build
        wchar_t workingDirectory[kMaxPath] = {};
        const DWORD workingLength = GetCurrentDirectoryW(kMaxPath, workingDirectory);
        if ((workingLength > 0u) && (workingLength < kMaxPath))
        {
            wchar_t workingAssets[kMaxPath] = {};
            wchar_t workingCooked[kMaxPath] = {};
            wchar_t workingShaders[kMaxPath] = {};
            (void)JoinPath(workingAssets, kMaxPath, workingDirectory, L"Assets");
            (void)JoinPath(workingCooked, kMaxPath, workingAssets, L"Cooked");
            (void)JoinPath(workingShaders, kMaxPath, workingCooked, L"Shaders");
            if (TryDirectory(workingShaders)) return true;
        }

        if (m_Failure[0] == '\0')
        {
            Text text;
            text.Reset(m_Failure, kMaxDiagnostic);
            text.Append("no cooked shaders found (VZ_SHADER_DIR, the executable folder, "
                        "Assets\\Cooked\\Shaders above it, or the working directory)");
        }
        Shutdown();
        return false;
    }

    void ShaderCache::Shutdown() noexcept
    {
        for (u32 slot = 0; slot < static_cast<u32>(Id::Count); ++slot)
        {
            if (m_Data[slot] != nullptr)
            {
                (void)HeapFree(GetProcessHeap(), 0, m_Data[slot]);
                m_Data[slot] = nullptr;
            }
            m_Size[slot] = 0;
        }

        m_Directory[0] = L'\0';
        m_Loaded = false;
    }

    const void* ShaderCache::Bytecode(Id id) const noexcept
    {
        const u32 slot = static_cast<u32>(id);
        return (slot < static_cast<u32>(Id::Count)) ? m_Data[slot] : nullptr;
    }

    u32 ShaderCache::Size(Id id) const noexcept
    {
        const u32 slot = static_cast<u32>(id);
        return (slot < static_cast<u32>(Id::Count)) ? m_Size[slot] : 0u;
    }

    bool ShaderCache::IsDirectHeapReady() const noexcept
    {
        return (Size(Id::MeshVS) > 0u) && (Size(Id::MeshPS) > 0u);
    }

    bool ShaderCache::IsTableReady() const noexcept
    {
        return (Size(Id::MeshTableVS) > 0u) && (Size(Id::MeshTablePS) > 0u);
    }
}
