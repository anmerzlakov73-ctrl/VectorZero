#include "03_Renderer/MeshletAsset.h"

#if defined(_MSC_VER)
#include <windows.h>
#endif

//
// MeshletAsset.cpp - read and validate the cooked meshlet blob.
//
// No CRT I/O: the engine has no console and does its file access through a
// handful of Win32 calls (ShaderCache does the same), which keeps the failure
// reporting in terms of the Windows error code the caller can trace.
//

namespace VZ
{
    namespace
    {
        void AppendText(char* out, char* end, const char* text) noexcept
        {
            if (text == nullptr) return;
            while ((*text != '\0') && (out < end)) *out++ = *text++;
            *out = '\0';
        }

        void AppendNumber(char* out, char* end, u64 value) noexcept
        {
            char digits[21] = {};
            u32 count = 0;
            do
            {
                digits[count++] = static_cast<char>('0' + (value % 10u));
                value /= 10u;
            }
            while ((value != 0u) && (count < 20u));

            while ((count > 0u) && (out < end)) *out++ = digits[--count];
            *out = '\0';
        }
    }

    void MeshletAsset::Shutdown() noexcept
    {
#if defined(_MSC_VER)
        if (m_Data != nullptr)
        {
            HeapFree(GetProcessHeap(), 0, m_Data);
        }
#endif
        m_Data = nullptr;
        m_Size = 0;
        m_View = Geometry::MeshletBlobView{};
        m_Path[0] = L'\0';
        m_Failure[0] = '\0';
    }

    bool MeshletAsset::Load(const wchar_t* shaderDirectory) noexcept
    {
        Shutdown();

#if !defined(_MSC_VER)
        AppendText(m_Failure, m_Failure + kMaxDiagnostic - 1, "cooked meshlets need a Windows build");
        return false;
#else
        char* const end = m_Failure + kMaxDiagnostic - 1;
        m_Failure[0] = '\0';

        if ((shaderDirectory == nullptr) || (shaderDirectory[0] == L'\0'))
        {
            AppendText(m_Failure, end, "no shader directory to derive the meshlet directory from");
            return false;
        }

        // <shader dir> is ...\Assets\Cooked\Shaders; the meshlets live in its
        // sibling ...\Assets\Cooked\Meshes, because the same cooker writes both.
        u32 length = 0;
        while ((shaderDirectory[length] != L'\0') && (length < (kMaxPath - 1)))
        {
            m_Path[length] = shaderDirectory[length];
            ++length;
        }
        while ((length > 0u) && ((m_Path[length - 1] == L'\\') || (m_Path[length - 1] == L'/'))) --length;

        // Drop the last path component.
        while ((length > 0u) && (m_Path[length - 1] != L'\\') && (m_Path[length - 1] != L'/')) --length;
        if (length == 0u)
        {
            AppendText(m_Failure, end, "the shader directory has no parent (cannot place Meshes)");
            m_Path[0] = L'\0';
            return false;
        }

        const wchar_t* tail = L"Meshes\\";
        for (u32 index = 0; tail[index] != L'\0'; ++index)
        {
            if (length >= (kMaxPath - 1)) break;
            m_Path[length++] = tail[index];
        }
        const wchar_t* fileName = FileName();
        for (u32 index = 0; (fileName[index] != L'\0') && (length < (kMaxPath - 1)); ++index)
        {
            m_Path[length++] = fileName[index];
        }
        m_Path[length] = L'\0';

        const HANDLE file = CreateFileW(m_Path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
        {
            AppendText(m_Failure, end, "cannot open the cooked meshlet blob (error ");
            AppendNumber(m_Failure, end, static_cast<u64>(GetLastError()));
            AppendText(m_Failure, end, ") - run 05_AssetCooker");
            return false;
        }

        LARGE_INTEGER fileSize{};
        if (!GetFileSizeEx(file, &fileSize) || (fileSize.QuadPart <= 0) || (fileSize.QuadPart > 0x4000000))
        {
            AppendText(m_Failure, end, "the cooked meshlet blob has an implausible size");
            CloseHandle(file);
            return false;
        }

        void* data = HeapAlloc(GetProcessHeap(), 0, static_cast<SIZE_T>(fileSize.QuadPart));
        if (data == nullptr)
        {
            AppendText(m_Failure, end, "out of memory reading the cooked meshlet blob");
            CloseHandle(file);
            return false;
        }

        DWORD read = 0;
        const BOOL ok = ReadFile(file, data, static_cast<DWORD>(fileSize.QuadPart), &read, nullptr);
        CloseHandle(file);

        if ((ok == FALSE) || (read != static_cast<DWORD>(fileSize.QuadPart)))
        {
            AppendText(m_Failure, end, "reading the cooked meshlet blob failed (error ");
            AppendNumber(m_Failure, end, static_cast<u64>(GetLastError()));
            AppendText(m_Failure, end, ")");
            HeapFree(GetProcessHeap(), 0, data);
            return false;
        }

        if (!Geometry::ParseMeshletBlob(data, static_cast<u64>(fileSize.QuadPart), m_View))
        {
            AppendText(m_Failure, end, "the cooked meshlet blob did not parse (magic, version or size)");
            HeapFree(GetProcessHeap(), 0, data);
            return false;
        }

        m_Data = data;
        m_Size = static_cast<u64>(fileSize.QuadPart);
        return true;
#endif
    }

    bool MeshletAsset::Validate(u32 vertexCount,
                                u32 triangleCount,
                                const u32* expectedIndices,
                                u32 maxClusters) noexcept
    {
        char* const end = m_Failure + kMaxDiagnostic - 1;
        m_Failure[0] = '\0';

        if (!IsLoaded())
        {
            AppendText(m_Failure, end, "no meshlet blob was loaded");
            return false;
        }

        if (m_View.VertexCount != vertexCount)
        {
            AppendText(m_Failure, end, "the blob was cooked for ");
            AppendNumber(m_Failure, end, m_View.VertexCount);
            AppendText(m_Failure, end, " vertices, the renderer has ");
            AppendNumber(m_Failure, end, vertexCount);
            return false;
        }

        if (m_View.TriangleCount != triangleCount)
        {
            AppendText(m_Failure, end, "the blob holds ");
            AppendNumber(m_Failure, end, m_View.TriangleCount);
            AppendText(m_Failure, end, " triangles, the renderer has ");
            AppendNumber(m_Failure, end, triangleCount);
            return false;
        }

        if (m_View.MeshletCount > maxClusters)
        {
            AppendText(m_Failure, end, "the blob has more clusters (");
            AppendNumber(m_Failure, end, m_View.MeshletCount);
            AppendText(m_Failure, end, ") than the renderer allocates (");
            AppendNumber(m_Failure, end, maxClusters);
            AppendText(m_Failure, end, ")");
            return false;
        }

        if ((m_View.MaxTrianglesPerCluster == 0u) ||
            (m_View.MaxTrianglesPerCluster > Geometry::kMaxMeshletTriangles))
        {
            AppendText(m_Failure, end, "the blob's widest cluster exceeds the 124-triangle limit");
            return false;
        }

        // Every index must be a real vertex, and the cluster ranges must stay inside
        // the triangle list: the GPU trusts both and has no way to check them.
        for (u32 index = 0; index < (m_View.TriangleCount * 3u); ++index)
        {
            if (m_View.Indices[index] >= vertexCount)
            {
                AppendText(m_Failure, end, "triangle corner ");
                AppendNumber(m_Failure, end, index);
                AppendText(m_Failure, end, " names a vertex the mesh does not have");
                return false;
            }
        }

        for (u32 cluster = 0; cluster < m_View.MeshletCount; ++cluster)
        {
            const Geometry::Meshlet& meshlet = m_View.Meshlets[cluster];
            if ((meshlet.TriangleCount == 0u) || (meshlet.TriangleCount > Geometry::kMaxMeshletTriangles))
            {
                AppendText(m_Failure, end, "cluster ");
                AppendNumber(m_Failure, end, cluster);
                AppendText(m_Failure, end, " has an impossible triangle count");
                return false;
            }
            if ((meshlet.TriangleCount > m_View.MaxTrianglesPerCluster) ||
                (meshlet.VertexCount > Geometry::kMaxMeshletVertices))
            {
                AppendText(m_Failure, end, "cluster ");
                AppendNumber(m_Failure, end, cluster);
                AppendText(m_Failure, end, " exceeds the vertex or triangle limit");
                return false;
            }
            if ((meshlet.FirstTriangle + meshlet.TriangleCount) > m_View.TriangleCount)
            {
                AppendText(m_Failure, end, "cluster ");
                AppendNumber(m_Failure, end, cluster);
                AppendText(m_Failure, end, " reaches past the triangle list");
                return false;
            }
        }

        // The blob's triangle list is a permutation of the mesh's: same corners, in
        // cluster order. If it is not, the clusters describe geometry that is not
        // being drawn - and the picture would look subtly wrong instead of loudly so.
        if (expectedIndices != nullptr)
        {
            const u32 words = (vertexCount + 31u) / 32u;
            if (words <= 8u)
            {
                u32 expected[8] = {};
                u32 actual[8] = {};
                for (u32 index = 0; index < (triangleCount * 3u); ++index)
                {
                    const u32 bit = expectedIndices[index];
                    expected[bit >> 5u] |= (1u << (bit & 31u));
                    const u32 cooked = m_View.Indices[index];
                    actual[cooked >> 5u] |= (1u << (cooked & 31u));
                }
                for (u32 word = 0; word < words; ++word)
                {
                    if (expected[word] != actual[word])
                    {
                        AppendText(m_Failure, end, "the cooked triangle list is not a permutation of the mesh's");
                        return false;
                    }
                }
            }
        }

        return true;
    }
}
