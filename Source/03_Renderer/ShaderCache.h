#pragma once

#include <cstdint>
#include <cstddef>

//
// ShaderCache.h - the runtime side of the offline shader build.
//
// Nothing in the engine compiles HLSL any more. Source/05_AssetCooker compiles
// Assets/Shaders/*.hlsl into Assets/Cooked/Shaders/*.dxil before the runtime is
// built, and this class reads those blobs with plain Win32 file I/O
// (CreateFileW + GetFileSizeEx + ReadFile) - a handful of kilobytes, once, at
// startup, which is sub-millisecond work compared with spinning up the compiler.
//
// What that buys:
//   * the runtime has no dependency on dxcompiler.dll/dxil.dll, so it cannot fail
//     at launch because a compiler DLL is missing, mis-versioned or blocked;
//   * shader errors surface while building, not while launching;
//   * the blobs can be swapped without relinking the executable.
//
// The blobs are a fixed set, so the cache is a fixed array of pointers: no
// dictionary, no string comparisons at draw time, no allocation beyond one block
// per blob (HeapAlloc; the engine does not use new/delete).
//
// Lookup order for the shader directory:
//   1. the directory passed to Load()
//   2. VZ_SHADER_DIR
//   3. the directory of the executable, then <exe>\Shaders
//   4. walking up from the executable to find Assets\Cooked\Shaders (the layout
//      of the repository, which is where the CI build runs from)
//   5. the current working directory, then <cwd>\Assets\Cooked\Shaders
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

    class ShaderCache
    {
    public:
        // Every blob the GPU-driven renderer needs. The names match the manifest
        // in Assets/Shaders/shaders.manifest.
        enum class Id : u32
        {
            MeshVS = 0,         // Mesh.vs.dxil       (SM 6.6, direct heap indexing)
            MeshPS,             // Mesh.ps.dxil
            MeshTableVS,        // MeshTable.vs.dxil  (SM 6.0, unbounded table)
            MeshTablePS,        // MeshTable.ps.dxil
            MeshTrianglesVS,        // MeshTriangles.vs.dxil       (triangle stream, SM 6.6)
            MeshTableTrianglesVS,   // MeshTableTriangles.vs.dxil  (triangle stream, SM 6.0)
            CullPhase1CS,       // Cull.cs.dxil          (frustum + previous-frame occlusion)
            CullArguments1CS,   // CullArgs.cs.dxil      (phase-1 draw arguments)
            CullPhase2CS,       // CullAgain.cs.dxil     (candidates vs this frame's pyramid)
            CullArguments2CS,   // CullArgsAgain.cs.dxil (phase-2 draw arguments)
            HiZCopyCS,          // BuildHiZ.cs.dxil      (depth -> mip 0)
            HiZDownsampleCS,    // BuildHiZMips.cs.dxil  (mip n-1 -> mip n)
            ConeCullCS,         // ConeCull.cs.dxil      (level 1: the meshlet normal cone)
            TriangleCullCS,     // TriangleCull.cs.dxil  (level 2: back face / frustum / sub-pixel)
            TriangleArgumentsCS,// TriangleArgs.cs.dxil  (the stream's D3D12_DRAW_ARGUMENTS)
            TerrainVS,          // Terrain.vs.dxil       (the patch, from SV_VertexID)
            TerrainPS,          // Terrain.ps.dxil       (the grade, ResourceDescriptorHeap)
            TerrainTablePS,     // TerrainTable.ps.dxil  (the same grade, table-bound twin)
            TerrainLandmarkVS,  // TerrainLandmark.vs.dxil (the 12..18 m scale references)
            TerrainLandmarkPS,  // TerrainLandmark.ps.dxil
            Count
        };

        static constexpr u32 kMaxPath = 512;
        static constexpr u32 kMaxDiagnostic = 320;

        ShaderCache() noexcept = default;
        ~ShaderCache() noexcept { Shutdown(); }

        ShaderCache(const ShaderCache&) = delete;
        ShaderCache& operator=(const ShaderCache&) = delete;

        // Loads every blob from `directory`. Returns false and fills
        // FailureReason() when one is missing or unreadable.
        bool Load(const wchar_t* directory) noexcept;

        // Tries the lookup order above. Same contract as Load().
        bool LoadFromDefaultLocations() noexcept;

        void Shutdown() noexcept;

        bool IsLoaded() const noexcept { return m_Loaded; }
        const void* Bytecode(Id id) const noexcept;
        u32 Size(Id id) const noexcept;

        // Direct-heap (SM 6.6) and descriptor-table (SM 6.0) mesh variants.
        bool IsDirectHeapReady() const noexcept;
        bool IsTableReady() const noexcept;

        // The directory the blobs were read from; empty until a successful load.
        const wchar_t* Directory() const noexcept { return m_Directory; }

        // Human-readable reason for the last failure ("Mesh.vs.dxil: error 2"),
        // so exit code 50 comes with an explanation instead of a number.
        const char* FailureReason() const noexcept { return m_Failure; }

        static const wchar_t* FileName(Id id) noexcept;

    private:
        bool LoadOne(Id id) noexcept;
        bool TryDirectory(const wchar_t* directory) noexcept;

        void* m_Data[static_cast<u32>(Id::Count)] = {};
        u32   m_Size[static_cast<u32>(Id::Count)] = {};
        wchar_t m_Directory[kMaxPath] = {};
        char  m_Failure[kMaxDiagnostic] = {};
        bool  m_Loaded = false;
    };
}
