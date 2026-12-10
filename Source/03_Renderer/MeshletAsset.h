#pragma once

#include <cstdint>
#include <cstddef>

#include "01_Core/Geometry/Meshlets.h"

//
// MeshletAsset.h - the runtime side of the meshlet bake.
//
// 05_AssetCooker cuts the unit cube into clusters and writes
//
//     Assets/Cooked/Meshes/unit_cube.meshlets.bin
//
// next to the cooked shaders. This class reads that blob (Win32 file I/O, one
// allocation, once at startup) and hands out the two arrays the culling pass
// reads: the cluster-ordered triangle list and the Meshlet table with each
// cluster's bounding sphere and normal cone.
//
// The blob is *validated* against the built-in geometry, not trusted: the whole
// point of a cooked asset is that the two sides can drift, and a meshlet table
// describing a different mesh than the vertex buffer draws garbage that looks
// like a culling bug. Every check that can be done without the GPU is done here.
//
// Lookup: the directory is derived from the shader directory the runtime already
// found (their parent, then Meshes), so a build tree, an installed layout and a
// CI checkout all resolve the same way - the shaders and the meshlets are cooked
// into sibling directories by the same tool.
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

    class MeshletAsset
    {
    public:
        static constexpr u32 kMaxPath = 512;
        static constexpr u32 kMaxDiagnostic = 256;

        MeshletAsset() noexcept = default;
        ~MeshletAsset() noexcept { Shutdown(); }

        MeshletAsset(const MeshletAsset&) = delete;
        MeshletAsset& operator=(const MeshletAsset&) = delete;

        // `shaderDirectory` is the directory ShaderCache loaded its blobs from.
        // Returns false and fills FailureReason() when the file is missing, has the
        // wrong size, or does not parse.
        bool Load(const wchar_t* shaderDirectory) noexcept;

        // Cross-checks the blob against the mesh the renderer actually uploaded:
        // vertex count, triangle count, index range, and the cluster limits the GPU
        // pass assumes. Returns false with a reason.
        bool Validate(u32 vertexCount,
                      u32 triangleCount,
                      const u32* expectedIndices,
                      u32 maxClusters) noexcept;

        void Shutdown() noexcept;

        bool IsLoaded() const noexcept { return m_View.Indices != nullptr; }
        const Geometry::MeshletBlobView& View() const noexcept { return m_View; }
        const wchar_t* Path() const noexcept { return m_Path; }
        const char* FailureReason() const noexcept { return m_Failure; }

        // Name of the cooked file, for traces and tests.
        static const wchar_t* FileName() noexcept { return L"unit_cube.meshlets.bin"; }

    private:
        void* m_Data = nullptr;
        u64 m_Size = 0;
        Geometry::MeshletBlobView m_View{};
        wchar_t m_Path[kMaxPath] = {};
        char m_Failure[kMaxDiagnostic] = {};
    };
}
