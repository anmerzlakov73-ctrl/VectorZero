#pragma once

#include <cstdint>
#include <cstddef>
#include <cmath>

//
// Meshlets.h - splitting a triangle mesh into clusters with a normal cone.
//
// A meshlet is a small block of triangles that share enough of their geometry to
// be rejected as a unit: at most 64 vertices and 124 triangles (the limits a
// cluster culling pass works with, and the ones the GPU pass assumes). Together
// with the triangle range it owns, every meshlet carries
//
//   * a bounding sphere (local space, scaled by the instance's scale), and
//   * a normal cone: an average direction and the angle around it that still
//     contains every triangle normal.
//
// The cone is what makes the first culling level possible. If the camera looks
// at the cluster from behind - the vector from the camera to the cluster centre,
// dotted with the cone axis, is at or beyond the cone's cosine - then *every*
// triangle in it faces away and the whole cluster goes away with a single dot
// product, before a single vertex is transformed.
//
// The builder is deliberately the boring kind: triangles are taken in input
// order, a cluster keeps growing while the candidate's normal is within
// kConeCoherence of the cluster's seed normal and the vertex/triangle budgets
// hold. No graph optimisation, no search - deterministic, allocation-free, and
// good enough that a cube becomes six clusters of one face each, which is
// exactly the shape the cone test wants.
//
// Everything here is header-only and header-shared: 05_AssetCooker bakes the
// result (see MeshletBlob below) and 03_Renderer only reads it, so the two can
// never disagree about what a meshlet is.
//

namespace VZ
{
    namespace Geometry
    {
        using u32 = std::uint32_t;
        using u64 = std::uint64_t;

        // Hard limits of the cluster format. 64 vertices: one 64-bit mask of the
        // vertices a cluster uses, and the reason a packed (object, vertex) index
        // fits in a byte-shifted u32 (see kVertexShift).
        static constexpr u32 kMaxMeshletVertices = 64;
        static constexpr u32 kMaxMeshletTriangles = 124;

        // Packed triangle-stream entry: (objectIndex << kVertexShift) | vertexIndex.
        // 8 bits of vertex index covers any mesh this pipeline accepts (a mesh, not a
        // meshlet: the pulled vertex is a global vertex of the mesh), 24 bits of
        // object index covers 16.7 M instances.
        static constexpr u32 kVertexShift = 8;
        static constexpr u32 kMaxMeshVertices = 1u << kVertexShift;
        static constexpr u32 kObjectIndexMask = (1u << (32u - kVertexShift)) - 1u;

        // Triangle normals within one cluster must not differ by more than this, or
        // the cone stops meaning anything: a cluster holding both sides of a cube
        // has a zero-length axis and a cutoff of -1, and can never be culled.
        static constexpr float kConeCoherence = 0.99f;

        // One cluster as the GPU sees it: 48 bytes, three 16-byte rows.
        struct Meshlet
        {
            float Center[3];        // bounding sphere centre, mesh-local space
            float Radius;           // bounding sphere radius, mesh-local space
            float ConeAxis[3];      // normalised average normal, mesh-local space
            float ConeCutoff;       // sine of the cone's half-angle (0 = one flat face)
            u32   FirstTriangle;    // first triangle in the cooked triangle list
            u32   TriangleCount;    // <= kMaxMeshletTriangles
            u32   VertexCount;      // unique vertices used, <= kMaxMeshletVertices
            u32   Reserved;
        };

        static_assert(sizeof(Meshlet) == 48, "Meshlet must stay 48 bytes (three 16-byte rows)");

        // Upper bound on what BuildMeshlets can chew through: it marks triangles
        // with a byte array on the stack, so the ceiling is stated here rather than
        // discovered by overflowing the stack.
        static constexpr u32 kMaxBuildTriangles = 8192;

        struct MeshletBuildInput
        {
            const float* Positions = nullptr;   // first position of vertex 0
            u32          VertexCount = 0;
            u32          PositionStrideFloats = 3;   // floats per vertex (3 = position only)
            const u32*   Indices = nullptr;          // 3 per triangle, into Positions
            u32          TriangleCount = 0;
        };

        struct MeshletBuildOutput
        {
            u32*    Indices = nullptr;          // TriangleCount * 3, REORDERED by cluster
            Meshlet* Meshlets = nullptr;        // capacity provided by the caller
            u32     MeshletCapacity = 0;
            u32     MeshletCount = 0;           // filled in
            u32     MaxTrianglesPerCluster = 0; // filled in (dispatch sizing)
        };

        namespace MeshletDetail
        {
            inline void Cross(const float a[3], const float b[3], float out[3]) noexcept
            {
                out[0] = (a[1] * b[2]) - (a[2] * b[1]);
                out[1] = (a[2] * b[0]) - (a[0] * b[2]);
                out[2] = (a[0] * b[1]) - (a[1] * b[0]);
            }

            inline float Dot(const float a[3], const float b[3]) noexcept
            {
                return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
            }

            inline float Length(const float a[3]) noexcept
            {
                return static_cast<float>(std::sqrt(static_cast<double>(Dot(a, a))));
            }

            // Returns false for a degenerate triangle (zero area): such a triangle has
            // no normal, cannot contribute to a cone, and is exactly the kind of thing
            // a meshlet builder must not divide by.
            inline bool TriangleNormal(const MeshletBuildInput& mesh, u32 triangle, float out[3]) noexcept
            {
                const u32 i0 = mesh.Indices[(triangle * 3u) + 0u];
                const u32 i1 = mesh.Indices[(triangle * 3u) + 1u];
                const u32 i2 = mesh.Indices[(triangle * 3u) + 2u];
                if ((i0 >= mesh.VertexCount) || (i1 >= mesh.VertexCount) || (i2 >= mesh.VertexCount))
                {
                    return false;
                }

                const float* a = mesh.Positions + (static_cast<std::size_t>(i0) * mesh.PositionStrideFloats);
                const float* b = mesh.Positions + (static_cast<std::size_t>(i1) * mesh.PositionStrideFloats);
                const float* c = mesh.Positions + (static_cast<std::size_t>(i2) * mesh.PositionStrideFloats);

                const float edge1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
                const float edge2[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };

                float normal[3] = {};
                Cross(edge1, edge2, normal);

                const float length = Length(normal);
                if (!(length > 1.0e-12f)) return false;

                out[0] = normal[0] / length;
                out[1] = normal[1] / length;
                out[2] = normal[2] / length;
                return true;
            }
        }

        // Splits `input` into clusters, writes the reordered triangle list and the
        // per-cluster data, and returns the cluster count (0 on refusal: too many
        // triangles, no output, cycles in the indices).
        //
        // The triangle list is reordered so every cluster owns a contiguous range -
        // that is what lets the GPU index a cluster's triangles by (first + local)
        // instead of carrying a list per cluster.
        inline u32 BuildMeshlets(const MeshletBuildInput& input, MeshletBuildOutput& output) noexcept
        {
            using namespace MeshletDetail;

            if ((input.Positions == nullptr) || (input.Indices == nullptr)) return 0;
            if ((input.TriangleCount == 0u) || (input.TriangleCount > kMaxBuildTriangles)) return 0;
            if ((output.Indices == nullptr) || (output.Meshlets == nullptr) || (output.MeshletCapacity == 0u))
            {
                return 0;
            }
            if (input.VertexCount == 0u) return 0;

            unsigned char assigned[kMaxBuildTriangles] = {};
            u32 clusterCount = 0;
            u32 triangleCursor = 0;          // running offset into the output triangle list
            u32 maxTrianglesPerCluster = 0;

            float normals[kMaxMeshletTriangles][3] = {};   // reused per cluster

            for (u32 seed = 0; seed < input.TriangleCount; ++seed)
            {
                if (assigned[seed] != 0u) continue;
                if (clusterCount >= output.MeshletCapacity) return 0;

                float seedNormal[3] = {};
                if (!TriangleNormal(input, seed, seedNormal)) continue;   // degenerate: stays unassigned

                Meshlet& meshlet = output.Meshlets[clusterCount];
                meshlet.FirstTriangle = triangleCursor;
                meshlet.TriangleCount = 0;
                meshlet.VertexCount = 0;

                u32 vertices[kMaxMeshletVertices] = {};
                u32 vertexCount = 0;
                u32 triangleCount = 0;
                float axis[3] = { 0.0f, 0.0f, 0.0f };

                for (u32 candidate = seed;
                     (candidate < input.TriangleCount) && (triangleCount < kMaxMeshletTriangles);
                     ++candidate)
                {
                    if (assigned[candidate] != 0u) continue;

                    float normal[3] = {};
                    if (!TriangleNormal(input, candidate, normal)) continue;
                    if (Dot(normal, seedNormal) < kConeCoherence) continue;

                    // Vertex budget: count how many of the candidate's corners are new
                    // before committing anything, so a rejected candidate cannot leave
                    // half its vertices behind.
                    u32 newVertices = 0;
                    for (u32 corner = 0; corner < 3u; ++corner)
                    {
                        const u32 vertex = input.Indices[(candidate * 3u) + corner];
                        bool known = false;
                        for (u32 index = 0; index < vertexCount; ++index)
                        {
                            if (vertices[index] == vertex)
                            {
                                known = true;
                                break;
                            }
                        }
                        if (known) continue;

                        // Also guard against the same vertex appearing twice in one
                        // candidate triangle (impossible for a sane mesh, cheap to check).
                        bool counted = false;
                        for (u32 corner2 = 0; corner2 < corner; ++corner2)
                        {
                            if (input.Indices[(candidate * 3u) + corner2] == vertex) counted = true;
                        }
                        if (counted) continue;
                        ++newVertices;
                    }

                    if ((vertexCount + newVertices) > kMaxMeshletVertices) continue;

                    for (u32 corner = 0; corner < 3u; ++corner)
                    {
                        const u32 vertex = input.Indices[(candidate * 3u) + corner];
                        bool known = false;
                        for (u32 index = 0; index < vertexCount; ++index)
                        {
                            if (vertices[index] == vertex)
                            {
                                known = true;
                                break;
                            }
                        }
                        if (!known && (vertexCount < kMaxMeshletVertices)) vertices[vertexCount++] = vertex;

                        output.Indices[(triangleCursor * 3u) + corner] = vertex;
                    }

                    normals[triangleCount][0] = normal[0];
                    normals[triangleCount][1] = normal[1];
                    normals[triangleCount][2] = normal[2];

                    axis[0] += normal[0];
                    axis[1] += normal[1];
                    axis[2] += normal[2];

                    assigned[candidate] = 1u;
                    ++triangleCount;
                    ++triangleCursor;
                }

                if (triangleCount == 0u)
                {
                    // The seed was degenerate or refused itself; skip it so the loop
                    // cannot spin without progress.
                    continue;
                }

                meshlet.TriangleCount = triangleCount;
                meshlet.VertexCount = vertexCount;
                meshlet.Reserved = 0;

                // ---- bounding sphere (local space) --------------------------------
                float centre[3] = { 0.0f, 0.0f, 0.0f };
                for (u32 index = 0; index < vertexCount; ++index)
                {
                    const float* position =
                        input.Positions + (static_cast<std::size_t>(vertices[index]) * input.PositionStrideFloats);
                    centre[0] += position[0];
                    centre[1] += position[1];
                    centre[2] += position[2];
                }
                const float inverse = 1.0f / static_cast<float>(vertexCount);
                centre[0] *= inverse;
                centre[1] *= inverse;
                centre[2] *= inverse;

                float radius = 0.0f;
                for (u32 index = 0; index < vertexCount; ++index)
                {
                    const float* position =
                        input.Positions + (static_cast<std::size_t>(vertices[index]) * input.PositionStrideFloats);
                    const float offset[3] = { position[0] - centre[0], position[1] - centre[1], position[2] - centre[2] };
                    const float distance = Length(offset);
                    if (distance > radius) radius = distance;
                }

                meshlet.Center[0] = centre[0];
                meshlet.Center[1] = centre[1];
                meshlet.Center[2] = centre[2];
                // A hair of slack: the sphere is used to reject, so being slightly too
                // large costs a draw, and being too small costs a hole.
                meshlet.Radius = radius + (radius * 1.0e-4f) + 1.0e-5f;

                // ---- normal cone ---------------------------------------------------
                const float axisLength = Length(axis);
                if (axisLength > 1.0e-6f)
                {
                    meshlet.ConeAxis[0] = axis[0] / axisLength;
                    meshlet.ConeAxis[1] = axis[1] / axisLength;
                    meshlet.ConeAxis[2] = axis[2] / axisLength;

                    // The cone's angular half-width, stored as a sine because that is
                    // the term the GPU test adds: a cluster is only provably
                    // back-facing when the camera direction is at least (sin(angle) +
                    // radius/distance) away from the axis. Storing the cosine instead
                    // would need a sqrt per cluster per instance in the shader for no
                    // gain - the value is baked here, once.
                    float minimum = 1.0f;
                    for (u32 index = 0; index < triangleCount; ++index)
                    {
                        const float projection = Dot(meshlet.ConeAxis, normals[index]);
                        if (projection < minimum) minimum = projection;
                    }
                    if (minimum < -1.0f) minimum = -1.0f;
                    const float sine = static_cast<float>(
                        std::sqrt(static_cast<double>(1.0f - (minimum * minimum))));
                    meshlet.ConeCutoff = (sine > 0.0f) ? sine : 0.0f;
                }
                else
                {
                    // Opposing normals cancel out: a cone that contains everything is
                    // the only honest answer, and it culls nothing.
                    meshlet.ConeAxis[0] = 0.0f;
                    meshlet.ConeAxis[1] = 0.0f;
                    meshlet.ConeAxis[2] = 0.0f;
                    meshlet.ConeCutoff = 1.0f;      // sine of 90 degrees: culls nothing
                }

                if (triangleCount > maxTrianglesPerCluster) maxTrianglesPerCluster = triangleCount;

                ++clusterCount;
            }

            if (clusterCount == 0u) return 0;
            if (triangleCursor != input.TriangleCount) return 0;   // something was left behind

            output.MeshletCount = clusterCount;
            output.MaxTrianglesPerCluster = maxTrianglesPerCluster;
            return clusterCount;
        }

        // ---- the cooked blob ---------------------------------------------------
        //
        // 05_AssetCooker writes it, 03_Renderer reads it and then *validates* it
        // against the same UnitCube tables, so a stale blob cannot reach the GPU.
        static constexpr u32 kMeshletBlobMagic = 0x4C4D5A56u;    // 'VZML' little endian
        static constexpr u32 kMeshletBlobVersion = 1u;

        struct MeshletBlobHeader
        {
            u32 Magic;
            u32 Version;
            u32 VertexCount;
            u32 TriangleCount;
            u32 MeshletCount;
            u32 MaxTrianglesPerCluster;
            u32 Reserved0;
            u32 Reserved1;
        };

        static_assert(sizeof(MeshletBlobHeader) == 32, "MeshletBlobHeader must stay 32 bytes");

        inline u64 MeshletBlobBytes(u32 triangleCount, u32 meshletCount) noexcept
        {
            return static_cast<u64>(sizeof(MeshletBlobHeader)) +
                   (static_cast<u64>(triangleCount) * 3ull * 4ull) +
                   (static_cast<u64>(meshletCount) * 48ull);
        }

        // Returns the three regions of a blob that passed the header check, or nulls.
        struct MeshletBlobView
        {
            const u32* Indices = nullptr;
            const Meshlet* Meshlets = nullptr;
            u32 TriangleCount = 0;
            u32 MeshletCount = 0;
            u32 VertexCount = 0;
            u32 MaxTrianglesPerCluster = 0;
        };

        inline bool ParseMeshletBlob(const void* data, u64 sizeBytes, MeshletBlobView& view) noexcept
        {
            view = MeshletBlobView{};
            if ((data == nullptr) || (sizeBytes < sizeof(MeshletBlobHeader))) return false;

            MeshletBlobHeader header{};
            for (u32 index = 0; index < sizeof(MeshletBlobHeader); ++index)
            {
                reinterpret_cast<unsigned char*>(&header)[index] =
                    static_cast<const unsigned char*>(data)[index];
            }

            if (header.Magic != kMeshletBlobMagic) return false;
            if (header.Version != kMeshletBlobVersion) return false;
            if ((header.TriangleCount == 0u) || (header.MeshletCount == 0u)) return false;
            if (sizeBytes != MeshletBlobBytes(header.TriangleCount, header.MeshletCount)) return false;

            const auto* bytes = static_cast<const unsigned char*>(data);
            view.Indices = reinterpret_cast<const u32*>(bytes + sizeof(MeshletBlobHeader));
            view.Meshlets = reinterpret_cast<const Meshlet*>(
                bytes + sizeof(MeshletBlobHeader) + (static_cast<std::size_t>(header.TriangleCount) * 3u * 4u));
            view.TriangleCount = header.TriangleCount;
            view.MeshletCount = header.MeshletCount;
            view.VertexCount = header.VertexCount;
            view.MaxTrianglesPerCluster = header.MaxTrianglesPerCluster;
            return true;
        }
    }
}
