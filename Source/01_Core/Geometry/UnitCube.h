#pragma once

#include <cstdint>

//
// UnitCube.h - the one unit cube, shared by the runtime and the asset cooker.
//
// The runtime used to own this table (SceneRenderer.cpp) and the cooker had no
// idea what the mesh looked like - which is fine while nothing is baked per mesh,
// and stops being fine the moment the cooker has to cut the mesh into meshlets.
// Both sides now read the same 36 vertices and the same 12 triangles, so the
// cooked meshlet table can never describe a mesh the renderer does not have.
//
// Layout: 8 bytes per vertex, not 24.
//
//   Position[3]   SNORM16 each: the cube's coordinates are -1, 0 and +1, all three
//                 of which SNORM16 represents *exactly*, so the compression costs
//                 nothing at all for this mesh (and a probe of the decoded values
//                 is still an exact equality test).
//   Normal        octahedral 8.8: the flat face normal. For an axis-aligned cube
//                 every one of the six normals is exact in this encoding too.
//
// The per-face colour is gone from the vertex: it is a property of the *face*, not
// of a corner, and six corners carried it redundantly in three floats each. It now
// lives in the frame constants as a six-entry palette (kCubeFaceColor below), and
// the shaders index it by the face the stored normal names. Same picture, a third
// of the vertex traffic - and the triangle stream the culling pass writes is what
// makes that traffic visible: every surviving triangle pulls three vertices.
//
// Layout of the 8 bytes, little endian:
//
//   u32 word 0: [15:0] position.x   [31:16] position.y
//   u32 word 1: [15:0] position.z   [31:16] normal (octahedral: [15:8] x, [7:0] y)
//
// Winding: clockwise as seen from outside, i.e. the right-hand-rule normal
// (v1 - v0) x (v2 - v0) points away from the centre. That is what
// D3D12_CULL_MODE_BACK with FrontCounterClockwise = FALSE calls a front face.
// SceneRenderer still pins it with a compile-time check over this same table, and
// that check now runs on the *decoded* positions - so a bad encoding fails the
// build, not the frame.
//

namespace VZ
{
    namespace Geometry
    {
        using u16 = std::uint16_t;
        using u32 = std::uint32_t;
        using f32 = float;

        struct UnitCubeVertex
        {
            u16 Position[3];    // SNORM16: -32767..32767 maps to -1..+1
            u16 Normal;         // octahedral 8.8: [15:8] x, [7:0] y
        };

        static constexpr u32 kUnitCubeVertexCount = 36;
        static constexpr u32 kUnitCubeTriangleCount = 12;
        static constexpr u32 kUnitCubeIndexCount = kUnitCubeTriangleCount * 3u;
        static constexpr u32 kUnitCubeVertexStride = 8;
        static constexpr u32 kUnitCubeFaceCount = 6;

        static_assert(sizeof(UnitCubeVertex) == kUnitCubeVertexStride,
                      "UnitCubeVertex must stay tightly packed at 8 bytes");
        static_assert(kUnitCubeIndexCount == kUnitCubeVertexCount,
                      "the cube is a triangle soup: one index per vertex, identity order");

        // The palette, in face order: +X, -X, +Y, -Y, +Z, -Z. This is the single
        // source of the cube's colours; the shaders receive it in the frame
        // constants and never spell a colour out themselves.
        inline constexpr f32 kCubeFaceColor[kUnitCubeFaceCount][3] =
        {
            { 1.00f, 0.25f, 0.25f },   // +X
            { 0.25f, 0.85f, 0.95f },   // -X
            { 0.35f, 0.90f, 0.35f },   // +Y
            { 0.85f, 0.35f, 0.85f },   // -Y
            { 0.35f, 0.55f, 1.00f },   // +Z
            { 0.95f, 0.85f, 0.30f },   // -Z
        };

        namespace Detail
        {
            constexpr f32 AbsF(f32 value) noexcept { return (value < 0.0f) ? -value : value; }

            // Octahedral encoding needs a sign for a coordinate that may be zero;
            // the cube's normals have two zero components each, so this is on the
            // hot path of the encoder and must be deterministic.
            constexpr f32 SignNotZero(f32 value) noexcept { return (value >= 0.0f) ? 1.0f : -1.0f; }

            // Symmetric 8-bit quantisation with an *exact* zero: q = round(e * 127) + 128,
            // e = (q - 128) / 127. Mapping [-1, 1] onto [0, 255] instead (the obvious
            // (e * 0.5 + 0.5) * 255) has no code for zero at all - 255 is odd - so every
            // axis normal would decode with a 0.4 % tilt, which for a cube is the
            // difference between "this is the +X face" and "this is nearly the +X face".
            constexpr u32 QuantizeSymmetric(f32 value) noexcept
            {
                const f32 scaled = (value * 127.0f);
                const f32 rounded = (scaled >= 0.0f) ? (scaled + 0.5f) : (scaled - 0.5f);
                const long long asInteger = static_cast<long long>(rounded) + 128;
                if (asInteger < 0) return 0u;
                if (asInteger > 255) return 255u;
                return static_cast<u32>(asInteger);
            }

            constexpr f32 DequantizeSymmetric(u32 code) noexcept
            {
                return (static_cast<f32>(code) - 128.0f) * (1.0f / 127.0f);
            }
        }

        // SNORM16, exactly representable for -1, 0 and +1.
        constexpr u16 EncodeSnorm16(f32 value) noexcept
        {
            const f32 clamped = (value > 1.0f) ? 1.0f : ((value < -1.0f) ? -1.0f : value);
            const f32 scaled = clamped * 32767.0f;
            const f32 rounded = (scaled >= 0.0f) ? (scaled + 0.5f) : (scaled - 0.5f);
            return static_cast<u16>(static_cast<short>(rounded));
        }

        constexpr f32 DecodeSnorm16(u16 raw) noexcept
        {
            return static_cast<f32>(static_cast<short>(raw)) / 32767.0f;
        }

        // Octahedral 8.8 encoding of a unit vector (the classic mapping: project
        // onto the octahedron, fold the back hemisphere onto the front). For the
        // six axis normals the encoding is exact in both directions.
        constexpr u16 EncodeOctahedral(f32 x, f32 y, f32 z) noexcept
        {
            const f32 sum = Detail::AbsF(x) + Detail::AbsF(y) + Detail::AbsF(z);
            const f32 invSum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            f32 ex = x * invSum;
            f32 ey = y * invSum;
            const f32 ez = z * invSum;
            if (ez < 0.0f)
            {
                const f32 signedX = ex;
                const f32 signedY = ey;
                ex = (1.0f - Detail::AbsF(signedY)) * Detail::SignNotZero(signedX);
                ey = (1.0f - Detail::AbsF(signedX)) * Detail::SignNotZero(signedY);
            }
            const u32 qx = Detail::QuantizeSymmetric(ex);
            const u32 qy = Detail::QuantizeSymmetric(ey);
            return static_cast<u16>((qx << 8u) | qy);
        }

        // Newton's method: <cmath>'s sqrt is not constexpr, and the decode is used
        // by the compile-time winding guard.
        constexpr f32 SqrtConstexpr(f32 value) noexcept
        {
            if (value <= 0.0f) return 0.0f;
            f32 estimate = value;
            for (u32 iteration = 0; iteration < 24u; ++iteration)
            {
                estimate = 0.5f * (estimate + (value / estimate));
            }
            return estimate;
        }

        constexpr void DecodeOctahedral(u16 encoded, f32 outNormal[3]) noexcept
        {
            const f32 ex = Detail::DequantizeSymmetric((encoded >> 8u) & 0xFFu);
            const f32 ey = Detail::DequantizeSymmetric(encoded & 0xFFu);

            f32 nx = ex;
            f32 ny = ey;
            const f32 nz = 1.0f - Detail::AbsF(ex) - Detail::AbsF(ey);
            if (nz < 0.0f)
            {
                const f32 signedX = nx;
                const f32 signedY = ny;
                nx = (1.0f - Detail::AbsF(signedY)) * Detail::SignNotZero(signedX);
                ny = (1.0f - Detail::AbsF(signedX)) * Detail::SignNotZero(signedY);
            }
            const f32 lengthSquared = (nx * nx) + (ny * ny) + (nz * nz);
            const f32 invLength = (lengthSquared > 0.0f) ? (1.0f / SqrtConstexpr(lengthSquared)) : 0.0f;

            outNormal[0] = nx * invLength;
            outNormal[1] = ny * invLength;
            outNormal[2] = nz * invLength;
        }

        constexpr void DecodePosition(const UnitCubeVertex& vertex, f32 outPosition[3]) noexcept
        {
            outPosition[0] = DecodeSnorm16(vertex.Position[0]);
            outPosition[1] = DecodeSnorm16(vertex.Position[1]);
            outPosition[2] = DecodeSnorm16(vertex.Position[2]);
        }

        // The face a normal names, in palette order. Mirrored by FaceIndexOf() in
        // the shaders; the cube only ever asks this of an axis normal.
        constexpr u32 FaceIndexForNormal(f32 x, f32 y, f32 z) noexcept
        {
            const f32 ax = Detail::AbsF(x);
            const f32 ay = Detail::AbsF(y);
            const f32 az = Detail::AbsF(z);
            if ((ax >= ay) && (ax >= az)) return (x >= 0.0f) ? 0u : 1u;
            if (ay >= az) return (y >= 0.0f) ? 2u : 3u;
            return (z >= 0.0f) ? 4u : 5u;
        }

        constexpr UnitCubeVertex MakeCubeVertex(f32 x, f32 y, f32 z,
                                                f32 nx, f32 ny, f32 nz) noexcept
        {
            UnitCubeVertex vertex{};
            vertex.Position[0] = EncodeSnorm16(x);
            vertex.Position[1] = EncodeSnorm16(y);
            vertex.Position[2] = EncodeSnorm16(z);
            vertex.Normal = EncodeOctahedral(nx, ny, nz);
            return vertex;
        }

        inline constexpr UnitCubeVertex kUnitCubeVertices[kUnitCubeVertexCount] =
        {
            MakeCubeVertex(  1.0f, -1.0f, -1.0f,   1.0f,  0.0f,  0.0f),   // +X
            MakeCubeVertex(  1.0f,  1.0f, -1.0f,   1.0f,  0.0f,  0.0f),   // +X
            MakeCubeVertex(  1.0f,  1.0f,  1.0f,   1.0f,  0.0f,  0.0f),   // +X
            MakeCubeVertex(  1.0f, -1.0f, -1.0f,   1.0f,  0.0f,  0.0f),   // +X
            MakeCubeVertex(  1.0f,  1.0f,  1.0f,   1.0f,  0.0f,  0.0f),   // +X
            MakeCubeVertex(  1.0f, -1.0f,  1.0f,   1.0f,  0.0f,  0.0f),   // +X
            MakeCubeVertex( -1.0f, -1.0f,  1.0f,  -1.0f,  0.0f,  0.0f),   // -X
            MakeCubeVertex( -1.0f,  1.0f,  1.0f,  -1.0f,  0.0f,  0.0f),   // -X
            MakeCubeVertex( -1.0f,  1.0f, -1.0f,  -1.0f,  0.0f,  0.0f),   // -X
            MakeCubeVertex( -1.0f, -1.0f,  1.0f,  -1.0f,  0.0f,  0.0f),   // -X
            MakeCubeVertex( -1.0f,  1.0f, -1.0f,  -1.0f,  0.0f,  0.0f),   // -X
            MakeCubeVertex( -1.0f, -1.0f, -1.0f,  -1.0f,  0.0f,  0.0f),   // -X
            MakeCubeVertex( -1.0f,  1.0f, -1.0f,   0.0f,  1.0f,  0.0f),   // +Y
            MakeCubeVertex( -1.0f,  1.0f,  1.0f,   0.0f,  1.0f,  0.0f),   // +Y
            MakeCubeVertex(  1.0f,  1.0f,  1.0f,   0.0f,  1.0f,  0.0f),   // +Y
            MakeCubeVertex( -1.0f,  1.0f, -1.0f,   0.0f,  1.0f,  0.0f),   // +Y
            MakeCubeVertex(  1.0f,  1.0f,  1.0f,   0.0f,  1.0f,  0.0f),   // +Y
            MakeCubeVertex(  1.0f,  1.0f, -1.0f,   0.0f,  1.0f,  0.0f),   // +Y
            MakeCubeVertex( -1.0f, -1.0f,  1.0f,   0.0f, -1.0f,  0.0f),   // -Y
            MakeCubeVertex( -1.0f, -1.0f, -1.0f,   0.0f, -1.0f,  0.0f),   // -Y
            MakeCubeVertex(  1.0f, -1.0f, -1.0f,   0.0f, -1.0f,  0.0f),   // -Y
            MakeCubeVertex( -1.0f, -1.0f,  1.0f,   0.0f, -1.0f,  0.0f),   // -Y
            MakeCubeVertex(  1.0f, -1.0f, -1.0f,   0.0f, -1.0f,  0.0f),   // -Y
            MakeCubeVertex(  1.0f, -1.0f,  1.0f,   0.0f, -1.0f,  0.0f),   // -Y
            MakeCubeVertex( -1.0f, -1.0f,  1.0f,   0.0f,  0.0f,  1.0f),   // +Z
            MakeCubeVertex(  1.0f, -1.0f,  1.0f,   0.0f,  0.0f,  1.0f),   // +Z
            MakeCubeVertex(  1.0f,  1.0f,  1.0f,   0.0f,  0.0f,  1.0f),   // +Z
            MakeCubeVertex( -1.0f, -1.0f,  1.0f,   0.0f,  0.0f,  1.0f),   // +Z
            MakeCubeVertex(  1.0f,  1.0f,  1.0f,   0.0f,  0.0f,  1.0f),   // +Z
            MakeCubeVertex( -1.0f,  1.0f,  1.0f,   0.0f,  0.0f,  1.0f),   // +Z
            MakeCubeVertex(  1.0f, -1.0f, -1.0f,   0.0f,  0.0f, -1.0f),   // -Z
            MakeCubeVertex( -1.0f, -1.0f, -1.0f,   0.0f,  0.0f, -1.0f),   // -Z
            MakeCubeVertex( -1.0f,  1.0f, -1.0f,   0.0f,  0.0f, -1.0f),   // -Z
            MakeCubeVertex(  1.0f, -1.0f, -1.0f,   0.0f,  0.0f, -1.0f),   // -Z
            MakeCubeVertex( -1.0f,  1.0f, -1.0f,   0.0f,  0.0f, -1.0f),   // -Z
            MakeCubeVertex(  1.0f,  1.0f, -1.0f,   0.0f,  0.0f, -1.0f),   // -Z
        };

        // Identity: the cube is a soup, and the index list exists so a triangle can
        // be addressed by number (the culling pass, the meshlet table).
        inline constexpr u32 kUnitCubeIndices[kUnitCubeIndexCount] =
        {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
            12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35
        };
    }
}
