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
// Layout: position (3 floats) + flat per-face colour (3 floats), 24 bytes, no
// index buffer indirection in the vertex data itself. The mesh is a triangle
// soup; the "index buffer" is an identity list over it (see kIndices), which is
// what makes the cooking step and the GPU pass agree on what a triangle index
// means without a second vertex layout.
//
// Winding: clockwise as seen from outside, i.e. the right-hand-rule normal
// (v1 - v0) x (v2 - v0) points away from the centre. That is what
// D3D12_CULL_MODE_BACK with FrontCounterClockwise = FALSE calls a front face.
// SceneRenderer still pins it with a compile-time check over this same table.
//

namespace VZ
{
    namespace Geometry
    {
        using u32 = std::uint32_t;

        struct UnitCubeVertex
        {
            float Position[3];
            float Color[3];
        };

        static constexpr u32 kUnitCubeVertexCount = 36;
        static constexpr u32 kUnitCubeTriangleCount = 12;
        static constexpr u32 kUnitCubeIndexCount = kUnitCubeTriangleCount * 3u;
        static constexpr u32 kUnitCubeVertexStride = 24;

        static_assert(sizeof(UnitCubeVertex) == kUnitCubeVertexStride,
                      "UnitCubeVertex must stay tightly packed at 24 bytes");
        static_assert(kUnitCubeIndexCount == kUnitCubeVertexCount,
                      "the cube is a triangle soup: one index per vertex, identity order");

        inline constexpr UnitCubeVertex kUnitCubeVertices[kUnitCubeVertexCount] =
        {
            {    1.0f,   -1.0f,   -1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,    1.0f,   -1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,    1.0f,    1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,   -1.0f,   -1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,    1.0f,    1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {    1.0f,   -1.0f,    1.0f, 1.00f, 0.25f, 0.25f },   // +X
            {   -1.0f,   -1.0f,    1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,    1.0f,    1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,    1.0f,   -1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,   -1.0f,    1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,    1.0f,   -1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,   -1.0f,   -1.0f, 0.25f, 0.85f, 0.95f },   // -X
            {   -1.0f,    1.0f,   -1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {   -1.0f,    1.0f,    1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {    1.0f,    1.0f,    1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {   -1.0f,    1.0f,   -1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {    1.0f,    1.0f,    1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {    1.0f,    1.0f,   -1.0f, 0.35f, 0.90f, 0.35f },   // +Y
            {   -1.0f,   -1.0f,    1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {   -1.0f,   -1.0f,   -1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {    1.0f,   -1.0f,   -1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {   -1.0f,   -1.0f,    1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {    1.0f,   -1.0f,   -1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {    1.0f,   -1.0f,    1.0f, 0.85f, 0.35f, 0.85f },   // -Y
            {   -1.0f,   -1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {    1.0f,   -1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {    1.0f,    1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {   -1.0f,   -1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {    1.0f,    1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {   -1.0f,    1.0f,    1.0f, 0.35f, 0.55f, 1.00f },   // +Z
            {    1.0f,   -1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {   -1.0f,   -1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {   -1.0f,    1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {    1.0f,   -1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {   -1.0f,    1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
            {    1.0f,    1.0f,   -1.0f, 0.95f, 0.85f, 0.30f },   // -Z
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
