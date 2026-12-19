// Local re-bake of Assets/Cooked/Terrain/world.heightmap.bin's generator path, for
// measurement only: the real file is written by 05_AssetCooker on Windows/CI (same
// loop, same header - see CookWorldHeightmap). Prints the runtime's `heightmap:`
// summary line so README prose can quote the numbers this tree actually produces.

#include <cstdio>
#include <cstring>

#include "01_Core/Math/HeightField.h"

int main(int argc, char** argv)
{
    using namespace VZ::HeightField;

    static f32 heights[kSide * kSide];

    for (u32 row = 0; row < kSide; ++row)
    {
        const f32 z = -kHalfMetres + ((static_cast<f32>(row) + 0.5f) * kTexelMetres);
        for (u32 column = 0; column < kSide; ++column)
        {
            const f32 x = -kHalfMetres + ((static_cast<f32>(column) + 0.5f) * kTexelMetres);
            heights[(row * kSide) + column] = ArchipelagoMetres(x, z);
        }
    }

    f32 minMetres = heights[0];
    f32 maxMetres = heights[0];
    for (u32 texel = 1; texel < (kSide * kSide); ++texel)
    {
        if (heights[texel] < minMetres) minMetres = heights[texel];
        if (heights[texel] > maxMetres) maxMetres = heights[texel];
    }

    BlobHeader header{};
    header.Magic = kMagic;
    header.Version = kVersion;
    header.Side = kSide;
    header.Format = kFormatR32Float;
    header.MinMetres = minMetres;
    header.MaxMetres = maxMetres;

    const char* path = (argc > 1) ? argv[1] : "harness/world.heightmap.bin";
    FILE* file = std::fopen(path, "wb");
    if (file == nullptr)
    {
        std::fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    std::fwrite(&header, 1, sizeof(header), file);
    std::fwrite(heights, 1, kPayloadBytes, file);
    std::fclose(file);

    std::printf("heightmap: %ux%u R32_FLOAT, 2 m texels over 4096 m, from the archipelago, "
                "range %lld .. %lld cm, %llu bytes\n",
                kSide, kSide, static_cast<long long>(minMetres * 100.0f),
                static_cast<long long>(maxMetres * 100.0f),
                static_cast<unsigned long long>(kBlobBytes));
    return 0;
}
