#include "03_Renderer/TerrainPass.h"
#include "01_Core/Math/Math.h"   // IsFinite, the gate on a frustum plane and an eye
#include "01_Core/Texture/VTex.h" // the .vtex the albedo array is cooked into (shared format)

#if defined(_MSC_VER)
#include <windows.h>        // HRESULT/E_FAIL, and the same order PipelineState.cpp uses
#include <cstring>          // memcpy: the height field is copied as the bytes that were cooked
#endif

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

//
// TerrainPass.cpp - root signature, two rasterizer states, the clipmap rectangle list.
//
// The two pipeline states differ in exactly two fields of
// D3D12_RASTERIZER_DESC:
//
//   solid       FillMode = SOLID      CullMode = BACK   (the winding is proven up)
//   wireframe   FillMode = WIREFRAME  CullMode = NONE   (a wireframe must show the
//                                                        far side's edges too, and
//                                                        a line has no facing to
//                                                        cull by)
//
// Everything else - depth state, blend state, render target formats, the root
// signature, both shaders - is identical, so pressing 'G' changes the picture and
// nothing else. Both are created at initialization: a PSO that only exists after a
// key press is a PSO no automated run ever validates.
//

namespace VZ
{
    namespace
    {
        // -----------------------------------------------------------------------
        // The world height field.
        //
        // One buffer, one lifetime: LoadHeightmap() fills it from the cooked blob (or from
        // the generator when there is no blob), the upload sends exactly these bytes to
        // the GPU, and SampleHeight() reads them back with the same bilinear, clamped
        // filter the shader's sampler applies. There is no second copy of the ground
        // anywhere in the process, which is what keeps "the camera 2 m above the surface"
        // and "the surface the vertex shader draws" the same surface.
        //
        // File-scope rather than a member because SampleHeight is static: the grid belongs
        // to the process, not to one pass, and --terrain-lod-test builds three passes on
        // the stack - a 16 MiB member would be a 16 MiB stack frame per pass.
        // -----------------------------------------------------------------------
        constexpr u32 kHeightSide = HeightField::kSide;
        constexpr u32 kHeightTexels = kHeightSide * kHeightSide;

        f32 s_Heights[kHeightTexels] = {};
        bool s_HeightsReady = false;            // the buffer holds *something* valid
        bool s_HeightsFromFile = false;         // ... namely the cooked blob, not the base field
        f32 s_HeightMin = 0.0f;
        f32 s_HeightMax = 0.0f;
        const wchar_t* s_HeightProblem = nullptr;

        // The 32 KiB min/max summary of the field above, built once when the field is
        // final and read by every rectangle's frustum test. File-scope for the same reason
        // the field is: it describes the ground, not one pass, and --terrain-lod-test
        // builds several passes on the stack.
        TerrainDetail::MinMaxHeightGrid s_MinMaxGrid;
        bool s_MinMaxReady = false;

        void RecomputeHeightRange() noexcept
        {
            f32 minimum = s_Heights[0];
            f32 maximum = s_Heights[0];
            for (u32 index = 1u; index < kHeightTexels; ++index)
            {
                if (s_Heights[index] < minimum) minimum = s_Heights[index];
                if (s_Heights[index] > maximum) maximum = s_Heights[index];
            }
            s_HeightMin = minimum;
            s_HeightMax = maximum;
        }

        // The archipelago, filled the way the cooker fills it: the same inline pipeline
        // - base profile, macro-masked massifs, water and slumping - over the same grid
        // in the header's orientation, so a runtime with no cooked assets draws the
        // ground a cooked run would have drawn, erosion and all, and it is the same
        // function, not a second copy of it.
        void FillBaseField() noexcept
        {
            HeightField::FillArchipelago(s_Heights);

            s_HeightsFromFile = false;
            s_HeightsReady = true;
            RecomputeHeightRange();
            (void)TerrainPass::RebuildMinMaxGrid();
        }

#if defined(_MSC_VER)
        // Reads exactly `bytes` into `destination`, looping over whatever the file system
        // hands back. A short read is a truncated file, not a retry.
        bool ReadFully(HANDLE file, void* destination, u64 bytes) noexcept
        {
            unsigned char* cursor = static_cast<unsigned char*>(destination);
            u64 remaining = bytes;
            while (remaining > 0ull)
            {
                const DWORD chunk = (remaining > 0x00800000ull) ? 0x00800000u
                                                                : static_cast<DWORD>(remaining);
                DWORD read = 0;
                if ((ReadFile(file, cursor, chunk, &read, nullptr) == FALSE) || (read == 0u))
                {
                    return false;
                }
                cursor += read;
                remaining -= read;
            }
            return true;
        }
#endif

        // The height field's texture upload: a load-time-only, blocking copy into a DEFAULT
        // heap texture, the same shape as GpuBuffer::UploadSync (staging resource, one-shot
        // command list, fence, bounded wait) because the RHI has no texture uploader of its
        // own and this is the only texture the engine uploads.
        bool UploadHeightmap(ID3D12Device* device,
                             ID3D12CommandQueue* queue,
                             ID3D12Resource* texture,
                             const void* texels) noexcept
        {
#if !defined(_MSC_VER)
            (void)device; (void)queue; (void)texture; (void)texels;
            return false;
#else
            if ((device == nullptr) || (queue == nullptr) || (texture == nullptr) || (texels == nullptr))
            {
                return false;
            }

            D3D12_RESOURCE_DESC desc = texture->GetDesc();

            D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
            UINT64 totalBytes = 0ull;
            UINT rowCount = 0u;
            UINT64 rowBytes = 0ull;
            device->GetCopyableFootprints(&desc, 0u, 1u, 0ull, &footprint, &rowCount, &rowBytes, &totalBytes);

            // 2048 x 2048 R32_FLOAT (8 192 bytes a row, 256-byte aligned) comes back as
            // exactly one row per row of the cooked file, so the payload is one memcpy and
            // the same bytes the CPU samples are the bytes the GPU sees.
            if ((totalBytes == 0ull) || (rowCount != kHeightSide) ||
                (rowBytes != (static_cast<UINT64>(kHeightSide) * HeightField::kTexelBytes)))
            {
                return false;
            }

            D3D12_HEAP_PROPERTIES uploadHeap{};
            uploadHeap.Type = D3D12_HEAP_TYPE_UPLOAD;
            uploadHeap.CreationNodeMask = 1;
            uploadHeap.VisibleNodeMask = 1;

            D3D12_RESOURCE_DESC stagingDesc{};
            stagingDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            stagingDesc.Width = totalBytes;
            stagingDesc.Height = 1;
            stagingDesc.DepthOrArraySize = 1;
            stagingDesc.MipLevels = 1;
            stagingDesc.Format = DXGI_FORMAT_UNKNOWN;
            stagingDesc.SampleDesc.Count = 1;
            stagingDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

            ID3D12Resource* staging = nullptr;
            if (FAILED(device->CreateCommittedResource(&uploadHeap, D3D12_HEAP_FLAG_NONE, &stagingDesc,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                       IID_PPV_ARGS(&staging))))
            {
                return false;
            }

            void* mapped = nullptr;
            const D3D12_RANGE readRange{ 0, 0 };        // the CPU never reads this buffer
            if (FAILED(staging->Map(0, &readRange, &mapped)) || (mapped == nullptr))
            {
                staging->Release();
                return false;
            }
            std::memcpy(mapped, texels, static_cast<std::size_t>(rowBytes * rowCount));
            staging->Unmap(0, nullptr);

            bool ok = false;
            ID3D12CommandAllocator* allocator = nullptr;
            ID3D12GraphicsCommandList* list = nullptr;
            ID3D12Fence* fence = nullptr;
            HANDLE event = nullptr;

            do
            {
                if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                          IID_PPV_ARGS(&allocator)))) break;
                if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator,
                                                     nullptr, IID_PPV_ARGS(&list)))) break;

                // The texture is created in COPY_DEST, so the copy needs no barrier before
                // it - only the one after, which is what the next draw expects.
                D3D12_TEXTURE_COPY_LOCATION destination{};
                destination.pResource = texture;
                destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                destination.SubresourceIndex = 0u;

                D3D12_TEXTURE_COPY_LOCATION source{};
                source.pResource = staging;
                source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                source.PlacedFootprint = footprint;

                list->CopyTextureRegion(&destination, 0u, 0u, 0u, &source, nullptr);

                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Transition.pResource = texture;
                barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                list->ResourceBarrier(1u, &barrier);

                if (FAILED(list->Close())) break;

                ID3D12CommandList* lists[] = { list };
                queue->ExecuteCommandLists(1u, lists);

                if (FAILED(device->CreateFence(0ull, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) break;

                event = CreateEventExW(nullptr, nullptr, 0, EVENT_MODIFY_STATE | SYNCHRONIZE);
                if (event == nullptr) break;

                constexpr u64 kSignalValue = 1ull;
                if (FAILED(queue->Signal(fence, kSignalValue))) break;

                if (fence->GetCompletedValue() < kSignalValue)
                {
                    if (FAILED(fence->SetEventOnCompletion(kSignalValue, event))) break;
                    // Bounded, like the cube's upload: a queue that never makes progress
                    // must fail the load, not hang the process.
                    constexpr DWORD kTimeoutMilliseconds = 30000u;
                    if (WaitForSingleObject(event, kTimeoutMilliseconds) != WAIT_OBJECT_0) break;
                }

                ok = true;
            }
            while (false);

            if (event != nullptr) (void)CloseHandle(event);
            if (fence != nullptr) fence->Release();
            if (list != nullptr) list->Release();
            if (allocator != nullptr) allocator->Release();
            staging->Release();

            return ok;
#endif
        }

        // -----------------------------------------------------------------------
        // The terrain's albedo array.
        //
        // The cooked .vtex read as subresource slices - four BC1 layers, each layer's
        // mip chain at the aligned row pitch - plus the dimensions the GPU texture is
        // created with and whether the file carries the user's textures or the neutral
        // stub. Same lifetime rule as s_Heights: one read at load, one upload, no
        // second copy kept in the process.
        //
        // A file that is missing, truncated, or not a vtex is NOT a launch failure: it
        // falls back to the stub exactly as the height map falls back to its generator,
        // and s_AlbedoProblem says why. What never falls through silently is a file
        // that parses but is not the format this shader samples - that becomes the
        // stub too, with the reason attached. Either way the draw gets a real t2 and a
        // real [3] table; only HasCustomTextures differs, and that is one root constant.
        constexpr u64 kMaxAlbedoFileBytes =
            VTex::FileBytes(VTex::kMaxDimension, VTex::kMaxDimension,
                            VTex::MipCount(VTex::kMaxDimension, VTex::kMaxDimension),
                            VTex::kLayerCount);
        constexpr u32 kMaxTextureSlices =
            VTex::kLayerCount * VTex::MipCount(VTex::kMaxDimension, VTex::kMaxDimension);

        u8 s_AlbedoFile[kMaxAlbedoFileBytes] = {};
        u64 s_AlbedoFileBytes = 0ull;
        u32 s_AlbedoWidth = 0u;
        u32 s_AlbedoHeight = 0u;
        u32 s_AlbedoMips = 0u;
        u8 s_AlbedoHasCustom = 0u;
        const wchar_t* s_AlbedoProblem = nullptr;
        bool s_AlbedoFromFile = false;

        struct TextureSlice
        {
            const u8* Data;
            u64       Bytes;
        };
        TextureSlice s_AlbedoSlices[kMaxTextureSlices] = {};
        u32 s_AlbedoSliceCount = 0u;

        // The neutral stub in slice form: four 4 x 4 BC1 layers, one mip, flag 0.
        // Bytes come from the container's own layout math so the slices cannot drift
        // from what BuildStub wrote.
        void UseAlbedoStub(const wchar_t* problem) noexcept
        {
            s_AlbedoProblem = problem;
            s_AlbedoHasCustom = 0u;
            s_AlbedoFromFile = false;
            s_AlbedoFileBytes = VTex::BuildStub(s_AlbedoFile, sizeof(s_AlbedoFile));
            s_AlbedoWidth = VTex::kMinDimension;
            s_AlbedoHeight = VTex::kMinDimension;
            s_AlbedoMips = 1u;
            s_AlbedoSliceCount = VTex::kLayerCount;
            for (u32 layer = 0u; layer < VTex::kLayerCount; ++layer)
            {
                const u32 subresource = layer * s_AlbedoMips;
                s_AlbedoSlices[layer].Data =
                    s_AlbedoFile + sizeof(VTex::Header) +
                    VTex::SubresourceOffset(subresource, s_AlbedoWidth, s_AlbedoHeight,
                                            s_AlbedoMips);
                s_AlbedoSlices[layer].Bytes =
                    VTex::SubresourceBytes(s_AlbedoWidth, s_AlbedoHeight);
            }
        }

        // Reads the cooked albedo array into s_AlbedoFile and slices it. Never returns
        // false: every failure path installs the stub, because a launch without user
        // textures is a supported configuration, not a broken one - that is the entire
        // CI story. Returns nothing; the state after the call is always drawable.
        void LoadAlbedoVtex(const wchar_t* path) noexcept
        {
            s_AlbedoProblem = nullptr;
            s_AlbedoFromFile = false;

#if !defined(_MSC_VER)
            (void)path;
            UseAlbedoStub(L"cooked textures need a Windows build");
#else
            if ((path == nullptr) || (path[0] == L'\0'))
            {
                UseAlbedoStub(L"no cooked albedo was named");
                return;
            }

            const HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file == INVALID_HANDLE_VALUE)
            {
                UseAlbedoStub(L"the cooked albedo could not be opened");
                return;
            }

            LARGE_INTEGER size{};
            VTex::Header header{};
            const wchar_t* problem = nullptr;
            bool readOk = false;

            do
            {
                if ((GetFileSizeEx(file, &size) == FALSE) ||
                    (size.QuadPart < static_cast<LONGLONG>(sizeof(VTex::Header))))
                {
                    problem = L"the cooked albedo is smaller than its header";
                    break;
                }

                DWORD headerRead = 0u;
                if ((ReadFile(file, &header, static_cast<DWORD>(sizeof(header)),
                              &headerRead, nullptr) == FALSE) ||
                    (headerRead != sizeof(header)))
                {
                    problem = L"the cooked albedo header could not be read";
                    break;
                }

                // Every field the shader and the upload depend on, checked before a
                // single payload byte is trusted: magic and version (some other file
                // with a plausible size), BC1 sRGB (the only format the pixel shader
                // samples), four layers (the array it declares), power-of-two sides in
                // the container's range, and a mip count that matches the geometry -
                // a chain that stops short of 4 x 4 would leave the top mips to be
                // invented by the driver.
                const bool dimensionsPlausible =
                    (header.Width >= VTex::kMinDimension) &&
                    (header.Height >= VTex::kMinDimension) &&
                    (header.Width <= VTex::kMaxDimension) &&
                    (header.Height <= VTex::kMaxDimension) &&
                    ((header.Width & (header.Width - 1u)) == 0u) &&
                    ((header.Height & (header.Height - 1u)) == 0u);
                const bool mipsMatch =
                    (header.MipLevels == VTex::MipCount(header.Width, header.Height));

                if (header.Magic != VTex::kMagic)
                {
                    problem = L"the cooked albedo is not a VVTX file";
                }
                else if (header.Version != VTex::kVersion)
                {
                    problem = L"the cooked albedo has a version this build does not know";
                }
                else if (header.Format != VTex::kFormatBc1Srgb)
                {
                    problem = L"the cooked albedo is not BC1 sRGB";
                }
                else if (header.LayerCount != VTex::kLayerCount)
                {
                    problem = L"the cooked albedo does not have exactly four layers";
                }
                else if (!dimensionsPlausible)
                {
                    problem = L"the cooked albedo is not a power of two in 4 .. 1024";
                }
                else if (!mipsMatch)
                {
                    problem = L"the cooked albedo's mip count does not match its size";
                }
                else if (size.QuadPart !=
                         static_cast<LONGLONG>(VTex::FileBytes(header.Width, header.Height,
                                                               header.MipLevels,
                                                               header.LayerCount)))
                {
                    problem = L"the cooked albedo is not the size its header describes";
                }
                if (problem != nullptr) break;

                // The payload: read as one block - the file is packed tightly, and the
                // slices below walk it with the container's own offsets.
                const u64 payloadBytes = static_cast<u64>(size.QuadPart) -
                                         static_cast<u64>(sizeof(VTex::Header));
                if ((sizeof(VTex::Header) + payloadBytes) > kMaxAlbedoFileBytes)
                {
                    problem = L"the cooked albedo is larger than this build expects";
                    break;
                }

                DWORD payloadRead = 0u;
                if ((ReadFile(file, s_AlbedoFile + sizeof(VTex::Header),
                              static_cast<DWORD>(payloadBytes), &payloadRead, nullptr) == FALSE) ||
                    (payloadRead != payloadBytes))
                {
                    problem = L"the cooked albedo payload could not be read";
                    break;
                }

                std::memcpy(s_AlbedoFile, &header, sizeof(header));
                s_AlbedoFileBytes = static_cast<u64>(size.QuadPart);
                s_AlbedoWidth = header.Width;
                s_AlbedoHeight = header.Height;
                s_AlbedoMips = header.MipLevels;
                // A flag of 1 with an empty LayerMask is a file the cooker never
                // writes (it sets both together): treat it as the stub rather than
                // sampling an array whose layers the mask says do not exist.
                s_AlbedoHasCustom = static_cast<u8>(
                    ((header.HasCustomTextures != 0u) && (header.LayerMask != 0u)) ? 1u : 0u);
                s_AlbedoFromFile = true;
                s_AlbedoProblem = nullptr;

                // Subresource order is the one D3D12 walks: layer * mips + mip.
                s_AlbedoSliceCount = header.LayerCount * header.MipLevels;
                for (u32 subresource = 0u; subresource < s_AlbedoSliceCount; ++subresource)
                {
                    s_AlbedoSlices[subresource].Data =
                        s_AlbedoFile + sizeof(VTex::Header) +
                        VTex::SubresourceOffset(subresource, header.Width, header.Height,
                                                header.MipLevels);
                    s_AlbedoSlices[subresource].Bytes =
                        VTex::SubresourceBytes(VTex::MipDimension(header.Width,
                                                                  subresource % header.MipLevels),
                                               VTex::MipDimension(header.Height,
                                                                  subresource % header.MipLevels));
                }
                readOk = true;
            }
            while (false);

            (void)CloseHandle(file);

            if (!readOk)
            {
                // The stub, with whatever the file actually complained about - the
                // reason is quoted by the caller's trace so "why is the ground
                // procedural" is answerable without a debugger.
                UseAlbedoStub((problem != nullptr) ? problem
                                                   : L"the cooked albedo could not be read");
            }
#endif
        }

        // -----------------------------------------------------------------------
        // The terrain's normal map array.
        //
        // The same container as the albedo's, format 80 (DXGI_FORMAT_BC5_UNORM):
        // four layers of tangent-space RG, uploaded as blocks and never decoded.
        // Same rules, same words: a missing, truncated or foreign file is not a
        // launch failure - it becomes the flat (128, 128) stub with a reason
        // attached, which is the state a CI run and an empty Textures folder
        // cook. Either way the draw gets a real t3 and a real [4] table; only
        // HasCustomNormals differs, and that is one root constant.
        constexpr u64 kMaxNormalsFileBytes =
            VTex::FileBytes(VTex::kMaxDimension, VTex::kMaxDimension,
                            VTex::MipCount(VTex::kMaxDimension, VTex::kMaxDimension),
                            VTex::kLayerCount, 16ull);

        u8 s_NormalsFile[kMaxNormalsFileBytes] = {};
        u64 s_NormalsFileBytes = 0ull;
        u32 s_NormalsWidth = 0u;
        u32 s_NormalsHeight = 0u;
        u32 s_NormalsMips = 0u;
        u8 s_NormalsHasCustom = 0u;
        const wchar_t* s_NormalsProblem = nullptr;
        bool s_NormalsFromFile = false;

        TextureSlice s_NormalsSlices[kMaxTextureSlices] = {};
        u32 s_NormalsSliceCount = 0u;

        // The neutral stub in slice form: four 4 x 4 BC5 layers of flat (128, 128),
        // one mip, flag 0. Offsets come from the container's own layout math at
        // sixteen bytes a block, so the slices cannot drift from BuildStubBc5.
        void UseNormalsStub(const wchar_t* problem) noexcept
        {
            s_NormalsProblem = problem;
            s_NormalsHasCustom = 0u;
            s_NormalsFromFile = false;
            s_NormalsFileBytes = VTex::BuildStubBc5(s_NormalsFile, sizeof(s_NormalsFile));
            s_NormalsWidth = VTex::kMinDimension;
            s_NormalsHeight = VTex::kMinDimension;
            s_NormalsMips = 1u;
            s_NormalsSliceCount = VTex::kLayerCount;
            for (u32 layer = 0u; layer < VTex::kLayerCount; ++layer)
            {
                const u32 subresource = layer * s_NormalsMips;
                s_NormalsSlices[layer].Data =
                    s_NormalsFile + sizeof(VTex::Header) +
                    VTex::SubresourceOffset(subresource, s_NormalsWidth, s_NormalsHeight,
                                            s_NormalsMips, 16ull);
                s_NormalsSlices[layer].Bytes =
                    VTex::SubresourceBytes(s_NormalsWidth, s_NormalsHeight, 16ull);
            }
        }

        // Reads the cooked normal map array into s_NormalsFile and slices it. Never
        // returns false: every failure path installs the flat stub, because a launch
        // without normal maps is a supported configuration - the shader then lights
        // the macro normal alone, which is what CI renders.
        void LoadNormalsVtex(const wchar_t* path) noexcept
        {
            s_NormalsProblem = nullptr;
            s_NormalsFromFile = false;

#if !defined(_MSC_VER)
            (void)path;
            UseNormalsStub(L"cooked normal maps need a Windows build");
#else
            if ((path == nullptr) || (path[0] == L'\0'))
            {
                UseNormalsStub(L"no cooked normal maps were named");
                return;
            }

            const HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file == INVALID_HANDLE_VALUE)
            {
                UseNormalsStub(L"the cooked normal maps could not be opened");
                return;
            }

            LARGE_INTEGER size{};
            VTex::Header header{};
            const wchar_t* problem = nullptr;
            bool readOk = false;

            do
            {
                if ((GetFileSizeEx(file, &size) == FALSE) ||
                    (size.QuadPart < static_cast<LONGLONG>(sizeof(VTex::Header))))
                {
                    problem = L"the cooked normal maps are smaller than their header";
                    break;
                }

                DWORD headerRead = 0u;
                if ((ReadFile(file, &header, static_cast<DWORD>(sizeof(header)),
                              &headerRead, nullptr) == FALSE) ||
                    (headerRead != sizeof(header)))
                {
                    problem = L"the cooked normal maps header could not be read";
                    break;
                }

                // The same gauntlet as the albedo: magic, version, BC5 (the only
                // format the normal path samples), four layers, power-of-two sides,
                // a complete mip chain, and a payload that matches the arithmetic.
                const bool dimensionsPlausible =
                    (header.Width >= VTex::kMinDimension) &&
                    (header.Height >= VTex::kMinDimension) &&
                    (header.Width <= VTex::kMaxDimension) &&
                    (header.Height <= VTex::kMaxDimension) &&
                    ((header.Width & (header.Width - 1u)) == 0u) &&
                    ((header.Height & (header.Height - 1u)) == 0u);
                const bool mipsMatch =
                    (header.MipLevels == VTex::MipCount(header.Width, header.Height));

                if (header.Magic != VTex::kMagic)
                {
                    problem = L"the cooked normal maps are not a VVTX file";
                }
                else if (header.Version != VTex::kVersion)
                {
                    problem = L"the cooked normal maps have a version this build does not know";
                }
                else if (header.Format != VTex::kFormatBc5Unorm)
                {
                    problem = L"the cooked normal maps are not BC5 UNORM";
                }
                else if (header.LayerCount != VTex::kLayerCount)
                {
                    problem = L"the cooked normal maps do not have exactly four layers";
                }
                else if (!dimensionsPlausible)
                {
                    problem = L"the cooked normal maps are not a power of two in 4 .. 1024";
                }
                else if (!mipsMatch)
                {
                    problem = L"the cooked normal maps mip count does not match their size";
                }
                else if (size.QuadPart !=
                         static_cast<LONGLONG>(VTex::FileBytes(header.Width, header.Height,
                                                               header.MipLevels,
                                                               header.LayerCount, 16ull)))
                {
                    problem = L"the cooked normal maps are not the size their header describes";
                }
                if (problem != nullptr) break;

                const u64 payloadBytes = static_cast<u64>(size.QuadPart) -
                                         static_cast<u64>(sizeof(VTex::Header));
                if ((sizeof(VTex::Header) + payloadBytes) > kMaxNormalsFileBytes)
                {
                    problem = L"the cooked normal maps are larger than this build expects";
                    break;
                }

                DWORD payloadRead = 0u;
                if ((ReadFile(file, s_NormalsFile + sizeof(VTex::Header),
                              static_cast<DWORD>(payloadBytes), &payloadRead, nullptr) == FALSE) ||
                    (payloadRead != payloadBytes))
                {
                    problem = L"the cooked normal maps payload could not be read";
                    break;
                }

                std::memcpy(s_NormalsFile, &header, sizeof(header));
                s_NormalsFileBytes = static_cast<u64>(size.QuadPart);
                s_NormalsWidth = header.Width;
                s_NormalsHeight = header.Height;
                s_NormalsMips = header.MipLevels;
                // Same consistency guard as the albedo: flag 1 with an empty mask is
                // a file the cooker never writes - treat it as the flat stub.
                s_NormalsHasCustom = static_cast<u8>(
                    ((header.HasCustomTextures != 0u) && (header.LayerMask != 0u)) ? 1u : 0u);
                s_NormalsFromFile = true;
                s_NormalsProblem = nullptr;

                s_NormalsSliceCount = header.LayerCount * header.MipLevels;
                for (u32 subresource = 0u; subresource < s_NormalsSliceCount; ++subresource)
                {
                    s_NormalsSlices[subresource].Data =
                        s_NormalsFile + sizeof(VTex::Header) +
                        VTex::SubresourceOffset(subresource, header.Width, header.Height,
                                                header.MipLevels, 16ull);
                    s_NormalsSlices[subresource].Bytes =
                        VTex::SubresourceBytes(VTex::MipDimension(header.Width,
                                                                  subresource % header.MipLevels),
                                               VTex::MipDimension(header.Height,
                                                                  subresource % header.MipLevels),
                                               16ull);
                }
                readOk = true;
            }
            while (false);

            (void)CloseHandle(file);

            if (!readOk)
            {
                UseNormalsStub((problem != nullptr) ? problem
                                                    : L"the cooked normal maps could not be read");
            }
#endif
        }

        // The general texture upload the albedo array needs: the same one-shot staging
        // copy as UploadHeightmap, but over every subresource of an array. Each layer's
        // rows land at the *device's* footprints - 256-byte row pitch, the runtime's own
        // subresource placement - which is why the file is walked slice by slice instead
        // of being memcpy'd as one blob: the vtex packs rows tightly aligned but its
        // offsets are its own, and only the row geometry is guaranteed to agree. It does
        // agree (both sides align rows to 256), so each slice is one memcpy.
        bool UploadTextureSlices(ID3D12Device* device,
                                 ID3D12CommandQueue* queue,
                                 ID3D12Resource* texture,
                                 const TextureSlice* slices,
                                 u32 sliceCount) noexcept
        {
#if !defined(_MSC_VER)
            (void)device; (void)queue; (void)texture; (void)slices; (void)sliceCount;
            return false;
#else
            if ((device == nullptr) || (queue == nullptr) || (texture == nullptr) ||
                (slices == nullptr) || (sliceCount == 0u) || (sliceCount > kMaxTextureSlices))
            {
                return false;
            }

            D3D12_RESOURCE_DESC desc = texture->GetDesc();

            D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprints[kMaxTextureSlices] = {};
            UINT rowCounters[kMaxTextureSlices] = {};
            UINT64 rowSizes[kMaxTextureSlices] = {};
            UINT64 totalBytes = 0ull;
            device->GetCopyableFootprints(&desc, 0u, sliceCount, 0ull, footprints,
                                          rowCounters, rowSizes, &totalBytes);
            if (totalBytes == 0ull) return false;

            D3D12_HEAP_PROPERTIES uploadHeap{};
            uploadHeap.Type = D3D12_HEAP_TYPE_UPLOAD;
            uploadHeap.CreationNodeMask = 1;
            uploadHeap.VisibleNodeMask = 1;

            D3D12_RESOURCE_DESC stagingDesc{};
            stagingDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            stagingDesc.Width = totalBytes;
            stagingDesc.Height = 1;
            stagingDesc.DepthOrArraySize = 1;
            stagingDesc.MipLevels = 1;
            stagingDesc.Format = DXGI_FORMAT_UNKNOWN;
            stagingDesc.SampleDesc.Count = 1;
            stagingDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

            ID3D12Resource* staging = nullptr;
            if (FAILED(device->CreateCommittedResource(&uploadHeap, D3D12_HEAP_FLAG_NONE,
                                                       &stagingDesc,
                                                       D3D12_RESOURCE_STATE_GENERIC_READ,
                                                       nullptr, IID_PPV_ARGS(&staging))))
            {
                return false;
            }

            void* mapped = nullptr;
            const D3D12_RANGE readRange{ 0, 0 };        // the CPU never reads this buffer
            if (FAILED(staging->Map(0, &readRange, &mapped)) || (mapped == nullptr))
            {
                staging->Release();
                return false;
            }

            for (u32 slice = 0u; slice < sliceCount; ++slice)
            {
                const u64 room = footprints[slice].Footprint.RowPitch *
                                 static_cast<u64>(rowCounters[slice]);
                if ((slices[slice].Data == nullptr) || (slices[slice].Bytes > room))
                {
                    staging->Unmap(0, nullptr);
                    staging->Release();
                    return false;
                }
                std::memcpy(static_cast<u8*>(mapped) + footprints[slice].Offset,
                            slices[slice].Data, static_cast<std::size_t>(slices[slice].Bytes));
            }
            staging->Unmap(0, nullptr);

            bool ok = false;
            ID3D12CommandAllocator* allocator = nullptr;
            ID3D12GraphicsCommandList* list = nullptr;
            ID3D12Fence* fence = nullptr;
            HANDLE event = nullptr;

            do
            {
                if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                          IID_PPV_ARGS(&allocator)))) break;
                if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator,
                                                     nullptr, IID_PPV_ARGS(&list)))) break;

                // Every subresource, then one barrier for all of them: the texture was
                // created in COPY_DEST, so the copies need no barrier before - only the
                // one after, which is what the first draw expects.
                for (u32 slice = 0u; slice < sliceCount; ++slice)
                {
                    D3D12_TEXTURE_COPY_LOCATION destination{};
                    destination.pResource = texture;
                    destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    destination.SubresourceIndex = slice;

                    D3D12_TEXTURE_COPY_LOCATION source{};
                    source.pResource = staging;
                    source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                    source.PlacedFootprint = footprints[slice];

                    list->CopyTextureRegion(&destination, 0u, 0u, 0u, &source, nullptr);
                }

                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Transition.pResource = texture;
                barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
                barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                list->ResourceBarrier(1u, &barrier);

                if (FAILED(list->Close())) break;

                ID3D12CommandList* lists[] = { list };
                queue->ExecuteCommandLists(1u, lists);

                if (FAILED(device->CreateFence(0ull, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
                    break;

                event = CreateEventExW(nullptr, nullptr, 0, EVENT_MODIFY_STATE | SYNCHRONIZE);
                if (event == nullptr) break;

                constexpr u64 kSignalValue = 1ull;
                if (FAILED(queue->Signal(fence, kSignalValue))) break;

                if (fence->GetCompletedValue() < kSignalValue)
                {
                    if (FAILED(fence->SetEventOnCompletion(kSignalValue, event))) break;
                    // Bounded, like every other upload here: a queue that never makes
                    // progress must fail the load, not hang the process.
                    constexpr DWORD kTimeoutMilliseconds = 30000u;
                    if (WaitForSingleObject(event, kTimeoutMilliseconds) != WAIT_OBJECT_0) break;
                }

                ok = true;
            }
            while (false);

            if (event != nullptr) (void)CloseHandle(event);
            if (fence != nullptr) fence->Release();
            if (list != nullptr) list->Release();
            if (allocator != nullptr) allocator->Release();
            staging->Release();

            return ok;
#endif
        }
    }

    bool TerrainPass::Initialize(ID3D12Device* device,
                                 const ShaderCache& shaders,
                                 Rhi::RootSignature::BindingMode mode,
                                 DXGI_FORMAT renderTargetFormat,
                                 DXGI_FORMAT depthStencilFormat,
                                 Rhi::BindlessHeap& bindlessHeap,
                                 ID3D12CommandQueue* uploadQueue,
                                 const wchar_t* heightmapPath,
                                 const wchar_t* albedoPath,
                                 const wchar_t* normalsPath,
                                 const wchar_t* debugName) noexcept
    {
        Shutdown();
        m_LastResult = 0;

        if (device == nullptr) return false;

        const void* vertexShader = shaders.Bytecode(ShaderCache::Id::TerrainVS);
        const u32 vertexShaderSize = shaders.Size(ShaderCache::Id::TerrainVS);

        // The grade is one body compiled twice: PSMain (ps_6_6) reaches the albedo
        // array through ResourceDescriptorHeap[slot], PSMainTable (ps_6_0) through root
        // parameter [3]. The choice follows the binding mode the root signature below is
        // built with, so a PSO can never carry a blob whose binding model contradicts
        // the signature it is validated against - the whole reason the pair exists.
        const ShaderCache::Id pixelShaderId =
            (mode == Rhi::RootSignature::BindingMode::DescriptorTable)
                ? ShaderCache::Id::TerrainTablePS
                : ShaderCache::Id::TerrainPS;
        const void* pixelShader = shaders.Bytecode(pixelShaderId);
        const u32 pixelShaderSize = shaders.Size(pixelShaderId);
        // The scale references are a second pair of entry points in the same two files -
        // same root signature, same t1, same b1 - so they cost two blobs and no new state.
        const void* landmarkVertexShader = shaders.Bytecode(ShaderCache::Id::TerrainLandmarkVS);
        const u32 landmarkVertexShaderSize = shaders.Size(ShaderCache::Id::TerrainLandmarkVS);
        const void* landmarkPixelShader = shaders.Bytecode(ShaderCache::Id::TerrainLandmarkPS);
        const u32 landmarkPixelShaderSize = shaders.Size(ShaderCache::Id::TerrainLandmarkPS);
        if ((vertexShader == nullptr) || (vertexShaderSize == 0) ||
            (pixelShader == nullptr) || (pixelShaderSize == 0) ||
            (landmarkVertexShader == nullptr) || (landmarkVertexShaderSize == 0) ||
            (landmarkPixelShader == nullptr) || (landmarkPixelShaderSize == 0))
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // ---- root signature ---------------------------------------------------
        //
        // The same two-parameter shape the mesh pass uses (b0 root constants, b1 root
        // CBV) plus two parameters of its own: [2], a single-descriptor SRV table at t1
        // with its static linear CLAMP sampler at s0 - the world height field; and [3],
        // the same table shape at t2 with a static anisotropic (8x) sampler at s1 - the
        // four-layer BC1 albedo array. Both are [2] and [3] in both binding modes, so a
        // draw binds them at the same indices whichever mode the process runs in. The
        // unbounded t0 table the other passes get is deliberately absent here: an
        // unbounded range from t0 claims the rest of space 0 and would overlap these
        // t1/t2 ranges (the PSO then fails with E_INVALIDARG), and these shaders read
        // nothing at t0.
        if (!m_RootSignature.InitializeWithTerrain(device, mode, kRootConstantCount, true, debugName))
        {
            m_LastResult = m_RootSignature.LastResult();
            return false;
        }

        // ---- the world height field -------------------------------------------
        //
        // Loaded, uploaded and registered before the PSOs, so a signature the shader
        // cannot sample from fails here instead of at the first draw.
        if (!CreateHeightmapTexture(device, uploadQueue, bindlessHeap, heightmapPath))
        {
            m_RootSignature.Shutdown();
            return false;
        }

        // ---- the terrain's albedo array ---------------------------------------
        //
        // Same rule, same position in the sequence: the t2 descriptor exists before any
        // PSO is validated against the signature that declares it. LoadAlbedoVtex never
        // fails the launch (missing file = neutral stub = the CI configuration); only
        // the resource or the SRV themselves failing is fatal here.
        if (!CreateAlbedoTexture(device, uploadQueue, bindlessHeap, albedoPath))
        {
            m_RootSignature.Shutdown();
            return false;
        }

        // ---- the terrain's normal map array ---------------------------------
        //
        // Same rule, same position in the sequence: the t3 descriptor exists
        // before any PSO is validated against the signature that declares it.
        // LoadNormalsVtex never fails the launch (missing file = flat stub = the
        // CI configuration); only the resource or the SRV failing is fatal.
        if (!CreateNormalsTexture(device, uploadQueue, bindlessHeap, normalsPath))
        {
            m_RootSignature.Shutdown();
            return false;
        }

        Rhi::PipelineDesc desc;
        desc.VertexShaderBytecode = vertexShader;
        desc.VertexShaderSize = vertexShaderSize;
        desc.PixelShaderBytecode = pixelShader;
        desc.PixelShaderSize = pixelShaderSize;
        desc.RenderTargetFormat = renderTargetFormat;
        desc.DepthStencilFormat = depthStencilFormat;
        desc.DepthEnable = true;
        desc.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        // CW front faces: the same convention as the cube, and the same one
        // TerrainDetail::WindingFacesUp() proves for this grid at compile time.
        desc.FrontCounterClockwise = false;

        desc.CullMode = D3D12_CULL_MODE_BACK;
        desc.Wireframe = false;
        if (!m_Solid.Initialize(device, m_RootSignature.Get(), desc,
                                (debugName != nullptr) ? debugName : L"VectorZero Terrain Solid PSO"))
        {
            m_LastResult = m_Solid.LastResult();
            m_Solid.Shutdown();
            m_RootSignature.Shutdown();
            return false;
        }

        desc.CullMode = D3D12_CULL_MODE_NONE;
        desc.Wireframe = true;
        if (!m_Wireframe.Initialize(device, m_RootSignature.Get(), desc,
                                    (debugName != nullptr) ? debugName : L"VectorZero Terrain Wireframe PSO"))
        {
            m_LastResult = m_Wireframe.LastResult();
            m_Wireframe.Shutdown();
            m_Solid.Shutdown();
            m_RootSignature.Shutdown();
            return false;
        }

        // The scale references: closed boxes, solid fill, depth-tested against the ground
        // like everything else, and culled by neither face. A closed box drawn with back-face
        // culling is the same picture from outside - and a hole from inside, which is where a
        // camera walks when it reaches the foot of a 12 m tree - so the one place the terrain
        // does not cull is the place where its winding is the least observable. Built here,
        // with the other two, so the debug layer validates it on every run rather than on the
        // first 'B' a human presses.
        desc.VertexShaderBytecode = landmarkVertexShader;
        desc.VertexShaderSize = landmarkVertexShaderSize;
        desc.PixelShaderBytecode = landmarkPixelShader;
        desc.PixelShaderSize = landmarkPixelShaderSize;
        desc.CullMode = D3D12_CULL_MODE_NONE;
        desc.Wireframe = false;
        if (!m_LandmarkPipeline.Initialize(device, m_RootSignature.Get(), desc,
                                           (debugName != nullptr) ? debugName
                                                                  : L"VectorZero Terrain Landmarks PSO"))
        {
            m_LastResult = m_LandmarkPipeline.LastResult();
            m_LandmarkPipeline.Shutdown();
            m_Wireframe.Shutdown();
            m_Solid.Shutdown();
            m_RootSignature.Shutdown();
            return false;
        }

        return true;
    }

    void TerrainPass::Shutdown() noexcept
    {
        m_LandmarkPipeline.Shutdown();
        m_Wireframe.Shutdown();
        m_Solid.Shutdown();
        m_RootSignature.Shutdown();

        if (m_HeightmapTexture != nullptr)
        {
            m_HeightmapTexture->Release();
            m_HeightmapTexture = nullptr;
        }
        if (m_AlbedoTexture != nullptr)
        {
            m_AlbedoTexture->Release();
            m_AlbedoTexture = nullptr;
        }
        if (m_NormalsTexture != nullptr)
        {
            m_NormalsTexture->Release();
            m_NormalsTexture = nullptr;
        }
        if (m_BindlessHeap != nullptr)
        {
            // Release() treats kInvalidSlot as a no-op, so a pass that failed before
            // its SRVs were created still shuts down cleanly.
            m_BindlessHeap->Release(m_HeightmapSlot);
            m_BindlessHeap->Release(m_AlbedoSlot);
            m_BindlessHeap->Release(m_NormalsSlot);
            m_BindlessHeap = nullptr;
        }
        m_HeightmapSlot = 0u;
        m_HeightmapTable = D3D12_GPU_DESCRIPTOR_HANDLE{};
        m_AlbedoSlot = 0u;
        m_AlbedoTable = D3D12_GPU_DESCRIPTOR_HANDLE{};
        m_HasCustomTextures = 0u;
        m_NormalsSlot = 0u;
        m_NormalsTable = D3D12_GPU_DESCRIPTOR_HANDLE{};
        m_HasCustomNormals = 0u;
        m_WireframeEnabled = false;
        m_Enabled = true;
        m_LandmarksEnabled = false;
        m_LandmarkCount = 0u;
        m_AutoLod = true;
        m_PinnedLod = 0u;
        m_BaseLodOffset = 0u;
        m_RectCount = 0u;
        m_CentreX = 0.0f;
        m_CentreZ = 0.0f;
        m_CameraOverBlock = false;
        RefreshCounters();
        m_LastResult = 0;
    }

    // ---- the clipmap ------------------------------------------------------------
    //
    // One way to fill the rectangle list: snap the camera to 2 * the base level's cell
    // (1 m on the ground), then walk the rings - the level `base` block, then eight
    // rectangles for each of rings 1..8, drawn at level ring + base - and clip each
    // rectangle to the field on its own grid. A
    // rectangle lost to the clip is simply not appended: the ring's square is the previous
    // ring's square plus its frame, so the parts of a frame that hang over the edge are
    // parts no other ring has either.
    //
    // `base` is the altitude bias in auto mode and the pinned level ('1'..'4') otherwise.
    // There is no second code path for pinned mode any more: pinning a base level is a
    // number in the same loop, which is why a pinned frame still has seams, rings and a
    // centre - and why the trace's level map means the same thing in both modes.
    bool TerrainPass::SetLod(u32 lod) noexcept
    {
        if (lod > TerrainDetail::kMaxAltitudeOffset) return false;

        m_AutoLod = false;
        m_PinnedLod = lod;
        m_BaseLodOffset = lod;      // in force from now on; the next frame rebuilds
        return true;
    }

    // ---- the world height field, on the CPU -------------------------------------
    //
    // The GPU samples the same bytes through t1; these functions are how the CPU answers
    // "how high is the ground here" without a device - placing a test camera, tracing a
    // position - and they answer it the way the sampler does: bilinear between texel
    // centres, clamped at the field border.
    bool TerrainPass::LoadHeightmap(const wchar_t* path) noexcept
    {
        s_HeightProblem = nullptr;

#if !defined(_MSC_VER)
        (void)path;
        s_HeightProblem = L"cooked height maps need a Windows build";
        FillBaseField();
        return false;
#else
        if ((path == nullptr) || (path[0] == L'\0'))
        {
            // Not an error worth failing a launch over: a run from a directory with no
            // cooked assets still has to draw ground, and the base field is that ground.
            s_HeightProblem = L"no cooked height map was named";
            FillBaseField();
            return false;
        }

        const HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
        {
            s_HeightProblem = L"the cooked height map could not be opened";
            FillBaseField();
            return false;
        }

        LARGE_INTEGER size{};
        HeightField::BlobHeader header{};
        const wchar_t* problem = nullptr;

        if ((GetFileSizeEx(file, &size) == FALSE) ||
            (size.QuadPart != static_cast<LONGLONG>(HeightField::kBlobBytes)))
        {
            problem = L"the cooked height map is not the size of a 2048x2048 field";
        }
        else if ((ReadFully(file, &header, static_cast<u64>(sizeof(header))) == false))
        {
            problem = L"the cooked height map ended inside its header";
        }
        else if ((header.Magic != HeightField::kMagic) || (header.Version != HeightField::kVersion) ||
                 (header.Side != HeightField::kSide) || (header.Format != HeightField::kFormatR32Float))
        {
            problem = L"the cooked height map is not a 2048x2048 R32_FLOAT field";
        }
        else if (ReadFully(file, s_Heights, HeightField::kPayloadBytes) == false)
        {
            problem = L"the cooked height map ended inside its texels";
        }

        (void)CloseHandle(file);

        if (problem != nullptr)
        {
            s_HeightProblem = problem;
            FillBaseField();
            return false;
        }

        s_HeightsFromFile = true;
        s_HeightsReady = true;
        RecomputeHeightRange();
        (void)TerrainPass::RebuildMinMaxGrid();
        return true;
#endif
    }

    const wchar_t* TerrainPass::LastHeightmapProblem() noexcept { return s_HeightProblem; }
    bool TerrainPass::HeightmapFromFile() noexcept { return s_HeightsFromFile; }
    f32 TerrainPass::HeightmapMinMetres() noexcept { return s_HeightMin; }
    f32 TerrainPass::HeightmapMaxMetres() noexcept { return s_HeightMax; }

    bool TerrainPass::RebuildMinMaxGrid() noexcept
    {
        // Only from a field that exists: an empty grid would answer 0 m everywhere and
        // cull every rectangle that is not at sea level, which is the one failure mode of
        // this whole mechanism. Not ready is the safe state.
        s_MinMaxReady = false;
        if (!s_HeightsReady) return false;

        s_MinMaxGrid.Build(s_Heights, kHeightSide);
        s_MinMaxReady = true;
        return true;
    }

    bool TerrainPass::MinMaxGridReady() noexcept { return s_MinMaxReady; }

    bool TerrainPass::QueryMinMaxHeight(f64 minX, f64 minZ, f64 maxX, f64 maxZ,
                                        f32& outMinY, f32& outMaxY) noexcept
    {
        if (!s_MinMaxReady) return false;
        if (!s_MinMaxGrid.Query(minX, minZ, maxX, maxZ, outMinY, outMaxY)) return false;

        // Conservative vertical slack for the cull box: the tiles already carry the
        // shader's bilinear/geomorph margin, but a rectangle whose box is *just* tall
        // enough is one rounding error away from being proved outside a plane it still
        // draws over - the box has to reach past the ground it describes, in both
        // directions, so "provably invisible" stays provable only when it is true.
        outMinY -= 8.0f;
        outMaxY += 8.0f;
        return true;
    }

    f32 TerrainPass::SampleHeight(f64 x, f64 z) noexcept
    {
        if (!s_HeightsReady) FillBaseField();

        // Continuous texel coordinates, clamped to [0, kSide - 1]: the same mapping the
        // shader performs (uv * kSide - 0.5) and the same border rule CLAMP addressing
        // gives the sampler there.
        const f32 maximum = static_cast<f32>(kHeightSide - 1u);
        f32 u = HeightField::TexelCoordinate(static_cast<f32>(x));
        f32 v = HeightField::TexelCoordinate(static_cast<f32>(z));
        u = (u > 0.0f) ? ((u > maximum) ? maximum : u) : 0.0f;
        v = (v > 0.0f) ? ((v > maximum) ? maximum : v) : 0.0f;

        const u32 column0 = static_cast<u32>(u);
        const u32 row0 = static_cast<u32>(v);
        const u32 column1 = ((column0 + 1u) < kHeightSide) ? (column0 + 1u) : column0;
        const u32 row1 = ((row0 + 1u) < kHeightSide) ? (row0 + 1u) : row0;
        const f32 tu = u - static_cast<f32>(column0);
        const f32 tv = v - static_cast<f32>(row0);

        const f32 h00 = s_Heights[(row0 * kHeightSide) + column0];
        const f32 h10 = s_Heights[(row0 * kHeightSide) + column1];
        const f32 h01 = s_Heights[(row1 * kHeightSide) + column0];
        const f32 h11 = s_Heights[(row1 * kHeightSide) + column1];

        const f32 low = h00 + ((h10 - h00) * tu);
        const f32 high = h01 + ((h11 - h01) * tu);
        return low + ((high - low) * tv);
    }

    bool TerrainPass::CreateHeightmapTexture(ID3D12Device* device,
                                             ID3D12CommandQueue* uploadQueue,
                                             Rhi::BindlessHeap& bindlessHeap,
                                             const wchar_t* path) noexcept
    {
#if !defined(_MSC_VER)
        (void)device; (void)uploadQueue; (void)bindlessHeap; (void)path;
        return false;
#else
        if ((device == nullptr) || (uploadQueue == nullptr) || !bindlessHeap.IsValid())
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // The software fallback is not an error path: a missing blob bakes the base field
        // into the same texture, so the draw always has a t1 to sample and never needs a
        // branch, and the trace says which of the two it got.
        (void)LoadHeightmap(path);

        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = 1;
        heap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = kHeightSide;
        desc.Height = kHeightSide;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_R32_FLOAT;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;

        // COPY_DEST on creation: it is filled once, and the upload's own barrier is what
        // moves it to a shader-read state before the first draw.
        HRESULT result = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                         D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                         IID_PPV_ARGS(&m_HeightmapTexture));
        m_LastResult = static_cast<long>(result);
        if (FAILED(result) || (m_HeightmapTexture == nullptr))
        {
            m_HeightmapTexture = nullptr;
            return false;
        }
        (void)m_HeightmapTexture->SetName(L"VectorZero World Heightmap");

        if (!UploadHeightmap(device, uploadQueue, m_HeightmapTexture, s_Heights))
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // One slot in the shared bindless heap, and the GPU handle the root table is set
        // from. Not a heap-indexed read: the same descriptor is reached through root
        // parameter [2], which both binding modes have.
        m_HeightmapSlot = bindlessHeap.CreateTextureSrv(m_HeightmapTexture, DXGI_FORMAT_R32_FLOAT, 0u, 1u);
        if (m_HeightmapSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        m_BindlessHeap = &bindlessHeap;
        m_HeightmapTable = bindlessHeap.GpuHandleFor(m_HeightmapSlot);
        return true;
#endif
    }

    bool TerrainPass::CreateAlbedoTexture(ID3D12Device* device,
                                          ID3D12CommandQueue* uploadQueue,
                                          Rhi::BindlessHeap& bindlessHeap,
                                          const wchar_t* path) noexcept
    {
#if !defined(_MSC_VER)
        (void)device; (void)uploadQueue; (void)bindlessHeap; (void)path;
        return false;
#else
        if ((device == nullptr) || (uploadQueue == nullptr) || !bindlessHeap.IsValid())
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // The load never fails: no file, a bad file, a foreign format - all of them end
        // in the neutral stub with a reason attached, which is the same state a CI run
        // cooks. What the caller gets either way is a drawable array at t2 and a flag
        // that says which of the two it is.
        (void)LoadAlbedoVtex(path);

        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = 1;
        heap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = s_AlbedoWidth;
        desc.Height = s_AlbedoHeight;
        desc.DepthOrArraySize = static_cast<UINT16>(VTex::kLayerCount);
        desc.MipLevels = static_cast<UINT16>(s_AlbedoMips);
        desc.Format = DXGI_FORMAT_BC1_UNORM_SRGB;    // the container's kFormatBc1Srgb
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;

        // COPY_DEST on creation, like the height field: filled once, and the upload's
        // own barrier is what moves it to a shader-read state before the first draw.
        HRESULT result = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                         D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                         IID_PPV_ARGS(&m_AlbedoTexture));
        m_LastResult = static_cast<long>(result);
        if (FAILED(result) || (m_AlbedoTexture == nullptr))
        {
            m_AlbedoTexture = nullptr;
            return false;
        }
        (void)m_AlbedoTexture->SetName(L"VectorZero Terrain Albedo");

        if (!UploadTextureSlices(device, uploadQueue, m_AlbedoTexture, s_AlbedoSlices,
                                 s_AlbedoSliceCount))
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // One array SRV - four slices through a single descriptor - and the GPU handle
        // root parameter [3] is set from. The same descriptor is what the direct-heap
        // pixel shader reads through its slot, so one write serves both binding modes.
        m_AlbedoSlot = bindlessHeap.CreateTextureArraySrv(m_AlbedoTexture,
                                                          DXGI_FORMAT_BC1_UNORM_SRGB,
                                                          VTex::kLayerCount, 0u, s_AlbedoMips);
        if (m_AlbedoSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        m_BindlessHeap = &bindlessHeap;
        m_AlbedoTable = bindlessHeap.GpuHandleFor(m_AlbedoSlot);
        m_HasCustomTextures = s_AlbedoHasCustom;
        return true;
#endif
    }

    const wchar_t* TerrainPass::LastAlbedoProblem() noexcept { return s_AlbedoProblem; }
    bool TerrainPass::HasCustomAlbedo() noexcept { return (s_AlbedoHasCustom != 0u); }

    bool TerrainPass::CreateNormalsTexture(ID3D12Device* device,
                                           ID3D12CommandQueue* uploadQueue,
                                           Rhi::BindlessHeap& bindlessHeap,
                                           const wchar_t* path) noexcept
    {
#if !defined(_MSC_VER)
        (void)device; (void)uploadQueue; (void)bindlessHeap; (void)path;
        return false;
#else
        if ((device == nullptr) || (uploadQueue == nullptr) || !bindlessHeap.IsValid())
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // The load never fails: no file, a bad file, a foreign format - all of them
        // end in the flat (128, 128) stub with a reason attached, the same state a
        // CI run and an empty Textures folder cook. What the caller gets either way
        // is a drawable array at t3 and a flag that says which of the two it is.
        (void)LoadNormalsVtex(path);

        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = 1;
        heap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = s_NormalsWidth;
        desc.Height = s_NormalsHeight;
        desc.DepthOrArraySize = static_cast<UINT16>(VTex::kLayerCount);
        desc.MipLevels = static_cast<UINT16>(s_NormalsMips);
        desc.Format = DXGI_FORMAT_BC5_UNORM;      // the container's kFormatBc5Unorm
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;

        // COPY_DEST on creation, like the albedo: filled once, and the upload's own
        // barrier moves it to a shader-read state before the first draw. BC5 blocks
        // travel exactly as the file packs them - zero decode, on any driver.
        HRESULT result = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                         D3D12_RESOURCE_STATE_COPY_DEST,
                                                         nullptr,
                                                         IID_PPV_ARGS(&m_NormalsTexture));
        m_LastResult = static_cast<long>(result);
        if (FAILED(result) || (m_NormalsTexture == nullptr))
        {
            m_NormalsTexture = nullptr;
            return false;
        }
        (void)m_NormalsTexture->SetName(L"VectorZero Terrain Normals");

        if (!UploadTextureSlices(device, uploadQueue, m_NormalsTexture, s_NormalsSlices,
                                 s_NormalsSliceCount))
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // One array SRV - four slices through a single descriptor - and the GPU
        // handle root parameter [4] is set from. The same descriptor is what the
        // direct-heap pixel shader reads through NormalSlot: one write, both modes,
        // with the same anisotropic x8 filter the albedo array uses (the triplanar
        // normal projection needs it for the same grazing-angle reasons).
        m_NormalsSlot = bindlessHeap.CreateTextureArraySrv(m_NormalsTexture,
                                                           DXGI_FORMAT_BC5_UNORM,
                                                           VTex::kLayerCount, 0u,
                                                           s_NormalsMips);
        if (m_NormalsSlot == Rhi::BindlessHeap::kInvalidSlot)
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        m_BindlessHeap = &bindlessHeap;
        m_NormalsTable = bindlessHeap.GpuHandleFor(m_NormalsSlot);
        m_HasCustomNormals = s_NormalsHasCustom;
        return true;
#endif
    }

    const wchar_t* TerrainPass::LastNormalsProblem() noexcept { return s_NormalsProblem; }
    bool TerrainPass::HasCustomNormals() noexcept { return (s_NormalsHasCustom != 0u); }

    void TerrainPass::AppendRect(const TerrainDetail::ClippedRect& clipped, u32 ring, u32 lod) noexcept
    {
        if (!clipped.Valid) return;
        if (m_RectCount >= kMaxRectangles) return;

        // The ramp is a property of the level, so it is computed once per rectangle here
        // rather than per vertex in the shader: two distances, both in metres of Chebyshev
        // distance from the *live camera* - 14 and 2 of the ring's own cells inside its outer
        // edge. The camera itself goes into the same block at Record() time, so a rectangle
        // can never be morphed with respect to a viewpoint other than the one it is drawn
        // from.
        const TerrainDetail::MorphRamp ramp = TerrainDetail::RampForRing(lod);

        Rect rect{};
        rect.OriginX = clipped.OriginX;
        rect.OriginZ = clipped.OriginZ;
        rect.CellSize = TerrainDetail::LodCellMetres(lod);
        rect.MorphStartMetres = ramp.Start;
        rect.MorphEndMetres = ramp.End;
        rect.QuadsX = clipped.QuadsX;
        rect.QuadsZ = clipped.QuadsZ;
        rect.VertexCount = TerrainDetail::DrawnQuads(clipped.QuadsX, clipped.QuadsZ) *
                           TerrainDetail::kVerticesPerQuad;
        rect.StitchMask = clipped.StitchMask;
        rect.Lod = lod;
        rect.Ring = ring;
        rect.CellOffsetX = clipped.FirstCellX;
        rect.CellOffsetZ = clipped.FirstCellZ;

        // The rectangle's vertical extent, for the frustum test. Asked for the XZ box
        // widened by two of the rectangle's own cells: the geomorph reaches one cell
        // out for its coarse sample, the bilinear fetch the edge, and the margin only
        // ever makes the box taller - a visible rectangle is never culled for being
        // measured too narrowly. The grid itself already carries its own margin in Y.
        // The whole field's range is the fallback - it never culls anything, so a run
        // that culls before the field is loaded draws everything instead of punching
        // a hole.
        const f32 pad = (2.0f * rect.CellSize) + TerrainDetail::kCullMarginMetres;
        const f32 maxX = rect.OriginX + (static_cast<f32>(rect.QuadsX) * rect.CellSize);
        const f32 maxZ = rect.OriginZ + (static_cast<f32>(rect.QuadsZ) * rect.CellSize);
        if (!QueryMinMaxHeight(static_cast<f64>(rect.OriginX) - pad, static_cast<f64>(rect.OriginZ) - pad,
                               static_cast<f64>(maxX) + pad, static_cast<f64>(maxZ) + pad,
                               rect.MinY, rect.MaxY))
        {
            rect.MinY = s_HeightMin;
            rect.MaxY = s_HeightMax;
        }
        // The skirt hangs below the lowest ground by SkirtDepth - Terrain.vs.hlsl's
        // drop, mirrored by TerrainDetail::SkirtDepthMetres - so the box has to reach
        // that far down as well. Otherwise a rectangle whose curtain is the only thing
        // left on screen at an edge of the frustum is culled, and its absence is a
        // black rectangle of background where the ground should be.
        rect.MinY -= TerrainDetail::SkirtDepthMetres(rect.CellSize);
        rect.Visible = true;

        m_Rects[m_RectCount] = rect;
        ++m_RectCount;
    }

    void TerrainPass::UpdateLods(const f32 cameraWorldPosition[3]) noexcept
    {
        // Kept for the trace whether or not the rings are rebuilt below: the pinned path
        // does not use a camera, but the line still has to name the camera of the frame.
        if (cameraWorldPosition != nullptr)
        {
            m_LodCamera[0] = cameraWorldPosition[0];
            m_LodCamera[1] = cameraWorldPosition[1];
            m_LodCamera[2] = cameraWorldPosition[2];
        }
        else
        {
            m_LodCamera[0] = 0.0f;
            m_LodCamera[1] = 0.0f;
            m_LodCamera[2] = 0.0f;
        }

        // ---- how high is the camera above the ground? --------------------------
        //
        // Measured from the *ground under the camera*, not from y = 0: 6 m over a 5 m hill
        // is 1 m up, and 6 m over a valley is 9 m up. The level follows the camera, not the
        // plane - and the height comes from the same baked field the vertex shader samples,
        // so "40 m above the ground" means 40 m above the ground that is drawn.
        if (cameraWorldPosition != nullptr)
        {
            m_GroundMetres = SampleHeight(static_cast<f64>(cameraWorldPosition[0]),
                                          static_cast<f64>(cameraWorldPosition[2]));
            const f32 altitude = cameraWorldPosition[1] - m_GroundMetres;
            m_AltitudeMetres = (altitude > 0.0f) ? altitude : 0.0f;   // and NaN falls here too
        }
        else
        {
            m_GroundMetres = 0.0f;
            m_AltitudeMetres = 0.0f;
        }

        // The base level: the altitude's in auto mode, the pinned one otherwise. Pinned
        // levels ignore the bias - the altitude is still measured and reported, and the
        // offset it would have chosen is simply not applied.
        m_BaseLodOffset = m_AutoLod ? TerrainDetail::LodOffsetForAltitude(m_AltitudeMetres)
                                    : m_PinnedLod;

        if (cameraWorldPosition == nullptr)
        {
            // No camera, no centre: every ring sits on the field's origin, which is what the
            // ground looks like when nothing has been decided yet. No camera also means no
            // altitude, so this is always the unbiased stack, and every ring's centre is 0 -
            // which makes every hole offset 0 and the list the plain 65-rectangle one.
            m_CentreX = 0.0f;
            m_CentreZ = 0.0f;
            for (u32 ring = 0u; ring < kLodCount; ++ring)
            {
                m_RingCentreX[ring] = 0.0f;
                m_RingCentreZ[ring] = 0.0f;
            }
            m_CameraOverBlock = false;
            m_RectCount = 0u;
            const TerrainDetail::RectCells block = TerrainDetail::BlockRect();
            AppendRect(TerrainDetail::ClipRect(block, 0u, 0u, 0.0f, 0.0f), 0u, 0u);
            for (u32 ring = 1u; ring < kLodCount; ++ring)
            {
                for (u32 index = 0u; index < TerrainDetail::kRingRectangles; ++index)
                {
                    const TerrainDetail::RectCells cells = TerrainDetail::RingRect(index, 0, 0);
                    AppendRect(TerrainDetail::ClipRect(cells, ring, ring, 0.0f, 0.0f), ring, ring);
                }
            }
            RefreshCounters();
            return;
        }

        // ---- one snapped centre per ring ----------------------------------------
        //
        // Each ring rounds the camera to its *own* 2 * cell grid: the block to 1 m, ring 1 to
        // 2 m, ring 8 to 256 m. Only X and Z take part - the ground is a height field, and the
        // camera's height is the player's, not the terrain's. This is the whole of the fix
        // for the swimming far mountains: a ring's vertices live on a lattice that the camera
        // cannot move by less than a lattice step, so between two steps every vertex is at a
        // world coordinate it already had, and the only thing that changes is the ramp, which
        // finishes before the step.
        for (u32 ring = 0u; ring < kLodCount; ++ring)
        {
            const u32 lod = ring + m_BaseLodOffset;
            m_RingCentreX[ring] = TerrainDetail::SnapRingCentre(cameraWorldPosition[0], lod);
            m_RingCentreZ[ring] = TerrainDetail::SnapRingCentre(cameraWorldPosition[2], lod);
        }

        // The block's centre is *the* centre: the trace prints it, the level and near maps
        // are anchored on it, and the snap the trace reports is the block's 2 * base cell.
        m_CentreX = m_RingCentreX[0];
        m_CentreZ = m_RingCentreZ[0];

        const f32 offsetX = cameraWorldPosition[0] - m_CentreX;
        const f32 offsetZ = cameraWorldPosition[2] - m_CentreZ;
        // The block's half-extent is a property of the *level* it is drawn at: 32 m on the
        // ground, 64 m at offset 1, 512 m at offset 3 - which is why the bias makes the
        // block cheaper and wider at the same time.
        const f32 blockHalf = TerrainDetail::RingHalfMetres(m_BaseLodOffset);
        m_CameraOverBlock = ((offsetX >= -blockHalf) && (offsetX <= blockHalf) &&
                             (offsetZ >= -blockHalf) && (offsetZ <= blockHalf));

        m_RectCount = 0u;

        // The block, then the rings around it - ring i drawn at level i + base, so the whole
        // stack shifts and adjacent rings stay exactly 2:1. Each rectangle is clipped to the
        // field around its own ring's centre, so nothing outside [-2048, +2048] is ever drawn
        // and the shader never has to clamp.
        //
        // The order is also the *submission* order: the list is appended block first and
        // rings 1..8 outward, Record() draws it front to back, and with LESS_EQUAL depth
        // and hardware early-Z the near ground fills the depth buffer first so the pixels
        // of everything behind it are rejected before Terrain.ps.hlsl runs. The tests pin
        // the order (block at index 0, rings never decreasing), because a reordering would
        // be invisible in every number except the frame time.
        const u32 base = m_BaseLodOffset;
        {
            const TerrainDetail::RectCells block = TerrainDetail::BlockRect();
            AppendRect(TerrainDetail::ClipRect(block, 0u, base, m_RingCentreX[0], m_RingCentreZ[0]),
                       0u, base);
        }

        for (u32 ring = 1u; ring < kLodCount; ++ring)
        {
            const u32 lod = ring + base;
            const f32 cell = TerrainDetail::LodCellMetres(lod);

            // The hole is the ring inside this one, so it is cut around *that* ring's snapped
            // centre. Between a parent that snaps to one of our cells and our own 2 * cell
            // grid the two centres are never more than one cell apart, so the hole is this
            // ring's 32 x 32 square moved by -1, 0 or +1 cell on each axis.
            const i32 holeX = TerrainDetail::HoleOffsetCells(m_RingCentreX[ring - 1u],
                                                             m_RingCentreX[ring], cell);
            const i32 holeZ = TerrainDetail::HoleOffsetCells(m_RingCentreZ[ring - 1u],
                                                             m_RingCentreZ[ring], cell);

            for (u32 index = 0u; index < TerrainDetail::kRingRectangles; ++index)
            {
                const TerrainDetail::RectCells cells =
                    TerrainDetail::RingRect(index, holeX, holeZ);
                AppendRect(TerrainDetail::ClipRect(cells, ring, lod, m_RingCentreX[ring],
                                                   m_RingCentreZ[ring]),
                           ring, lod);
            }
        }

        RefreshCounters();
    }

    void TerrainPass::RefreshCounters() noexcept
    {
        for (u32 lod = 0u; lod <= kMaxLod; ++lod)
        {
            m_RectsAtLod[lod] = 0u;
            m_QuadsAtLod[lod] = 0u;
        }

        u32 quads = 0u;
        u32 vertices = 0u;
        u32 triangles = 0u;
        u32 stitched = 0u;
        for (u32 index = 0u; index < m_RectCount; ++index)
        {
            const Rect& rect = m_Rects[index];
            const u32 rectQuads = rect.QuadsX * rect.QuadsZ;
            quads += rectQuads;
            vertices += rect.VertexCount;
            triangles += rectQuads * TerrainDetail::kTrianglesPerQuad;
            if (rect.Lod <= kMaxLod)
            {
                ++m_RectsAtLod[rect.Lod];
                m_QuadsAtLod[rect.Lod] += rectQuads;
            }
            for (u32 direction = 0u; direction < TerrainDetail::kStitchDirections; ++direction)
            {
                if ((rect.StitchMask & (1u << direction)) != 0u) ++stitched;
            }
        }

        m_QuadsDrawn = quads;
        m_VerticesDrawn = vertices;
        m_TrianglesDrawn = triangles;
        m_StitchedEdges = stitched;

        // The list is final, so this is where it is culled: one pass, in the same order
        // as the draws, and the counters a frame reports are the counters of the list it
        // was drawn from.
        CullRects();
    }

    void TerrainPass::SetCullFrustum(const f32 eyeWorldPosition[3], const f32 planes[24]) noexcept
    {
        if (eyeWorldPosition == nullptr) { ClearCullFrustum(); return; }
        if (planes == nullptr) { ClearCullFrustum(); return; }

        // A non-finite plane would compare false against every box and cull the entire
        // ground, which reads as "the terrain disappeared" rather than "the camera broke".
        // The frame's matrix is checked for the same reason in SceneRenderer; this is the
        // last gate before the numbers decide what to draw.
        for (u32 index = 0u; index < 24u; ++index)
        {
            if (!Math::IsFinite(planes[index])) { ClearCullFrustum(); return; }
        }
        if (!Math::IsFinite(eyeWorldPosition[0]) || !Math::IsFinite(eyeWorldPosition[1]) ||
            !Math::IsFinite(eyeWorldPosition[2]))
        {
            ClearCullFrustum();
            return;
        }

        for (u32 index = 0u; index < 3u; ++index) m_CullEye[index] = eyeWorldPosition[index];
        for (u32 index = 0u; index < 24u; ++index) m_CullPlanes[index] = planes[index];
        m_CullActive = true;

        // Re-cull the list that is already built: the caller may set the frustum after
        // UpdateLods - a test rotating the camera does exactly that - and nothing about
        // the rectangles themselves depends on the view.
        CullRects();
    }

    void TerrainPass::ClearCullFrustum() noexcept
    {
        m_CullActive = false;
        CullRects();
    }

    void TerrainPass::CullRects() noexcept
    {
        m_VisibleRects = 0u;
        m_CulledRects = 0u;
        m_VisibleTriangles = 0u;
        m_CulledTriangles = 0u;
        m_CulledFrustumRects = 0u;
        m_CulledFrustumTriangles = 0u;
        m_CulledHiZRects = 0u;
        m_CulledHiZTriangles = 0u;

        for (u32 index = 0u; index < m_RectCount; ++index)
        {
            Rect& rect = m_Rects[index];
            const u32 triangles = rect.QuadsX * rect.QuadsZ * TerrainDetail::kTrianglesPerQuad;

            bool visible = true;
            bool hiZCulled = false;
            // Ring 0 - the 32 m block the player stands on - is never asked at all.
            // Frustum or pyramid, a rectangle under the feet is drawn: the ground
            // under the player is the one disappearance nobody reads as culling, and
            // its box is the configuration (the eye inside it) a plane test is least
            // sure about. The rings around it are still cut normally - their outer
            // edges can legitimately leave the view.
            if (m_CullActive && (rect.Ring != 0u))
            {
                // The box in the *cull camera's* space: the planes are camera-relative, the
                // rectangles are absolute world metres. Exactly one subtraction per
                // rectangle, and the same 32-bit numbers the draw uses.
                const f32 boxMin[3] = { rect.OriginX - m_CullEye[0],
                                        rect.MinY - m_CullEye[1],
                                        rect.OriginZ - m_CullEye[2] };
                const f32 boxMax[3] = { rect.OriginX + (static_cast<f32>(rect.QuadsX) * rect.CellSize) - m_CullEye[0],
                                        rect.MaxY - m_CullEye[1],
                                        rect.OriginZ + (static_cast<f32>(rect.QuadsZ) * rect.CellSize) - m_CullEye[2] };
                visible = TerrainDetail::BoxInsideFrustum(m_CullPlanes, boxMin, boxMax);
            }

            // Second test, only for what the first one kept: the outer rings against the
            // previous frame's pyramid. Ring 0 and ring 1 - the block under the camera and
            // the ring around it - are never asked, so the ground the player stands on
            // cannot be cut by a stale depth.
            if (visible && m_HiZCullValid && (rect.Ring >= 2u) && HiZOccluded(rect))
            {
                visible = false;
                hiZCulled = true;
            }

            rect.Visible = visible;
            if (visible)
            {
                ++m_VisibleRects;
                m_VisibleTriangles += triangles;
            }
            else
            {
                ++m_CulledRects;
                m_CulledTriangles += triangles;
                if (hiZCulled)
                {
                    ++m_CulledHiZRects;
                    m_CulledHiZTriangles += triangles;
                }
                else
                {
                    ++m_CulledFrustumRects;
                    m_CulledFrustumTriangles += triangles;
                }
            }
        }
    }

    void TerrainPass::SetHiZCull(const f32* mipData, u32 mipWidth, u32 mipHeight, u32 rowPitchTexels,
                                 u32 baseWidth, u32 baseHeight,
                                 const f32 viewProjection[16], const f32 pyramidEye[3],
                                 const f32 testEye[3]) noexcept
    {
        // A short mip or a null pointer is a caller that could not describe the pyramid;
        // the test simply does not run rather than reading past the slot. The base extent
        // has to be the *whole* screen's, because that is the space the footprint is
        // computed in - a mip without its base cannot say where on the screen it sits.
        if ((mipData == nullptr) || (viewProjection == nullptr) ||
            (pyramidEye == nullptr) || (testEye == nullptr) ||
            (mipWidth == 0u) || (mipHeight == 0u) || (rowPitchTexels < mipWidth) ||
            (baseWidth < mipWidth) || (baseHeight < mipHeight))
        {
            ClearHiZCull();
            return;
        }

        m_HiZData = mipData;
        m_HiZWidth = mipWidth;
        m_HiZHeight = mipHeight;
        m_HiZRowPitch = rowPitchTexels;
        m_HiZBaseWidth = baseWidth;
        m_HiZBaseHeight = baseHeight;
        for (u32 index = 0u; index < 16u; ++index) m_HiZViewProjection[index] = viewProjection[index];
        for (u32 index = 0u; index < 3u; ++index)
        {
            m_HiZEye[index] = pyramidEye[index];
            m_HiZTestEye[index] = testEye[index];
        }
        m_HiZCullValid = true;
    }

    // True only when the pyramid proves the rectangle's whole box hidden. Every branch
    // that cannot prove it returns false - the draw then happens, which costs a rectangle
    // and never a hole.
    //
    // The slack is where the "previous frame" part is paid for. The pyramid and its
    // matrix describe the world as seen from m_HiZEye; the rectangles are judged for
    // m_HiZTestEye. A move of d metres can change any camera-to-surface distance by at
    // most d, so a separation that still exceeds the base slack by 2 * d after the move
    // is a separation that held - which is the margin, in metres, converted to depth at
    // this rectangle's own distance the same way Cull.hlsl converts it. Past a hard cap
    // the camera has gone somewhere the pyramid says nothing about, and the test stands
    // down entirely.
    bool TerrainPass::HiZOccluded(const Rect& rect) const noexcept
    {
        if ((m_HiZData == nullptr) || !m_HiZCullValid) return false;

        const f64 dx = static_cast<f64>(m_HiZTestEye[0]) - static_cast<f64>(m_HiZEye[0]);
        const f64 dy = static_cast<f64>(m_HiZTestEye[1]) - static_cast<f64>(m_HiZEye[1]);
        const f64 dz = static_cast<f64>(m_HiZTestEye[2]) - static_cast<f64>(m_HiZEye[2]);
        const f64 moved = std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
        constexpr f64 kMaxCameraJumpMetres = 1024.0;
        if (moved > kMaxCameraJumpMetres) return false;

        // The box in the pyramid's own space. m_HiZViewProjection is the frame's
        // camera-relative matrix (RenderCamera::ViewProjection: a rotation, eye at the
        // origin - see SceneRenderer, where the slot's matrix is captured), so the
        // rectangles' absolute world boxes have to lose the eye before they meet it,
        // exactly as CullRects moves its box into the cull planes' space. Without the
        // subtraction the footprint lands where the eye's own projection puts it -
        // a few metres on the launch beach, a kilometre on a mountain - and the test
        // reads depth from the wrong part of the pyramid: a false "hidden" is a hole
        // in the ground, which is what the black rectangle on the slope was.
        const f32 boxMin[3] = { rect.OriginX - m_HiZEye[0],
                                rect.MinY - m_HiZEye[1],
                                rect.OriginZ - m_HiZEye[2] };
        const f32 boxMax[3] = {
            rect.OriginX + (static_cast<f32>(rect.QuadsX) * rect.CellSize) - m_HiZEye[0],
            rect.MaxY - m_HiZEye[1],
            rect.OriginZ + (static_cast<f32>(rect.QuadsZ) * rect.CellSize) - m_HiZEye[2]
        };

        // Project all eight corners with the pyramid's own matrix. A corner at or behind
        // the eye plane (w <= 0) means the box straddles the camera, whose silhouette is
        // not the hull of its corners any more - keep the rectangle in that case.
        f32 minNdcX = 0.0f;
        f32 maxNdcX = 0.0f;
        f32 minNdcY = 0.0f;
        f32 maxNdcY = 0.0f;
        f32 nearestDepth = 0.0f;
        f32 nearestW = 0.0f;
        bool first = true;
        for (u32 corner = 0u; corner < 8u; ++corner)
        {
            const f32 x = ((corner & 1u) != 0u) ? boxMax[0] : boxMin[0];
            const f32 y = ((corner & 2u) != 0u) ? boxMax[1] : boxMin[1];
            const f32 z = ((corner & 4u) != 0u) ? boxMax[2] : boxMin[2];
            const f32* m = m_HiZViewProjection;
            const f32 clipX = (m[0] * x) + (m[1] * y) + (m[2] * z) + m[3];
            const f32 clipY = (m[4] * x) + (m[5] * y) + (m[6] * z) + m[7];
            const f32 clipZ = (m[8] * x) + (m[9] * y) + (m[10] * z) + m[11];
            const f32 clipW = (m[12] * x) + (m[13] * y) + (m[14] * z) + m[15];
            if (!(clipW > 0.0f)) return false;

            const f32 ndcX = clipX / clipW;
            const f32 ndcY = clipY / clipW;
            const f32 ndcZ = clipZ / clipW;
            if (first)
            {
                minNdcX = ndcX;
                maxNdcX = ndcX;
                minNdcY = ndcY;
                maxNdcY = ndcY;
                nearestDepth = ndcZ;
                nearestW = clipW;
                first = false;
            }
            else
            {
                if (ndcX < minNdcX) minNdcX = ndcX;
                if (ndcX > maxNdcX) maxNdcX = ndcX;
                if (ndcY < minNdcY) minNdcY = ndcY;
                if (ndcY > maxNdcY) maxNdcY = ndcY;
                // Depth is monotonic along every axis of a box in front of the camera,
                // so the minimum over the corners *is* the box's nearest depth.
                if (ndcZ < nearestDepth) { nearestDepth = ndcZ; nearestW = clipW; }
            }
        }
        // Straddling the near plane, or a box the depth range does not describe: keep it.
        if (!(nearestDepth > 0.0f)) return false;

        // The footprint in mip texels, NDC y mirrored because texture row 0 is the top
        // row of the screen - the same mirror Cull.hlsl learned the hard way. Clamped to
        // the mip: a footprint that runs off the screen samples the edge texels, whose
        // maximum can only be larger, never smaller.
        const f32 toMipX = static_cast<f32>(m_HiZWidth) / static_cast<f32>(m_HiZBaseWidth);
        const f32 toMipY = static_cast<f32>(m_HiZHeight) / static_cast<f32>(m_HiZBaseHeight);
        const f32 u0 = (minNdcX * 0.5f + 0.5f) * static_cast<f32>(m_HiZBaseWidth);
        const f32 u1 = (maxNdcX * 0.5f + 0.5f) * static_cast<f32>(m_HiZBaseWidth);
        const f32 v0 = (0.5f - maxNdcY * 0.5f) * static_cast<f32>(m_HiZBaseHeight);
        const f32 v1 = (0.5f - minNdcY * 0.5f) * static_cast<f32>(m_HiZBaseHeight);

        i32 lowX = static_cast<i32>(std::floor(u0 * toMipX));
        i32 highX = static_cast<i32>(std::ceil(u1 * toMipX)) - 1;
        i32 lowY = static_cast<i32>(std::floor(v0 * toMipY));
        i32 highY = static_cast<i32>(std::ceil(v1 * toMipY)) - 1;
        const i32 maxX = static_cast<i32>(m_HiZWidth) - 1;
        const i32 maxY = static_cast<i32>(m_HiZHeight) - 1;
        if (lowX < 0) lowX = 0;
        if (lowY < 0) lowY = 0;
        if (highX > maxX) highX = maxX;
        if (highY > maxY) highY = maxY;
        if (highX < lowX) highX = lowX;
        if (highY < lowY) highY = lowY;
        if (highX > maxX) highX = maxX;
        if (highY > maxY) highY = maxY;
        if ((lowX > maxX) || (lowY > maxY)) return false;

        // The farthest surface the footprint's texels saw. A slot of exact zeros is a
        // copy that never landed (a device that went away mid-frame): depth 0 means
        // "everything at the near plane", which no field ever produces, so the guard
        // sends the rectangle down the keep path instead of behind a phantom wall.
        f32 farthest = 0.0f;
        for (i32 y = lowY; y <= highY; ++y)
        {
            const f32* row = m_HiZData + (static_cast<u32>(y) * m_HiZRowPitch);
            for (i32 x = lowX; x <= highX; ++x)
            {
                const f32 value = row[x];
                if (value > farthest) farthest = value;
            }
        }
        if (!(farthest > 0.0f)) return false;

        // Slack in metres, then in depth units at this rectangle's near point:
        // d(depth)/dw = |B| / w^2, evaluated there so the slack only grows with distance.
        // B is row 2, column 3 of the view-projection - the constant column, the one a
        // pitched camera cannot fold anything into.
        const f32 depthBias = m_HiZViewProjection[11];
        const f32 slackMetres = 4.0f + (2.0f * static_cast<f32>(moved));
        const f32 depthPerMetre = std::abs(depthBias) / (nearestW * nearestW);
        f32 slack = depthPerMetre * slackMetres;
        constexpr f32 kDepthFloor = 1.0e-7f;
        if (slack < kDepthFloor) slack = kDepthFloor;

        return nearestDepth > (farthest + slack);
    }

    u32 TerrainPass::LevelAt(f32 x, f32 z) const noexcept
    {
        // The ring the point falls in, plus the base the rings were built with: with the
        // altitude at 40 m the block under the camera is ring 0 drawn at level 1, and the
        // map has to say 1 - it is the level the draw uses, not the ring's index. Pinned
        // mode is the same question with a different base, so there is one rule, not two.
        //
        // The rings are asked in order, each around its own snapped centre: the squares
        // nest even though they are no longer concentric, because ring r - 1's square *is*
        // ring r's hole. So the first square that contains the point is the ring that draws
        // it, and the answer matches the rectangle list the frame was built from.
        return TerrainDetail::LevelCovering(x, z, m_RingCentreX, m_RingCentreZ, m_BaseLodOffset) +
               m_BaseLodOffset;
    }

    void TerrainPass::WriteFrameConstants(void* destination,
                                          const f32 viewProjection[16],
                                          const f32 cameraPosition[3]) noexcept
    {
        if ((destination == nullptr) || (viewProjection == nullptr) || (cameraPosition == nullptr))
        {
            return;
        }

        auto* frame = static_cast<FrameConstants*>(destination);

        // Written field by field, like every other constant block in this tree: the
        // memory comes from a ring window that the last frame used, so any field left
        // alone would be that frame's value - the one class of "uninitialised" that a
        // debug build cannot show, because debug builds get zeroed pages and a
        // release build gets whatever the GPU finished reading.
        for (u32 index = 0; index < 16u; ++index) frame->ViewProjection[index] = viewProjection[index];

        frame->CameraPosition[0] = cameraPosition[0];
        frame->CameraPosition[1] = cameraPosition[1];
        frame->CameraPosition[2] = cameraPosition[2];
        frame->CameraPosition[3] = 1.0f;

        frame->BaseColor[0] = kBaseColor[0];
        frame->BaseColor[1] = kBaseColor[1];
        frame->BaseColor[2] = kBaseColor[2];
        frame->BaseColor[3] = 1.0f;

        frame->SunDirection[0] = kSunDirection[0];
        frame->SunDirection[1] = kSunDirection[1];
        frame->SunDirection[2] = kSunDirection[2];
        frame->SunDirection[3] = 1.0f;

        frame->SunColour[0] = kSunColour[0];
        frame->SunColour[1] = kSunColour[1];
        frame->SunColour[2] = kSunColour[2];
        frame->SunColour[3] = 1.0f;

        frame->AmbientSky[0] = kAmbientSky[0];
        frame->AmbientSky[1] = kAmbientSky[1];
        frame->AmbientSky[2] = kAmbientSky[2];
        frame->AmbientSky[3] = 1.0f;

        frame->AmbientGround[0] = kAmbientGround[0];
        frame->AmbientGround[1] = kAmbientGround[1];
        frame->AmbientGround[2] = kAmbientGround[2];
        frame->AmbientGround[3] = 1.0f;

        frame->HazeColour[0] = kHazeColour[0];
        frame->HazeColour[1] = kHazeColour[1];
        frame->HazeColour[2] = kHazeColour[2];
        frame->HazeColour[3] = kHazeDensityPerMetre;

        // Nothing else to write: the ground's shape is not a frame constant any more. It is
        // the texture bound at root parameter [2], uploaded once at load.
    }

    bool TerrainPass::Record(ID3D12GraphicsCommandList* commandList,
                             D3D12_GPU_VIRTUAL_ADDRESS frameConstantsGpu) noexcept
    {
        // Off is not a failure: the caller decides whether the frame has a terrain,
        // and a disabled pass that returned false would look like a device problem.
        if (!m_Enabled) return true;
        if (commandList == nullptr) return false;
        if (!IsValid() || (frameConstantsGpu == 0ull)) return false;

        const Rhi::PipelineState& state = m_WireframeEnabled ? m_Wireframe : m_Solid;

        // The height field's descriptor lives in the shared bindless heap, so that heap has
        // to be bound on this command list before root parameter [2] is set. Done here
        // rather than assumed: in a terrain-only frame the cube draws never run, and they
        // are what used to bind it.
        if (m_BindlessHeap != nullptr) m_BindlessHeap->Bind(commandList);

        commandList->SetPipelineState(state.Get());
        commandList->SetGraphicsRootSignature(m_RootSignature.Get());

        // The draw is a plain non-indexed triangle list: the vertex shader enumerates
        // the grid from SV_VertexID, so there is no vertex buffer to bind and no
        // index buffer to describe. The topology is set explicitly rather than
        // inherited from the mesh pass - a pass that depends on another pass' IA
        // state is a pass that breaks when the other one changes.
        commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        // A rectangle is exactly its root constants: origin, grid, cell size, stitch mask,
        // the camera its ramp is measured from and where its first cell sits in the ring's
        // grid. The CPU has already clipped it to the field, so the shader places the cells
        // it is told and nothing else.
        //
        // b1 once, then one draw per rectangle with its own sixteen root constants. The
        // frame block (matrices, camera, colour, the light, the haze) is shared by all of
        // them, so it is bound outside the loop; everything that differs between rectangles
        // is in b0. Sixty-five draws is the most a frame can have: the block and eight rings -
        // and in practice forty to sixty, because the field cuts the outer rings away.
        commandList->SetGraphicsRootConstantBufferView(1, frameConstantsGpu);

        // [2] once: the height field. One descriptor out of the shared bindless heap, and
        // the same root index in both binding modes - see RootSignature.
        commandList->SetGraphicsRootDescriptorTable(2, m_HeightmapTable);

        // [3] once: the albedo array, stub or not. The handle is valid either way (the
        // pass only reaches Record() after both SRVs were created), and a table the
        // signature declares but a draw never sets is exactly what the debug layer
        // flags - so this is bound unconditionally, next to the height field.
        commandList->SetGraphicsRootDescriptorTable(3, m_AlbedoTable);

        // [4] once: the normal map array, stub or not - bound unconditionally for
        // the same reason the albedo table is: a table the signature declares but
        // a draw never sets is what the debug layer flags.
        commandList->SetGraphicsRootDescriptorTable(4, m_NormalsTable);

        for (u32 index = 0; index < m_RectCount; ++index)
        {
            const Rect& rect = m_Rects[index];

            // Outside the frustum, or proved hidden behind nearer ground by the Hi-Z
            // test: neither the sixteen root constants nor the draw, which is the whole
            // saving. The list itself keeps every rectangle, because the trace and the
            // tests read the list and the frame reads the flags. The list order is the
            // clipmap's own - the block first, rings outward - so this loop submits near
            // to far without sorting anything.
            if (!rect.Visible) continue;

            DrawConstants draw{};
            draw.QuadsX = rect.QuadsX;
            draw.QuadsZ = rect.QuadsZ;
            draw.VertexCount = rect.VertexCount;
            draw.FillMode = m_WireframeEnabled ? 1u : 0u;
            draw.CellSize = rect.CellSize;
            draw.OriginX = rect.OriginX;
            draw.OriginZ = rect.OriginZ;
            draw.StitchMask = rect.StitchMask;
            // The camera this frame's rectangles were built from, not the ring's snapped
            // centre: the ramp has to follow the player at frame rate. A centre that stands
            // still for a whole 2 * cell and then jumps would give a ramp that stands still
            // and then jumps, which is exactly the pop the morph exists to remove.
            draw.CameraWorldX = m_LodCamera[0];
            draw.CameraWorldZ = m_LodCamera[2];
            draw.MorphStartMetres = rect.MorphStartMetres;
            draw.MorphEndMetres = rect.MorphEndMetres;
            draw.CellOffsetX = rect.CellOffsetX;
            draw.CellOffsetZ = rect.CellOffsetZ;
            // The albedo words: the heap slot the pixel shader indexes (direct-heap
            // mode) and the flag that decides grade-or-texture. Uniform across every
            // rectangle of the frame - the file does not change mid-frame - but they
            // ride b0 because b0 is where per-draw values live and these cost two words.
            draw.AlbedoSlot = m_AlbedoSlot;
            draw.HasCustomTextures = m_HasCustomTextures;
            // The normal words, for the same reason: b0 is where per-draw values
            // live, these cost two more of them, and the file cannot change
            // mid-frame either.
            draw.NormalSlot = m_NormalsSlot;
            draw.HasCustomNormals = m_HasCustomNormals;

            commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);
            commandList->DrawInstanced(draw.VertexCount, 1u, 0u, 0u);
        }

        // ---- the scale references ('B') --------------------------------------------
        //
        // The same root signature, the same b1, the same t1: only the pipeline state and
        // the sixteen DWORDs change meaning. One draw per landmark - a tree is two boxes
        // (trunk and crown) in one 72-vertex draw, a block is one 36-vertex box - because
        // the field yields up to 64 of them (60 with the current ground) and a buffer
        // would be more machinery than the thing it draws.
        if (m_LandmarksEnabled && (m_LandmarkCount > 0u))
        {
            commandList->SetPipelineState(m_LandmarkPipeline.Get());
            for (u32 index = 0u; index < m_LandmarkCount; ++index)
            {
                const Landmark& landmark = m_Landmarks[index];

                LandmarkConstants box{};
                box.CentreX = landmark.X;
                box.CentreZ = landmark.Z;
                box.GroundY = landmark.GroundY;
                box.TrunkHeight = landmark.TrunkHeight;
                box.CrownRadius = landmark.CrownRadius;
                box.CrownHeight = landmark.CrownHeight;
                box.BlockSide = landmark.BlockSide;
                box.Kind = landmark.Kind;
                box.VertexCount = (landmark.Kind == 0u) ? 72u : 36u;
                box.FillMode = m_WireframeEnabled ? 1u : 0u;
                box.Index = index;

                commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &box, 0);
                commandList->DrawInstanced(box.VertexCount, 1u, 0u, 0u);
            }
        }
        return true;
    }

    // ---- the scale references ---------------------------------------------------
    //
    // A 16 x 16 lattice over the field, jittered by a hash of the cell so the references
    // do not read as a grid, walked in row-major order. Every site that is on land above
    // 2 m and on ground with a gradient under 0.34 (about 19 degrees) is kept - up to 64
    // of the 256, 60 with the current field, since the warped ridges above 55 m steepened
    // a few of the high sites - and the capacity is the size of the caller's array, not a
    // target to thin down to, so there is no subset to disagree about. Trunk heights run 12..18 m in whole
    // metres, crowns are 4 m across, and every fourth accepted reference is a 4 m block
    // instead of a tree - so a picture with 'B' held on has both a vertical and a square
    // reference at a known size in it.
    f32 TerrainPass::SlopeAt(f32 x, f32 z) noexcept
    {
        const f64 step = 1.0;
        const f32 left = SampleHeight(static_cast<f64>(x) - step, static_cast<f64>(z));
        const f32 right = SampleHeight(static_cast<f64>(x) + step, static_cast<f64>(z));
        const f32 back = SampleHeight(static_cast<f64>(x), static_cast<f64>(z) - step);
        const f32 front = SampleHeight(static_cast<f64>(x), static_cast<f64>(z) + step);

        const f32 gx = (right - left) * 0.5f;
        const f32 gz = (front - back) * 0.5f;
        const f32 gx2 = gx * gx;
        const f32 gz2 = gz * gz;
        const f32 sum = gx2 + gz2;
        // sqrt without <cmath>: Newton from the larger term, three steps is exact enough
        // for a 0..1 threshold and keeps this file free of a runtime library call.
        if (sum <= 0.0f) return 0.0f;
        f32 root = (gx2 > gz2) ? gx2 : gz2;
        if (root <= 0.0f) return 0.0f;
        root = 0.5f * (root + (sum / root));
        root = 0.5f * (root + (sum / root));
        root = 0.5f * (root + (sum / root));
        return root;
    }

    u32 TerrainPass::CollectLandmarks(Landmark* out, u32 capacity) noexcept
    {
        if ((out == nullptr) || (capacity == 0u)) return 0u;

        constexpr u32 kLattice = 16u;
        const f32 spacing = kTerrainMetres / static_cast<f32>(kLattice);

        u32 count = 0u;
        for (u32 row = 0u; (row < kLattice) && (count < capacity); ++row)
        {
            for (u32 column = 0u; (column < kLattice) && (count < capacity); ++column)
            {
                // The jitter is a hash of the cell index, not a random number: the same
                // lattice comes out of every run and of the test, which is what lets
                // --terrain-lod-test prove where the references stand.
                u32 hash = ((row * 0x9E3779B1u) ^ (column * 0x85EBCA77u)) + 0x27D4EB2Fu;
                hash ^= hash >> 15;
                hash *= 0x2545F491u;
                hash ^= hash >> 13;

                const f32 jitterX = (static_cast<f32>(hash & 0xFFu) * (1.0f / 255.0f)) - 0.5f;
                const f32 jitterZ =
                    (static_cast<f32>((hash >> 8) & 0xFFu) * (1.0f / 255.0f)) - 0.5f;

                const f32 x = (-kHalfExtent) + ((static_cast<f32>(column) + 0.5f) * spacing) +
                              (jitterX * spacing * 0.5f);
                const f32 z = (-kHalfExtent) + ((static_cast<f32>(row) + 0.5f) * spacing) +
                              (jitterZ * spacing * 0.5f);

                if ((x <= -kHalfExtent) || (x >= kHalfExtent) ||
                    (z <= -kHalfExtent) || (z >= kHalfExtent))
                {
                    continue;
                }

                const f32 ground = SampleHeight(static_cast<f64>(x), static_cast<f64>(z));
                if (!(ground > kLandmarkMinGroundMetres)) continue;      // sea, shelf, lagoon
                if (SlopeAt(x, z) > kLandmarkMaxSlope) continue;         // a cliff, not a site

                Landmark landmark{};
                landmark.X = x;
                landmark.Z = z;
                landmark.GroundY = ground;
                landmark.Kind = (((hash >> 16) % 4u) == 0u) ? 1u : 0u;
                if (landmark.Kind == 0u)
                {
                    // 12, 13, ... 18 m: a whole number of metres per tree, so a row of them
                    // reads as "about this tall" against the terrain behind it.
                    const f32 metres = static_cast<f32>((hash >> 20) % 7u);
                    landmark.TrunkHeight = kLandmarkMinTrunkMetres + metres;
                    landmark.CrownRadius = kLandmarkCrownMetres * 0.5f;
                    landmark.CrownHeight = kLandmarkCrownMetres;
                    landmark.BlockSide = 0.35f;                          // the trunk's half-width
                }
                else
                {
                    landmark.TrunkHeight = kLandmarkBlockMetres;
                    landmark.CrownRadius = 0.0f;
                    landmark.CrownHeight = 0.0f;
                    landmark.BlockSide = kLandmarkBlockMetres * 0.5f;
                }

                out[count] = landmark;
                ++count;
            }
        }
        return count;
    }
}
