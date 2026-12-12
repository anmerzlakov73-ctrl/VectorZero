#include "03_Renderer/TerrainPass.h"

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
        // the base field when there is no blob), the upload sends exactly these bytes to
        // the GPU, and SampleHeight() reads them back with the same bilinear, clamped
        // filter the shader's sampler applies. There is no second copy of the ground
        // anywhere in the process, which is what keeps "the camera 2 m above the surface"
        // and "the surface the vertex shader draws" the same surface.
        //
        // File-scope rather than a member because SampleHeight is static: the grid belongs
        // to the process, not to one pass, and --terrain-lod-test builds three passes on
        // the stack - a 1 MiB member would be a 1 MiB stack frame per pass.
        // -----------------------------------------------------------------------
        constexpr u32 kHeightSide = HeightField::kSide;
        constexpr u32 kHeightTexels = kHeightSide * kHeightSide;

        f32 s_Heights[kHeightTexels] = {};
        bool s_HeightsReady = false;            // the buffer holds *something* valid
        bool s_HeightsFromFile = false;         // ... namely the cooked blob, not the base field
        f32 s_HeightMin = 0.0f;
        f32 s_HeightMax = 0.0f;
        const wchar_t* s_HeightProblem = nullptr;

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

        // The base field, sampled onto the grid in the header's orientation: row 0 at
        // z = -128, x fastest. Same loop, same numbers as the cooker's fallback, so a
        // runtime with no cooked assets draws the ground a cooked run would have drawn.
        void FillBaseField() noexcept
        {
            for (u32 row = 0u; row < kHeightSide; ++row)
            {
                const f32 z = -HeightField::kHalfMetres +
                              ((static_cast<f32>(row) + 0.5f) * HeightField::kTexelMetres);
                for (u32 column = 0u; column < kHeightSide; ++column)
                {
                    const f32 x = -HeightField::kHalfMetres +
                                  ((static_cast<f32>(column) + 0.5f) * HeightField::kTexelMetres);
                    s_Heights[(row * kHeightSide) + column] = HeightField::BaseMetres(x, z);
                }
            }

            s_HeightsFromFile = false;
            s_HeightsReady = true;
            RecomputeHeightRange();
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

            // 512 x 512 R32_FLOAT with a 256-byte-aligned row pitch comes back as exactly
            // one row of the cooked file, so the payload is one memcpy and the same bytes
            // the CPU samples are the bytes the GPU sees.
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
    }

    bool TerrainPass::Initialize(ID3D12Device* device,
                                 const ShaderCache& shaders,
                                 Rhi::RootSignature::BindingMode mode,
                                 DXGI_FORMAT renderTargetFormat,
                                 DXGI_FORMAT depthStencilFormat,
                                 Rhi::BindlessHeap& bindlessHeap,
                                 ID3D12CommandQueue* uploadQueue,
                                 const wchar_t* heightmapPath,
                                 const wchar_t* debugName) noexcept
    {
        Shutdown();
        m_LastResult = 0;

        if (device == nullptr) return false;

        const void* vertexShader = shaders.Bytecode(ShaderCache::Id::TerrainVS);
        const u32 vertexShaderSize = shaders.Size(ShaderCache::Id::TerrainVS);
        const void* pixelShader = shaders.Bytecode(ShaderCache::Id::TerrainPS);
        const u32 pixelShaderSize = shaders.Size(ShaderCache::Id::TerrainPS);
        if ((vertexShader == nullptr) || (vertexShaderSize == 0) ||
            (pixelShader == nullptr) || (pixelShaderSize == 0))
        {
            m_LastResult = static_cast<long>(E_FAIL);
            return false;
        }

        // ---- root signature ---------------------------------------------------
        //
        // The same two-parameter shape the mesh pass uses (b0 root constants, b1 root
        // CBV) plus one parameter of its own: [2], a single-descriptor SRV table at t1
        // and its static linear CLAMP sampler at s0 - the world height field. It is
        // [2] in both binding modes, so a draw binds it at the same index whichever mode
        // the process runs in. The unbounded t0 table the other passes get is deliberately
        // absent here: an unbounded range from t0 claims the rest of space 0 and would
        // overlap this t1 range (the PSO then fails with E_INVALIDARG), and this shader
        // reads nothing at t0.
        if (!m_RootSignature.InitializeWithHeightmap(device, mode, kRootConstantCount, true, debugName))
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

        return true;
    }

    void TerrainPass::Shutdown() noexcept
    {
        m_Wireframe.Shutdown();
        m_Solid.Shutdown();
        m_RootSignature.Shutdown();

        if (m_HeightmapTexture != nullptr)
        {
            m_HeightmapTexture->Release();
            m_HeightmapTexture = nullptr;
        }
        if (m_BindlessHeap != nullptr)
        {
            m_BindlessHeap->Release(m_HeightmapSlot);
            m_BindlessHeap = nullptr;
        }
        m_HeightmapSlot = 0u;
        m_HeightmapTable = D3D12_GPU_DESCRIPTOR_HANDLE{};
        m_WireframeEnabled = false;
        m_Enabled = true;
        m_AutoLod = true;
        m_PinnedLod = 0u;
        m_RectCount = 0u;
        m_CentreX = 0.0f;
        m_CentreZ = 0.0f;
        m_CameraOverBlock = false;
        RefreshCounters();
        m_LastResult = 0;
    }

    // ---- the clipmap ------------------------------------------------------------
    //
    // Two ways to fill the rectangle list, and nothing else in the pass:
    //
    //   1. auto (the default): snap the camera to the 16 m grid, then walk the rings -
    //      the LOD 0 block, then eight rectangles for each of rings 1..3 - and clip each
    //      rectangle to the field. A rectangle lost to the clip is simply not appended:
    //      the ring's square is the previous ring's square plus its frame, so the parts
    //      of a frame that hang over the edge are parts no other ring has either;
    //   2. pinned ('1'..'4'): one rectangle over the whole field at one level, which is
    //      what the four grids look like in isolation and what the CI measures.
    //
    // The seam bits are decided per rectangle by the ring it belongs to (see RingRect),
    // and then cleared by the clip where the edge it names is the field border rather
    // than another ring's edge. There is no neighbour search left anywhere: the ring
    // structure *is* the neighbour information.
    bool TerrainPass::SetLod(u32 lod) noexcept
    {
        if (lod >= kLodCount) return false;

        m_AutoLod = false;
        m_PinnedLod = lod;
        ApplyPinnedLevel();
        return true;
    }

    void TerrainPass::ApplyPinnedLevel() noexcept
    {
        m_RectCount = 0u;

        const f32 cell = TerrainDetail::LodCellMetres(m_PinnedLod);
        const u32 quads = TerrainDetail::UniformQuadsPerSide(m_PinnedLod);

        Rect rect{};
        rect.OriginX = -kHalfExtent;
        rect.OriginZ = -kHalfExtent;
        rect.CellSize = cell;
        rect.QuadsX = quads;
        rect.QuadsZ = quads;
        rect.VertexCount = quads * quads * TerrainDetail::kVerticesPerQuad;
        // A uniform grid has no seam inside it and nothing outside it: every edge of the
        // one rectangle is the edge of the ground.
        rect.StitchMask = 0u;
        rect.Lod = m_PinnedLod;
        m_Rects[0] = rect;
        m_RectCount = 1u;

        // Pinned mode has no rings, so the centre it reports is the field's, and the
        // camera is inside the block whenever it is on the ground at all.
        m_CentreX = 0.0f;
        m_CentreZ = 0.0f;
        m_CameraOverBlock = true;
        RefreshCounters();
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
            problem = L"the cooked height map is not the size of a 512x512 field";
        }
        else if ((ReadFully(file, &header, static_cast<u64>(sizeof(header))) == false))
        {
            problem = L"the cooked height map ended inside its header";
        }
        else if ((header.Magic != HeightField::kMagic) || (header.Version != HeightField::kVersion) ||
                 (header.Side != HeightField::kSide) || (header.Format != HeightField::kFormatR32Float))
        {
            problem = L"the cooked height map is not a 512x512 R32_FLOAT field";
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
        return true;
#endif
    }

    const wchar_t* TerrainPass::LastHeightmapProblem() noexcept { return s_HeightProblem; }
    bool TerrainPass::HeightmapFromFile() noexcept { return s_HeightsFromFile; }
    f32 TerrainPass::HeightmapMinMetres() noexcept { return s_HeightMin; }
    f32 TerrainPass::HeightmapMaxMetres() noexcept { return s_HeightMax; }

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

    void TerrainPass::AppendRect(const TerrainDetail::ClippedRect& clipped, u32 lod) noexcept
    {
        if (!clipped.Valid) return;
        if (m_RectCount >= kMaxRectangles) return;

        Rect rect{};
        rect.OriginX = clipped.OriginX;
        rect.OriginZ = clipped.OriginZ;
        rect.CellSize = TerrainDetail::LodCellMetres(lod);
        rect.QuadsX = clipped.QuadsX;
        rect.QuadsZ = clipped.QuadsZ;
        rect.VertexCount = clipped.QuadsX * clipped.QuadsZ * TerrainDetail::kVerticesPerQuad;
        rect.StitchMask = clipped.StitchMask;
        rect.Lod = lod;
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

        // Pinned levels ('1'..'4', and the whole CI sweep through them) are an explicit
        // statement about the whole field, so they ignore the bias - the altitude is still
        // reported, and the offset it would have chosen is simply not applied.
        m_BaseLodOffset = m_AutoLod ? TerrainDetail::LodOffsetForAltitude(m_AltitudeMetres) : 0u;

        if (!m_AutoLod)
        {
            // Pinned: one uniform grid over the field, no rings.
            ApplyPinnedLevel();
            return;
        }

        if (cameraWorldPosition == nullptr)
        {
            // No camera, no centre: the block under the origin is the honest default - it
            // is what the ground looks like when nothing has been decided yet. No camera
            // also means no altitude, so this is always the unbiased stack.
            m_CentreX = 0.0f;
            m_CentreZ = 0.0f;
            m_CameraOverBlock = false;
            m_RectCount = 0u;
            AppendRect(TerrainDetail::ClipRect(TerrainDetail::BlockRect(), 0u, 0u, 0.0f, 0.0f), 0u);
            for (u32 ring = 1u; ring < kLodCount; ++ring)
            {
                for (u32 index = 0u; index < TerrainDetail::kRingRectangles; ++index)
                {
                    AppendRect(TerrainDetail::ClipRect(TerrainDetail::RingRect(index), ring, ring,
                                                       0.0f, 0.0f),
                               ring);
                }
            }
            RefreshCounters();
            return;
        }

        // The centre: the camera snapped to the 16 m grid. Only X and Z take part - the
        // ground is a height field, and the camera's height is the player's, not the
        // terrain's. The 16 m grid is the coarsest cell, and a multiple of every finer
        // one, so all four rings keep their vertices on shared lines; it is also why the
        // block under the player only ever moves in 16 m steps while the camera walks
        // freely, which is the whole "the ground does not swim" property.
        m_CentreX = TerrainDetail::SnapCentre(cameraWorldPosition[0]);
        m_CentreZ = TerrainDetail::SnapCentre(cameraWorldPosition[2]);

        const f32 offsetX = cameraWorldPosition[0] - m_CentreX;
        const f32 offsetZ = cameraWorldPosition[2] - m_CentreZ;
        // The block's half-extent is a property of the *level* it is drawn at: 32 m on the
        // ground, 64 m at offset 1, 512 m at offset 3 - which is why the bias makes the
        // block cheaper and wider at the same time.
        const f32 blockHalf = TerrainDetail::RingHalfMetres(m_BaseLodOffset);
        m_CameraOverBlock = ((offsetX >= -blockHalf) && (offsetX <= blockHalf) &&
                             (offsetZ >= -blockHalf) && (offsetZ <= blockHalf));

        m_RectCount = 0u;

        // The block, then the rings around it - ring i drawn at level i + offset, so the
        // whole stack shifts and adjacent rings stay exactly 2:1. Each rectangle is clipped
        // to the field before it is kept, so nothing outside [-128, +128] is ever drawn and
        // the shader never has to clamp; at high offsets that is what removes the outer
        // rings entirely (their squares start beyond the field).
        const u32 base = m_BaseLodOffset;
        AppendRect(TerrainDetail::ClipRect(TerrainDetail::BlockRect(), 0u, base, m_CentreX, m_CentreZ),
                   base);
        for (u32 ring = 1u; ring < kLodCount; ++ring)
        {
            const u32 lod = ring + base;
            for (u32 index = 0u; index < TerrainDetail::kRingRectangles; ++index)
            {
                AppendRect(TerrainDetail::ClipRect(TerrainDetail::RingRect(index), ring, lod,
                                                   m_CentreX, m_CentreZ),
                           lod);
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
    }

    u32 TerrainPass::LevelAt(f32 x, f32 z) const noexcept
    {
        // Pinned first, and it is not a convenience: ApplyPinnedLevel parks the centre at the
        // origin because there are no rings to place, so the ring rule would answer 0 for the
        // middle of the field at every pinned level - a level nothing is drawn at. The map the
        // trace prints and the level the draw uses have to be the same question.
        if (!m_AutoLod) return m_PinnedLod;
        // The ring the point falls, plus the bias the rings were built with: with the
        // altitude at 40 m the block under the camera is ring 0 drawn at level 1, and the
        // map has to say 1 - it is the level the draw uses, not the ring's index.
        return TerrainDetail::LevelCovering(x, z, m_CentreX, m_CentreZ, m_BaseLodOffset) +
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

        // A rectangle is exactly its root constants: origin, grid, cell size and stitch
        // mask. The CPU has already clipped it to the field, so the shader places the
        // cells it is told and nothing else.
        //
        // b1 once, then one draw per rectangle with its own eight root constants. The
        // frame block (matrices, camera, colour, wave) is shared by all of them, so it is
        // bound outside the loop; everything that differs between rectangles is in b0.
        // Twenty-five draws is the most a frame can have: the block and three rings.
        commandList->SetGraphicsRootConstantBufferView(1, frameConstantsGpu);

        // [2] once: the height field. One descriptor out of the shared bindless heap, and
        // the same root index in both binding modes - see RootSignature.
        commandList->SetGraphicsRootDescriptorTable(2, m_HeightmapTable);

        for (u32 index = 0; index < m_RectCount; ++index)
        {
            const Rect& rect = m_Rects[index];

            DrawConstants draw{};
            draw.QuadsX = rect.QuadsX;
            draw.QuadsZ = rect.QuadsZ;
            draw.VertexCount = rect.VertexCount;
            draw.FillMode = m_WireframeEnabled ? 1u : 0u;
            draw.CellSize = rect.CellSize;
            draw.OriginX = rect.OriginX;
            draw.OriginZ = rect.OriginZ;
            draw.StitchMask = rect.StitchMask;

            commandList->SetGraphicsRoot32BitConstants(0, kRootConstantCount, &draw, 0);
            commandList->DrawInstanced(draw.VertexCount, 1u, 0u, 0u);
        }
        return true;
    }
}
