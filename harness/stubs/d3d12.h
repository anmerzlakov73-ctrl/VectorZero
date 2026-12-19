// Minimal d3d12.h stand-in for the Linux measurement harness. It declares only the
// types and members that TerrainPass.h/.cpp and the 02_RHI headers reference, so the
// CPU-only parts of TerrainPass (clipmap list, frustum/Hi-Z culling, height field)
// compile and run without the Windows SDK. Never used by the product build.
#pragma once

#include <cstdint>

using UINT = std::uint32_t;
using UINT64 = std::uint64_t;
using UINT32 = std::uint32_t;
using UINT16 = std::uint16_t;
using UINT8 = std::uint8_t;
using INT = int;
using BOOL = int;
using FLOAT = float;
using SIZE_T = std::size_t;
using HRESULT = long;
using DWORD = unsigned long;
using HANDLE = void*;

#define FALSE 0
#define TRUE 1
#define SUCCEEDED(hr) ((hr) >= 0)
#define FAILED(hr) ((hr) < 0)
constexpr HRESULT E_FAIL = static_cast<HRESULT>(0x80004005L);
constexpr HRESULT E_INVALIDARG = static_cast<HRESULT>(0x80070057L);
constexpr HRESULT S_OK = 0;

enum DXGI_FORMAT
{
    DXGI_FORMAT_UNKNOWN = 0,
    DXGI_FORMAT_R32_FLOAT = 41,
    DXGI_FORMAT_D32_FLOAT = 40,
    DXGI_FORMAT_R8G8B8A8_UNORM = 28,
};

enum D3D12_COMPARISON_FUNC
{
    D3D12_COMPARISON_FUNC_UNKNOWN = 0,
    D3D12_COMPARISON_FUNC_LESS = 1,
    D3D12_COMPARISON_FUNC_EQUAL = 2,
    D3D12_COMPARISON_FUNC_LESS_EQUAL = 3,
    D3D12_COMPARISON_FUNC_GREATER = 4,
    D3D12_COMPARISON_FUNC_NOT_EQUAL = 5,
    D3D12_COMPARISON_FUNC_GREATER_EQUAL = 6,
    D3D12_COMPARISON_FUNC_ALWAYS = 7,
};

enum D3D12_CULL_MODE
{
    D3D12_CULL_MODE_NONE = 1,
    D3D12_CULL_MODE_FRONT = 2,
    D3D12_CULL_MODE_BACK = 3,
};

enum D3D12_FILL_MODE
{
    D3D12_FILL_MODE_WIREFRAME = 2,
    D3D12_FILL_MODE_SOLID = 3,
};

enum D3D12_PRIMITIVE_TOPOLOGY_TYPE
{
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNKNOWN = 0,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE = 3,
};

enum D3D_PRIMITIVE_TOPOLOGY
{
    D3D_PRIMITIVE_TOPOLOGY_UNDEFINED = 0,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST = 4,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP = 5,
};

enum D3D12_BLEND
{
    D3D12_BLEND_ZERO = 1,
    D3D12_BLEND_ONE = 2,
};

enum D3D12_BLEND_OP
{
    D3D12_BLEND_OP_ADD = 1,
};

enum D3D12_LOGIC_OP
{
    D3D12_LOGIC_OP_NOOP = 13,
};

enum D3D12_STENCIL_OP
{
    D3D12_STENCIL_OP_KEEP = 1,
};

enum D3D12_INPUT_CLASSIFICATION
{
    D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA = 0,
};

enum D3D12_DESCRIPTOR_RANGE_TYPE
{
    D3D12_DESCRIPTOR_RANGE_TYPE_SRV = 0,
    D3D12_DESCRIPTOR_RANGE_TYPE_UAV = 1,
    D3D12_DESCRIPTOR_RANGE_TYPE_CBV = 2,
    D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER = 3,
};

enum D3D12_ROOT_PARAMETER_TYPE
{
    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE = 0,
    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS = 1,
    D3D12_ROOT_PARAMETER_TYPE_CBV = 2,
    D3D12_ROOT_PARAMETER_TYPE_SRV = 3,
    D3D12_ROOT_PARAMETER_TYPE_UAV = 4,
};

enum D3D12_ROOT_SIGNATURE_FLAGS
{
    D3D12_ROOT_SIGNATURE_FLAG_NONE = 0,
    D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT = 0x1,
    D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS = 0x8,
    D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS = 0x10,
    D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS = 0x20,
    D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS = 0x40,
    D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS = 0x80,
    D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED = 0x100,
    D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED = 0x200,
};

enum D3D12_DESCRIPTOR_RANGE_FLAGS
{
    D3D12_DESCRIPTOR_RANGE_FLAG_NONE = 0,
    D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE = 0x1,
    D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE = 0x2,
};

enum D3D12_COMMAND_LIST_TYPE
{
    D3D12_COMMAND_LIST_TYPE_DIRECT = 0,
    D3D12_COMMAND_LIST_TYPE_COMPUTE = 1,
    D3D12_COMMAND_LIST_TYPE_COPY = 2,
};

enum D3D12_HEAP_TYPE
{
    D3D12_HEAP_TYPE_DEFAULT = 1,
    D3D12_HEAP_TYPE_UPLOAD = 2,
    D3D12_HEAP_TYPE_READBACK = 3,
};

enum D3D12_HEAP_FLAGS
{
    D3D12_HEAP_FLAG_NONE = 0,
};

enum D3D12_RESOURCE_FLAGS
{
    D3D12_RESOURCE_FLAG_NONE = 0,
};

enum D3D12_RESOURCE_DIMENSION
{
    D3D12_RESOURCE_DIMENSION_UNKNOWN = 0,
    D3D12_RESOURCE_DIMENSION_BUFFER = 1,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D = 2,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D = 3,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D = 4,
};

enum D3D12_TEXTURE_LAYOUT
{
    D3D12_TEXTURE_LAYOUT_UNKNOWN = 0,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR = 1,
};

enum D3D12_RESOURCE_STATES
{
    D3D12_RESOURCE_STATE_COMMON = 0,
    D3D12_RESOURCE_STATE_GENERIC_READ = 0x1,
    D3D12_RESOURCE_STATE_RENDER_TARGET = 0x4,
    D3D12_RESOURCE_STATE_DEPTH_WRITE = 0x10,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE = 0x80,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE = 0x40,
    D3D12_RESOURCE_STATE_COPY_DEST = 0x400,
    D3D12_RESOURCE_STATE_COPY_SOURCE = 0x800,
};

enum D3D12_RESOURCE_BARRIER_TYPE
{
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION = 0,
    D3D12_RESOURCE_BARRIER_TYPE_UAV = 1,
    D3D12_RESOURCE_BARRIER_TYPE_ALIASING = 2,
};

constexpr UINT D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES = 0xFFFFFFFFu;

enum D3D12_FENCE_FLAGS
{
    D3D12_FENCE_FLAG_NONE = 0,
};

enum D3D12_DESCRIPTOR_HEAP_TYPE
{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV = 0,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER = 1,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV = 2,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV = 3,
};

enum D3D12_DESCRIPTOR_HEAP_FLAGS
{
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE = 0,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE = 0x1,
};

enum D3D12_TEXTURE_COPY_TYPE
{
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT = 0,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX = 1,
};

enum D3D12_COMMAND_QUEUE_FLAGS
{
    D3D12_COMMAND_QUEUE_FLAG_NONE = 0,
};

struct D3D12_CPU_DESCRIPTOR_HANDLE
{
    SIZE_T ptr;
};

struct D3D12_GPU_DESCRIPTOR_HANDLE
{
    UINT64 ptr;
};

using D3D12_GPU_VIRTUAL_ADDRESS = UINT64;

struct D3D12_RANGE
{
    SIZE_T Begin;
    SIZE_T End;
};

struct D3D12_HEAP_PROPERTIES
{
    D3D12_HEAP_TYPE Type;
    UINT CPUPageProperty;
    UINT MemoryPoolPreference;
    UINT CreationNodeMask;
    UINT VisibleNodeMask;
};

struct D3D12_HEAP_DESC
{
    UINT64 SizeInBytes;
    D3D12_HEAP_PROPERTIES Properties;
    UINT64 Alignment;
    UINT Flags;
};

struct D3D12_RESOURCE_DESC
{
    D3D12_RESOURCE_DIMENSION Dimension;
    UINT64 Alignment;
    UINT64 Width;
    UINT Height;
    UINT16 DepthOrArraySize;
    UINT16 MipLevels;
    DXGI_FORMAT Format;
    UINT SampleDescCount;
    UINT SampleDescQuality;
    D3D12_TEXTURE_LAYOUT Layout;
    D3D12_RESOURCE_FLAGS Flags;
};

struct D3D12_PLACED_SUBRESOURCE_FOOTPRINT
{
    UINT Offset;
    UINT RowPitch;
    UINT SlicePitch;
    UINT32 NumRows;
    UINT64 RowSizeInBytes;
};

struct D3D12_TEXTURE_COPY_LOCATION
{
    void* pResource;
    D3D12_TEXTURE_COPY_TYPE Type;
    union
    {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT PlacedFootprint;
        UINT SubresourceIndex;
    };
};

struct D3D12_RESOURCE_BARRIER
{
    D3D12_RESOURCE_BARRIER_TYPE Type;
    UINT Flags;
    union
    {
        struct
        {
            void* pResource;
            UINT Subresource;
            D3D12_RESOURCE_STATES StateBefore;
            D3D12_RESOURCE_STATES StateAfter;
        } Transition;
    };
};

struct D3D12_SHADER_RESOURCE_VIEW_DESC
{
    DXGI_FORMAT Format;
    UINT ViewDimension;
    UINT Shader4ComponentMapping;
    union
    {
        UINT BufferNumElements;
        struct
        {
            UINT Width;
            UINT Height;
            UINT MostDetailedMip;
            UINT MipLevels;
        } Texture2D;
    };
};

struct D3D12_RASTERIZER_DESC
{
    D3D12_FILL_MODE FillMode;
    D3D12_CULL_MODE CullMode;
    BOOL FrontCounterClockwise;
    INT DepthBias;
    FLOAT DepthBiasClamp;
    FLOAT SlopeScaledDepthBias;
    BOOL DepthClipEnable;
    BOOL MultisampleEnable;
    BOOL AntialiasedLineEnable;
    UINT ForcedSampleCount;
    BOOL ConservativeRaster;
};

struct D3D12_DEPTH_STENCILOP_DESC
{
    D3D12_STENCIL_OP StencilFailOp;
    D3D12_STENCIL_OP StencilDepthFailOp;
    D3D12_STENCIL_OP StencilPassOp;
    D3D12_COMPARISON_FUNC StencilFunc;
};

struct D3D12_DEPTH_STENCIL_DESC
{
    BOOL DepthEnable;
    D3D12_COMPARISON_FUNC DepthFunc;
    BOOL DepthWriteMask;
    BOOL StencilEnable;
    UINT8 StencilReadMask;
    UINT8 StencilWriteMask;
    D3D12_DEPTH_STENCILOP_DESC FrontFace;
    D3D12_DEPTH_STENCILOP_DESC BackFace;
};

struct D3D12_BLEND_DESC
{
    BOOL AlphaToCoverageEnable;
    BOOL IndependentBlendEnable;
    struct
    {
        BOOL BlendEnable;
        BOOL LogicOpEnable;
        D3D12_BLEND SrcBlend;
        D3D12_BLEND DestBlend;
        D3D12_BLEND_OP BlendOp;
        D3D12_BLEND SrcBlendAlpha;
        D3D12_BLEND DestBlendAlpha;
        D3D12_BLEND_OP BlendOpAlpha;
        D3D12_LOGIC_OP LogicOp;
        UINT8 RenderTargetWriteMask;
    } RenderTarget[8];
};

enum D3D12_TEXTURE_ADDRESS_MODE
{
    D3D12_TEXTURE_ADDRESS_MODE_WRAP = 1,
    D3D12_TEXTURE_ADDRESS_MODE_MIRROR = 2,
    D3D12_TEXTURE_ADDRESS_MODE_CLAMP = 3,
    D3D12_TEXTURE_ADDRESS_MODE_BORDER = 4,
};

struct D3D12_SAMPLER_DESC
{
    UINT Filter;
    D3D12_TEXTURE_ADDRESS_MODE AddressU;
    D3D12_TEXTURE_ADDRESS_MODE AddressV;
    D3D12_TEXTURE_ADDRESS_MODE AddressW;
    FLOAT MipLODBias;
    UINT MaxAnisotropy;
    D3D12_COMPARISON_FUNC ComparisonFunc;
    FLOAT BorderColor[4];
    FLOAT MinLOD;
    FLOAT MaxLOD;
};

struct D3D12_INPUT_ELEMENT_DESC
{
    const char* SemanticName;
    UINT SemanticIndex;
    DXGI_FORMAT Format;
    UINT InputSlot;
    UINT AlignedByteOffset;
    UINT InputSlotClass;
    UINT InstanceDataStepRate;
};

struct D3D12_VERTEX_BUFFER_VIEW
{
    UINT64 BufferLocation;
    UINT SizeInBytes;
    UINT StrideInBytes;
};

struct D3D12_DRAW_ARGUMENTS
{
    UINT VertexCountPerInstance;
    UINT InstanceCount;
    UINT StartVertexLocation;
    UINT StartInstanceLocation;
};

struct D3D12_DISPATCH_ARGUMENTS
{
    UINT ThreadGroupCountX;
    UINT ThreadGroupCountY;
    UINT ThreadGroupCountZ;
};

// ---- interfaces ------------------------------------------------------------
// Inline no-op bodies: the harness never executes them, it only has to compile
// the functions that call them.

struct _GUID
{
    unsigned long Data1;
    unsigned short Data2;
    unsigned short Data3;
    unsigned char Data4[8];
};
using REFIID = const _GUID&;

struct ID3D12Object
{
    virtual ~ID3D12Object() = default;
    unsigned long AddRef() { return 1u; }
    unsigned long Release() { return 0u; }
};

struct ID3D12Device : ID3D12Object
{
    UINT GetDescriptorHandleIncrementSize(int) { return 0u; }
    HRESULT CreateCommittedResource(const void*, UINT, const void*, int, const void*,
                                    const void*, REFIID, void** ppv)
    {
        if (ppv != nullptr) *ppv = nullptr;
        return E_FAIL;
    }
};

struct ID3D12Resource : ID3D12Object
{
    D3D12_RESOURCE_DESC GetDesc() const { return D3D12_RESOURCE_DESC{}; }
    HRESULT Map(UINT, const D3D12_RANGE*, void** ppv)
    {
        if (ppv != nullptr) *ppv = nullptr;
        return E_FAIL;
    }
    void Unmap(UINT, const D3D12_RANGE*) {}
};

struct ID3D12CommandAllocator : ID3D12Object
{
    HRESULT Reset() { return S_OK; }
};

struct ID3D12GraphicsCommandList : ID3D12Object
{
    HRESULT Reset(ID3D12CommandAllocator*, void*) { return S_OK; }
    HRESULT Close() { return S_OK; }
    void SetPipelineState(void*) {}
    void SetGraphicsRootSignature(void*) {}
    void SetGraphicsRootConstantBufferView(UINT, D3D12_GPU_VIRTUAL_ADDRESS) {}
    void SetGraphicsRootDescriptorTable(UINT, D3D12_GPU_DESCRIPTOR_HANDLE) {}
    void SetGraphicsRoot32BitConstants(UINT, UINT, const void*, UINT) {}
    void DrawInstanced(UINT, UINT, UINT, UINT) {}
    void Dispatch(UINT, UINT, UINT) {}
    void ResourceBarrier(UINT, const D3D12_RESOURCE_BARRIER*) {}
    void CopyBufferRegion(void*, UINT64, void*, UINT64, UINT64) {}
    void CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT,
                           const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_RANGE*) {}
    void IASetPrimitiveTopology(int) {}
    void OMSetRenderTargets(UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL,
                            const D3D12_CPU_DESCRIPTOR_HANDLE*) {}
    void ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE, const FLOAT*, UINT,
                               const D3D12_RANGE*) {}
};

struct ID3D12CommandQueue : ID3D12Object
{
    void ExecuteCommandLists(UINT, ID3D12GraphicsCommandList* const*) {}
    HRESULT Signal(void*, UINT64) { return S_OK; }
    HRESULT Wait(void*, UINT64) { return S_OK; }
};

struct ID3D12Fence : ID3D12Object
{
    UINT64 GetCompletedValue() const { return 0u; }
    HRESULT SetEventOnCompletion(UINT64, HANDLE) { return S_OK; }
};

struct ID3D12PipelineState : ID3D12Object
{
};

struct ID3D12RootSignature : ID3D12Object
{
};

struct ID3D12DescriptorHeap : ID3D12Object
{
    D3D12_CPU_DESCRIPTOR_HANDLE GetCPUDescriptorHandleForHeapStart() const
    {
        return D3D12_CPU_DESCRIPTOR_HANDLE{};
    }
    D3D12_GPU_DESCRIPTOR_HANDLE GetGPUDescriptorHandleForHeapStart() const
    {
        return D3D12_GPU_DESCRIPTOR_HANDLE{};
    }
};

struct ID3D12CommandList : ID3D12Object
{
};
