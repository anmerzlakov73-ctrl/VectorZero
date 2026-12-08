// DxilInfoTest - checks 02_RHI/DxilInfo against containers built exactly the way
// DXC lays them out (include/dxc/DxilContainer/DxilContainer.h): a 32-byte header
// with a uint32 part-offset table, {fourCC, size} part headers, and a
// DxilProgramHeader inside the 'DXIL' part.
//
// It is deliberately outside the solution: no D3D12 device, no Windows, no CRT
// dependency beyond printf, so it builds on any host compiler and can run in a
// sandbox where the engine itself cannot. That is how the layout was confirmed
// after the first version of the parser guessed the part table wrong.
//
//   cd Tools/DxilInfoTest
//   g++ -std=c++20 -I../../Source DxilInfoTest.cpp ../../Source/02_RHI/DxilInfo.cpp -o DxilInfoTest
//   ./DxilInfoTest
//
// Exit code 0 means every case passed; the count of failures otherwise.
//
#include "02_RHI/DxilInfo.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
    void Put32(std::vector<unsigned char>& bytes, std::size_t offset, unsigned value)
    {
        bytes[offset + 0] = static_cast<unsigned char>(value & 0xFFu);
        bytes[offset + 1] = static_cast<unsigned char>((value >> 8u) & 0xFFu);
        bytes[offset + 2] = static_cast<unsigned char>((value >> 16u) & 0xFFu);
        bytes[offset + 3] = static_cast<unsigned char>((value >> 24u) & 0xFFu);
    }

    void Append32(std::vector<unsigned char>& bytes, unsigned value)
    {
        bytes.push_back(static_cast<unsigned char>(value & 0xFFu));
        bytes.push_back(static_cast<unsigned char>((value >> 8u) & 0xFFu));
        bytes.push_back(static_cast<unsigned char>((value >> 16u) & 0xFFu));
        bytes.push_back(static_cast<unsigned char>((value >> 24u) & 0xFFu));
    }

    // header(fourCC, hash[16], version 1.0, size, partCount=2)
    // partOffset[2]
    // part 0: { 'ISG1', 4 } + payload
    // part 1: { 'DXIL', 24 } + DxilProgramHeader
    std::vector<unsigned char> BuildBlob(unsigned programVersion, unsigned dxilVersion)
    {
        std::vector<unsigned char> bytes(32u, 0u);
        Put32(bytes, 0u, 'D' | 'X' << 8 | 'B' << 16 | 'C' << 24);
        bytes[20] = 1u;                       // VersionMajor
        bytes[21] = 0u;                       // VersionMinor
        Put32(bytes, 28u, 2u);                // PartCount

        Append32(bytes, 0u);                  // part offset slots, filled in below
        Append32(bytes, 0u);

        const unsigned part0 = static_cast<unsigned>(bytes.size());
        Append32(bytes, 'I' | 'S' << 8 | 'G' << 16 | '1' << 24);
        Append32(bytes, 4u);                  // part size
        Append32(bytes, 0u);                  // payload

        const unsigned part1 = static_cast<unsigned>(bytes.size());
        Append32(bytes, 'D' | 'X' << 8 | 'I' << 16 | 'L' << 24);
        Append32(bytes, 24u);                 // part size == DxilProgramHeader bytes
        Append32(bytes, programVersion);      // ProgramVersion
        Append32(bytes, 8u);                  // SizeInUint32
        Append32(bytes, 0x4C495844u);         // DxilMagic 'DXIL'
        Append32(bytes, dxilVersion);         // DxilVersion
        Append32(bytes, 32u);                 // BitcodeOffset
        Append32(bytes, 7u);                  // BitcodeSize

        Put32(bytes, 32u, part0);
        Put32(bytes, 36u, part1);
        Put32(bytes, 24u, static_cast<unsigned>(bytes.size()));   // ContainerSizeInBytes
        return bytes;
    }
}

int main()
{
    struct Case
    {
        unsigned programVersion;
        unsigned dxilVersion;
        const char* expectedProfile;
        unsigned expectedMajor;
        unsigned expectedMinor;
    };

    const Case cases[] =
    {
        { 0x00050060u, 0x00010000u, "cs_6_0", 6u, 0u },
        { 0x00050066u, 0x00010006u, "cs_6_6", 6u, 6u },
        { 0x00000061u, 0x00010001u, "ps_6_1", 6u, 1u },
        { 0x00010060u, 0x00010000u, "vs_6_0", 6u, 0u },
    };

    int failures = 0;

    for (const Case& testCase : cases)
    {
        const std::vector<unsigned char> blob = BuildBlob(testCase.programVersion, testCase.dxilVersion);
        const VZ::DxilBlobInfo info = VZ::DescribeDxilBlob(blob.data(), blob.size());

        char profile[16] = {};
        VZ::WriteDxilProfile(info, profile, 16);

        const bool ok = info.Valid &&
                        (std::strcmp(profile, testCase.expectedProfile) == 0) &&
                        (info.Major == testCase.expectedMajor) &&
                        (info.Minor == testCase.expectedMinor) &&
                        (info.ShaderKind <= 14u);

        std::printf("%-10s valid=%d kind=%-10s SM=%u.%u DXIL=%u.%u hash=%016llx -> %s (problem: %s)\n",
                    profile, static_cast<int>(info.Valid), VZ::DxilShaderKindName(info.ShaderKind),
                    info.Major, info.Minor, info.DxilVersionMajor, info.DxilVersionMinor,
                    static_cast<unsigned long long>(info.Hash), ok ? "OK" : "FAIL",
                    info.Problem != nullptr ? info.Problem : "none");
        if (!ok) ++failures;
    }

    const std::vector<unsigned char> good = BuildBlob(0x00050060u, 0x00010000u);

    {
        const VZ::DxilBlobInfo info = VZ::DescribeDxilBlob(good.data(), 16u);
        std::printf("truncated   -> %s (%s)\n", info.Valid ? "FAIL" : "OK", info.Problem);
        if (info.Valid) ++failures;
    }
    {
        std::vector<unsigned char> bad = good;
        bad[0] = 'X';
        const VZ::DxilBlobInfo info = VZ::DescribeDxilBlob(bad.data(), bad.size());
        std::printf("bad fourCC  -> %s (%s)\n", info.Valid ? "FAIL" : "OK", info.Problem);
        if (info.Valid) ++failures;
    }
    {
        const VZ::DxilBlobInfo info = VZ::DescribeDxilBlob(nullptr, 0u);
        std::printf("empty       -> %s (%s)\n", info.Valid ? "FAIL" : "OK", info.Problem);
        if (info.Valid) ++failures;
    }
    {
        std::vector<unsigned char> bad = good;
        Put32(bad, 32u, 0x7FFFFFFFu);         // part offset past the end
        const VZ::DxilBlobInfo info = VZ::DescribeDxilBlob(bad.data(), bad.size());
        std::printf("bad offset  -> %s (%s)\n", info.Valid ? "FAIL" : "OK", info.Problem);
        if (info.Valid) ++failures;
    }
    {
        std::vector<unsigned char> bad = good;
        Put32(bad, 28u, 1000u);               // part count out of range
        const VZ::DxilBlobInfo info = VZ::DescribeDxilBlob(bad.data(), bad.size());
        std::printf("bad parts   -> %s (%s)\n", info.Valid ? "FAIL" : "OK", info.Problem);
        if (info.Valid) ++failures;
    }

    std::printf("\n%s (%d failure(s))\n", (failures == 0) ? "ALL PASS" : "FAILURES", failures);
    return failures;
}
