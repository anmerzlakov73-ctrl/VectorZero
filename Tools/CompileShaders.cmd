@echo off
rem -----------------------------------------------------------------------------
rem CompileShaders.cmd - compiles one HLSL file into two DXIL byte arrays that are
rem linked straight into the binary (dxc -Fh emits a C header holding the blob, so
rem there is no runtime file loading and no .cso next to the .exe).
rem
rem Output paths and array names are passed in explicitly instead of being derived
rem from the input file name: a derivation that goes wrong leaves MSBuild looking
rem for a header that was never written (MSB8065) with no hint why.
rem
rem usage:
rem   CompileShaders.cmd <input.HLSL> <vsHeader.h> <psHeader.h> <vsArray> <psArray> [shaderModel]
rem
rem example:
rem   CompileShaders.cmd Shaders\Cube.hlsl out\CubeVS.h out\CubePS.h g_CubeVS g_CubePS 6_6
rem
rem The shader model is explicit because the two variants differ exactly in it:
rem Cube.hlsl needs 6.6 (ResourceDescriptorHeap), CubeTable.hlsl must stay at 6.0
rem so the fallback path does not depend on what it is falling back from.
rem -----------------------------------------------------------------------------
setlocal EnableExtensions

set "INPUT=%~1"
set "VSHEADER=%~2"
set "PSHEADER=%~3"
set "VSVAR=%~4"
set "PSVAR=%~5"
set "SHADERMODEL=%~6"

if "%SHADERMODEL%"=="" set "SHADERMODEL=6_6"

if "%INPUT%"=="" goto :usage
if "%VSHEADER%"=="" goto :usage
if "%PSHEADER%"=="" goto :usage
if "%VSVAR%"=="" goto :usage
if "%PSVAR%"=="" goto :usage

if not exist "%INPUT%" (
    echo error: shader source not found: "%INPUT%"
    exit /b 1
)

rem ---- make sure the output directory exists --------------------------------
if not exist "%~dp2" mkdir "%~dp2" >nul 2>&1

rem ---- locate dxc.exe -------------------------------------------------------
rem 1) the Windows SDK resolved by MSBuild for this project (dxc ships with
rem    recent SDKs in Windows Kits\10\bin\<version>\x64)
set "DXC="
if exist "%WindowsSdkDir%bin\%WindowsSDKVersion%x64\dxc.exe" set "DXC=%WindowsSdkDir%bin\%WindowsSDKVersion%x64\dxc.exe"

rem 2) any installed Windows 10/11 SDK
if not defined DXC for /d %%D in ("%ProgramFiles(x86)%\Windows Kits\10\bin\10.*") do (
    if exist "%%~fD\x64\dxc.exe" set "DXC=%%~fD\x64\dxc.exe"
)

rem 3) whatever is on PATH
if not defined DXC for /f "delims=" %%D in ('where dxc.exe 2^>nul') do (
    if not defined DXC set "DXC=%%~fD"
)

if not defined DXC (
    echo error: dxc.exe was not found.
    echo        Install the Windows SDK 10.0.20348 or newer, or put dxc.exe on PATH.
    exit /b 1
)
echo dxc: "%DXC%"
echo compiling "%INPUT%" at SM %SHADERMODEL% -^> "%VSHEADER%", "%PSHEADER%"

rem ---- vertex shader --------------------------------------------------------
"%DXC%" -nologo -HV 2021 -T vs_%SHADERMODEL% -E VSMain -O3 -Vn %VSVAR% -Fh "%VSHEADER%" "%INPUT%"
if errorlevel 1 (
    echo error: failed to compile the vertex shader "%INPUT%"
    exit /b 1
)

rem ---- pixel shader ---------------------------------------------------------
"%DXC%" -nologo -HV 2021 -T ps_%SHADERMODEL% -E PSMain -O3 -Vn %PSVAR% -Fh "%PSHEADER%" "%INPUT%"
if errorlevel 1 (
    echo error: failed to compile the pixel shader "%INPUT%"
    exit /b 1
)

rem ---- the compiler can report success and still write nothing: fail loudly ---
if not exist "%VSHEADER%" (
    echo error: dxc reported success but did not write "%VSHEADER%"
    exit /b 1
)
if not exist "%PSHEADER%" (
    echo error: dxc reported success but did not write "%PSHEADER%"
    exit /b 1
)

echo shaders compiled into "%VSHEADER%" and "%PSHEADER%"
exit /b 0

:usage
echo usage: CompileShaders.cmd ^<input.HLSL^> ^<vsHeader.h^> ^<psHeader.h^> ^<vsArray^> ^<psArray^> [shaderModel]
exit /b 1
