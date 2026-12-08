@echo off
rem -----------------------------------------------------------------------------
rem CompileShaders.cmd - turns 02_RHI/Shaders/*.hlsl into DXIL byte arrays that
rem are compiled straight into the binary (dxc -Fh emits a C header holding the
rem shader blob, so no runtime file loading and no .cso next to the .exe).
rem
rem Why dxc and not fxc: ResourceDescriptorHeap[] (bindless) needs Shader Model
rem 6.6, and fxc tops out at 5.1.
rem
rem usage: CompileShaders.cmd <input.hlsl> <outputDir>
rem   -> writes <outputDir>\CubeVS.h  (g_CubeVS)  and  <outputDir>\CubePS.h (g_CubePS)
rem -----------------------------------------------------------------------------
setlocal EnableExtensions EnableDelayedExpansion

set "INPUT=%~1"
set "OUTDIR=%~2"
if "%INPUT%"=="" goto :usage
if "%OUTDIR%"=="" goto :usage

if not exist "%INPUT%" (
    echo error: shader source not found: "%INPUT%"
    exit /b 1
)
if not exist "%OUTDIR%" mkdir "%OUTDIR%" >nul 2>&1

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

rem ---- vertex shader --------------------------------------------------------
"%DXC%" -nologo -HV 2021 -T vs_6_6 -E VSMain -O3 -Vn g_CubeVS -Fh "%OUTDIR%\CubeVS.h" "%INPUT%"
if errorlevel 1 (
    echo error: failed to compile the vertex shader "%INPUT%"
    exit /b 1
)

rem ---- pixel shader ---------------------------------------------------------
"%DXC%" -nologo -HV 2021 -T ps_6_6 -E PSMain -O3 -Vn g_CubePS -Fh "%OUTDIR%\CubePS.h" "%INPUT%"
if errorlevel 1 (
    echo error: failed to compile the pixel shader "%INPUT%"
    exit /b 1
)

echo shaders compiled into "%OUTDIR%"
exit /b 0

:usage
echo usage: CompileShaders.cmd ^<input.hlsl^> ^<outputDir^>
exit /b 1
