@echo off
rem -----------------------------------------------------------------------------
rem CompileShaders.cmd - turns 02_RHI/Shaders/<Name>.hlsl into DXIL byte arrays
rem that are compiled straight into the binary (dxc -Fh emits a C header holding
rem the shader blob, so no runtime file loading and no .cso next to the .exe).
rem
rem Output names follow the input stem, so the two bindless variants stay apart:
rem
rem   Cube.hlsl       -> <OutDir>\CubeVS.h       (g_CubeVS)       vs_6_6, ps_6_6
rem   CubeTable.hlsl  -> <OutDir>\CubeTableVS.h  (g_CubeTableVS)  vs_6_0, ps_6_0
rem
rem The shader model is the third argument (default 6_6) because the fallback
rem path must not need SM 6.6: it targets the oldest model that supports
rem dynamic indexing of an unbounded descriptor array.
rem
rem usage: CompileShaders.cmd <input.hlsl> <outputDir> [shaderModel]
rem -----------------------------------------------------------------------------
setlocal EnableExtensions EnableDelayedExpansion

set "INPUT=%~1"
set "OUTDIR=%~2"
set "SHADERMODEL=%~3"
if "%SHADERMODEL%"=="" set "SHADERMODEL=6_6"

if "%INPUT%"=="" goto :usage
if "%OUTDIR%"=="" goto :usage

if not exist "%INPUT%" (
    echo error: shader source not found: "%INPUT%"
    exit /b 1
)
if not exist "%OUTDIR%" mkdir "%OUTDIR%" >nul 2>&1

rem ---- name the outputs after the input stem ---------------------------------
set "STEM=%~n1"
set "VSVAR=g_%STEM%VS"
set "PSVAR=g_%STEM%PS"
set "VSHEADER=%OUTDIR%\%STEM%VS.h"
set "PSHEADER=%OUTDIR%\%STEM%PS.h"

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

echo shaders compiled into "%VSHEADER%" and "%PSHEADER%"
exit /b 0

:usage
echo usage: CompileShaders.cmd ^<input.hlsl^> ^<outputDir^> [shaderModel]
exit /b 1
