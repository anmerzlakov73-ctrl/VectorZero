@echo off
rem -----------------------------------------------------------------------------
rem CompileShaders.cmd - compiles every HLSL file of 02_RHI into DXIL byte arrays
rem that are linked straight into the binary (dxc -Fh emits a C header holding the
rem blob, so there is no runtime file loading and no .cso next to the .exe).
rem
rem usage: CompileShaders.cmd <shadersDir> <outDir>
rem   e.g. CompileShaders.cmd Source\02_RHI\Shaders Build\Bin\x64\Debug\Shaders
rem
rem One invocation compiles every variant, because MSBuild runs a CustomBuild
rem <Command> as a single command line: a second invocation on a following line is
rem silently dropped (LF line endings are not a command separator for cmd.exe), and
rem a second CustomBuild item has already proven able to "succeed" without writing
rem its outputs. One entry point, one place to check.
rem
rem The variants differ exactly in the shader model, and that difference is the
rem point of the exercise:
rem
rem   Cube.hlsl       -> CubeVS.h / CubePS.h             SM 6.6 (ResourceDescriptorHeap)
rem   CubeTable.hlsl  -> CubeTableVS.h / CubeTablePS.h   SM 6.0 (unbounded SRV table)
rem
rem Add a new variant by adding one `call :compile` line below.
rem -----------------------------------------------------------------------------
setlocal EnableExtensions

set "SRCDIR=%~1"
set "OUTDIR=%~2"

if "%SRCDIR%"=="" goto :usage
if "%OUTDIR%"=="" goto :usage
if not exist "%SRCDIR%" (
    echo error: shader directory not found: "%SRCDIR%"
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

rem ---- the variants ---------------------------------------------------------
call :compile Cube.hlsl      CubeVS.h      CubePS.h      g_CubeVS      g_CubePS      6_6
if errorlevel 1 exit /b 1

call :compile CubeTable.hlsl CubeTableVS.h CubeTablePS.h g_CubeTableVS g_CubeTablePS 6_0
if errorlevel 1 exit /b 1

echo shaders compiled into "%OUTDIR%"
exit /b 0

rem -----------------------------------------------------------------------------
rem :compile <sourceName> <vsHeader> <psHeader> <vsArray> <psArray> <shaderModel>
rem -----------------------------------------------------------------------------
:compile
set "SRC=%SRCDIR%\%~1"
set "VSHEADER=%OUTDIR%\%~2"
set "PSHEADER=%OUTDIR%\%~3"
set "VSVAR=%~4"
set "PSVAR=%~5"
set "SM=%~6"

if not exist "%SRC%" (
    echo error: shader source not found: "%SRC%"
    exit /b 1
)

echo compiling "%SRC%" at SM %SM% -^> "%~2", "%~3"

"%DXC%" -nologo -HV 2021 -T vs_%SM% -E VSMain -O3 -Vn %VSVAR% -Fh "%VSHEADER%" "%SRC%"
if errorlevel 1 (
    echo error: failed to compile the vertex shader "%SRC%"
    exit /b 1
)

"%DXC%" -nologo -HV 2021 -T ps_%SM% -E PSMain -O3 -Vn %PSVAR% -Fh "%PSHEADER%" "%SRC%"
if errorlevel 1 (
    echo error: failed to compile the pixel shader "%SRC%"
    exit /b 1
)

rem ---- dxc can report success and still write nothing: fail loudly ----------
if not exist "%VSHEADER%" (
    echo error: dxc reported success but did not write "%VSHEADER%"
    exit /b 1
)
if not exist "%PSHEADER%" (
    echo error: dxc reported success but did not write "%PSHEADER%"
    exit /b 1
)

echo   wrote "%~2" and "%~3"
exit /b 0

:usage
echo usage: CompileShaders.cmd ^<shadersDir^> ^<outDir^>
exit /b 1
