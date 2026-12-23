@echo off
setlocal
set "ARCH=%~1"
if not defined ARCH set "ARCH=sm_89"
if defined VSCMD_VER goto build
set "FINDVS=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%FINDVS%" goto missing
for /f "usebackq tokens=*" %%I in (`"%FINDVS%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%I"
if not defined VSROOT goto missing
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
:build
cd /d "%~dp0"
nvcc -O3 -arch=%ARCH% --use_fast_math -shared splat.cu -o splat.dll
exit /b %errorlevel%
:missing
echo Install MSVC x64 Build Tools or launch the x64 Native Tools command prompt.
exit /b 1
