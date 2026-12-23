@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
cd /d "%~dp0"
nvcc -O3 -arch=sm_89 --use_fast_math -shared -Xcompiler /MD splat.cu -o splat.dll
