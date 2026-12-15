@echo off
rem Builds the native two-phase tank with MSVC (Visual Studio 2022).
rem   build.bat            -> build\TwoPhaseTank.exe and build\tests.exe
rem   build.bat tests      -> only the test driver
rem   build.bat app        -> only the app
setlocal
cd /d "%~dp0"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not defined VCINSTALLDIR (
  for /f "usebackq tokens=*" %%i in (`call "%VSWHERE%" -latest -products * -property installationPath`) do set "VSROOT=%%i"
)
if not defined VCINSTALLDIR call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist build mkdir build
set CFLAGS=/nologo /std:c++17 /O2 /Oi /arch:AVX2 /openmp /EHsc /W3 /MD /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /DUNICODE /D_UNICODE /utf-8
set SOLVER=src\cpu_solver.cpp
set GPU=src\gpu_solver.cpp src\gpu_solver3d.cpp src\gl_context.cpp
if exist src\gpu_solver.cpp (set GPUDEF=/DTP_WITH_GPU) else (set GPU= & set GPUDEF=)

if not "%1"=="app" cl %CFLAGS% %GPUDEF% /Fobuild\ /Fe:build\tests.exe src\tests.cpp %SOLVER% %GPU% opengl32.lib gdi32.lib user32.lib || exit /b 1
if "%1"=="tests" exit /b 0
if exist src\app.cpp (
  rc /nologo /i src /fo build\app.res src\app.rc || exit /b 1
  cl %CFLAGS% %GPUDEF% /Fobuild\ /Fe:build\TwoPhaseTank.exe src\app.cpp %SOLVER% %GPU% build\app.res opengl32.lib gdi32.lib user32.lib comctl32.lib dwmapi.lib uxtheme.lib shell32.lib /link /SUBSYSTEM:WINDOWS || exit /b 1
)
exit /b 0
