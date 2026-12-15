@echo off
rem Builds TwoPhaseTank.exe (the app) and tests.exe (validation and benchmarks) with the
rem Visual Studio C++ toolchain. The GLSL shaders are embedded, so each exe runs on its own.
rem Usage: build.cmd [app|tests]   (no argument builds both)
rem Outputs: bin\Release\TwoPhaseTank.exe and bin\Release\tests.exe
rem Intermediates: obj\Release\
setlocal
set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not defined VCINSTALLDIR (
  for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
)
if not defined VCINSTALLDIR (
  if not defined VS (echo Visual Studio C++ tools not found & exit /b 1)
  call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul || exit /b 1
)

set "SRC=%ROOT%\src"
set "OUT=%ROOT%\bin\Release"
set "OBJ=%ROOT%\obj\Release"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OBJ%" mkdir "%OBJ%"
set CFLAGS=/nologo /std:c++17 /utf-8 /O2 /Oi /arch:AVX2 /openmp /EHsc /W3 /MD /DNDEBUG /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /DUNICODE /D_UNICODE /DTP_WITH_GPU /I"%SRC%"
set SOLVER="%SRC%\cpu_solver.cpp" "%SRC%\gpu_solver.cpp" "%SRC%\gpu_solver3d.cpp" "%SRC%\gl_context.cpp"
set LIBS=opengl32.lib gdi32.lib user32.lib

rem shaders (and, for the app, the manifest) as resources
rc /nologo /i "%ROOT%" /i "%SRC%" /fo "%OBJ%\shaders.res" "%SRC%\shaders.rc" || exit /b 1

if /i not "%~1"=="app" (
  cl %CFLAGS% /Fo"%OBJ%\\" "%SRC%\tests.cpp" %SOLVER% "%OBJ%\shaders.res" %LIBS% /Fe"%OUT%\tests.exe" || exit /b 1
  echo Built %OUT%\tests.exe
)
if /i "%~1"=="tests" exit /b 0
rc /nologo /i "%ROOT%" /i "%SRC%" /fo "%OBJ%\app.res" "%SRC%\app.rc" || exit /b 1
cl %CFLAGS% /Fo"%OBJ%\\" "%SRC%\app.cpp" %SOLVER% "%OBJ%\app.res" %LIBS% comctl32.lib dwmapi.lib uxtheme.lib shell32.lib /Fe"%OUT%\TwoPhaseTank.exe" /link /SUBSYSTEM:WINDOWS || exit /b 1
echo Built %OUT%\TwoPhaseTank.exe
exit /b 0
