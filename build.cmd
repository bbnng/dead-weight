@echo off
setlocal EnableExtensions
cd /d "%~dp0"

call :ensure_x86_cl || exit /b 1
if not exist build mkdir build
if not exist build\obj mkdir build\obj

set "JOLT_LIB=build\jolt-x86\Release\Jolt.lib"
if not exist "%JOLT_LIB%" (
    echo == building 32-bit x86 Jolt.lib
    call :build_jolt || exit /b 1
)

set "BLSE_INC=include"
set "JOLT_INC=third_party\JoltPhysics"
set "CXX=cl /nologo /std:c++17 /DNOMINMAX /DNDEBUG /DJPH_OBJECT_LAYER_BITS=16 /DJPH_USE_CPU_COMPUTE /W4 /wd4100 /wd4201 /EHsc /MD /O2 /arch:SSE2 /Isrc /I"%BLSE_INC%" /I"%JOLT_INC%" /Fobuild\obj\ /Fdbuild\obj\"
set "CORE=src\bsp_world.cpp src\client_props.cpp src\studio_ragdoll.cpp src\physics_world.cpp src\game_files.cpp src\static_props.cpp src\live_anim.cpp src\hit_rig.cpp"

echo == jolt_ragdolls.dll
rc /nologo /fo build\obj\jolt_ragdolls.res src\jolt_ragdolls.rc || exit /b 1
%CXX% /MP /LD src\plugin_main.cpp src\game_knockback.cpp src\debug_draw.cpp %CORE% build\obj\jolt_ragdolls.res "%JOLT_LIB%" /Febuild\jolt_ragdolls.dll /link /OPT:REF /OPT:ICF /INCREMENTAL:NO /RELEASE /IMPLIB:build\obj\jolt_ragdolls.lib || exit /b 1

echo == offline_tests.exe
%CXX% /MP tests\offline_tests.cpp %CORE% "%JOLT_LIB%" /Febuild\offline_tests.exe /link /OPT:REF /OPT:ICF /INCREMENTAL:NO || exit /b 1

if /i "%~1"=="notest" goto :done
build\offline_tests.exe %* || exit /b 1

:done
echo == OK: build\jolt_ragdolls.dll
exit /b 0

:build_jolt
set "CMAKE="
for %%v in (18 2022) do for %%e in (Community Professional Enterprise BuildTools) do (
    if exist "%ProgramFiles%\Microsoft Visual Studio\%%v\%%e\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" (
        set "CMAKE=%ProgramFiles%\Microsoft Visual Studio\%%v\%%e\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    )
)
if not defined CMAKE where cmake >nul 2>&1 && set "CMAKE=cmake"
if not defined CMAKE (echo error: cmake.exe not found & exit /b 1)
"%CMAKE%" -S third_party\JoltPhysics\Build -B build\jolt-x86 -A Win32 ^
  -DUSE_STATIC_MSVC_RUNTIME_LIBRARY=OFF ^
  -DINTERPROCEDURAL_OPTIMIZATION=OFF ^
  -DFLOATING_POINT_EXCEPTIONS_ENABLED=OFF ^
  -DCPP_EXCEPTIONS_ENABLED=ON ^
  -DCPP_RTTI_ENABLED=OFF ^
  -DDOUBLE_PRECISION=OFF ^
  -DUSE_SSE4_1=OFF -DUSE_SSE4_2=OFF -DUSE_AVX=OFF -DUSE_AVX2=OFF -DUSE_AVX512=OFF -DUSE_F16C=OFF -DUSE_FMADD=OFF -DUSE_LZCNT=OFF -DUSE_TZCNT=OFF ^
  -DDEBUG_RENDERER_IN_DEBUG_AND_RELEASE=OFF -DPROFILER_IN_DEBUG_AND_RELEASE=OFF ^
  -DENABLE_OBJECT_STREAM=OFF -DJPH_USE_DX12=OFF -DJPH_USE_VK=OFF -DENABLE_INSTALL=OFF ^
  -DTARGET_UNIT_TESTS=OFF -DTARGET_HELLO_WORLD=OFF -DTARGET_PERFORMANCE_TEST=OFF -DTARGET_SAMPLES=OFF -DTARGET_VIEWER=OFF ^
  -DENABLE_ALL_WARNINGS=OFF || exit /b 1
"%CMAKE%" --build build\jolt-x86 --config Release --target Jolt -- /m || exit /b 1
exit /b 0

:ensure_x86_cl
where cl >nul 2>&1 && (cl 2>&1 | findstr /c:"for x86" >nul) && exit /b 0
set "VSINSTALL="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL for %%v in (18 2022) do for %%e in (Community Professional Enterprise BuildTools) do if exist "%ProgramFiles%\Microsoft Visual Studio\%%v\%%e\Common7\Tools\VsDevCmd.bat" set "VSINSTALL=%ProgramFiles%\Microsoft Visual Studio\%%v\%%e"
if not defined VSINSTALL (echo error: Visual Studio with C++ x86 tools not found & exit /b 1)
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSINSTALL%\Common7\Tools\VsDevCmd.bat" -arch=x86 -host_arch=x64 >nul 2>&1
cd /d "%~dp0"
where cl >nul 2>&1 || (echo error: VsDevCmd did not provide cl.exe & exit /b 1)
exit /b 0
