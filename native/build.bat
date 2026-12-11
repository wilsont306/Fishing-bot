@echo off
rem Builds native\vision.dll for slider_bot.py.
rem Uses gcc (MinGW-w64 / MSYS2) if it is on PATH, otherwise MSVC (cl).
rem For MSVC, run this from a "x64 Native Tools Command Prompt for VS".
cd /d "%~dp0"

where gcc >nul 2>nul
if %errorlevel%==0 (
    gcc -O3 -std=c99 -Wall -Wextra -Werror -shared -o vision.dll vision.c
    goto done
)

where cl >nul 2>nul
if %errorlevel%==0 (
    cl /nologo /O2 /W4 /WX /LD vision.c /Fe:vision.dll
    del /q vision.obj vision.lib vision.exp 2>nul
    goto done
)

echo No C compiler found. Install MSYS2 gcc or Visual Studio Build Tools.
exit /b 1

:done
if errorlevel 1 exit /b 1
echo Built native\vision.dll
