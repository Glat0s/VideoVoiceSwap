@echo off
setlocal EnableDelayedExpansion

:: ===================================================================
::  VideoVoiceSwap Studio - Portable Installer & Launcher (Windows)
::  Place this file in any new empty folder and double-click to run.
::  Installs Portable Git, uv, Python 3.12, FFmpeg, CUDA/CPU deps,
::  and VideoVoiceSwap completely inside this folder.
:: ===================================================================

set "BASE_DIR=%~dp0"
set "REPO_URL=https://github.com/Glat0s/VideoVoiceSwap.git"
set "REPO_NAME=VideoVoiceSwap"
set "APP_DIR=%BASE_DIR%%REPO_NAME%"

set "PORTABLE_DIR=%BASE_DIR%portable-files"
set "UV_DIR=%PORTABLE_DIR%\uv"
set "UV_EXE=%UV_DIR%\uv.exe"
set "UV_CACHE_DIR=%PORTABLE_DIR%\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%PORTABLE_DIR%\python"
set "UV_LINK_MODE=copy"

set "VENV_DIR=%PORTABLE_DIR%\venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"

set "GIT_ROOT=%PORTABLE_DIR%\git"
set "GIT_EXE=%GIT_ROOT%\bin\git.exe"

set "FFMPEG_DIR_NAME=ffmpeg-7.1.1-essentials_build"
set "FFMPEG_BIN_PATH=%PORTABLE_DIR%\%FFMPEG_DIR_NAME%\bin"

set "UV_URL=https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
set "GIT_URL=https://github.com/git-for-windows/git/releases/download/v2.51.0.windows.1/PortableGit-2.51.0-64-bit.7z.exe"
set "FFMPEG_URL=https://github.com/GyanD/codexffmpeg/releases/download/7.1.1/ffmpeg-7.1.1-essentials_build.zip"

set "UV_ZIP=%PORTABLE_DIR%\uv.zip"
set "GIT_ZIP=%PORTABLE_DIR%\PortableGit.exe"
set "FFMPEG_ZIP=%PORTABLE_DIR%\ffmpeg.zip"

set "CONFIG_FILE=%BASE_DIR%portable.cfg"
set "NEEDS_INSTALL=false"

echo ===================================================================
echo   VideoVoiceSwap Studio - Portable Launcher (Windows)
echo ===================================================================
echo.

if not exist "%PORTABLE_DIR%" mkdir "%PORTABLE_DIR%"

:: --- Step 1: Set up Portable Git ---
if not exist "%GIT_EXE%" (
    echo [1/6] Downloading PortableGit...
    powershell -NoProfile -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; (New-Object Net.WebClient).DownloadFile('%GIT_URL%', '%GIT_ZIP%'); exit 0 } catch { exit 1 }"
    if !ERRORLEVEL! neq 0 (
        echo ERROR: Failed to download PortableGit. Check your internet connection.
        pause
        exit /b 1
    )
    echo       Extracting PortableGit...
    mkdir "%GIT_ROOT%" >nul 2>&1
    "%GIT_ZIP%" -y -o"%GIT_ROOT%"
    if !ERRORLEVEL! neq 0 (
        echo ERROR: Failed to extract PortableGit.
        del "%GIT_ZIP%" >nul 2>&1
        pause
        exit /b 1
    )
    del "%GIT_ZIP%" >nul 2>&1
)

:: --- Step 2: Determine Branch & GPU Mode from portable.cfg ---
set "BRANCH="
set "GPU_MODE="
if exist "%CONFIG_FILE%" (
    for /f "usebackq tokens=1,* delims==" %%a in ("%CONFIG_FILE%") do (
        if /I "%%a"=="BRANCH" set "BRANCH=%%b"
        if /I "%%a"=="GPU_MODE" set "GPU_MODE=%%b"
    )
)
if not defined BRANCH (
    if /I "%~1"=="dev" (
        set "BRANCH=dev"
    ) else (
        set "BRANCH=main"
    )
    (echo BRANCH=!BRANCH!)>> "%CONFIG_FILE%"
)
if /I "%~1"=="cu132" set "GPU_MODE=cu132"
if /I "%~1"=="cu128" set "GPU_MODE=cu128"
if /I "%~1"=="cpu" set "GPU_MODE=cpu"

if not defined GPU_MODE (
    where nvidia-smi >nul 2>&1
    if !ERRORLEVEL! equ 0 (
        set "GPU_MODE=cu132"
        echo NVIDIA GPU detected - selecting CUDA 13.2 + TensorRT runtime.
        echo ^(Tip: If your NVIDIA driver is older than CUDA 13.2, edit GPU_MODE=cu128 in portable.cfg^)
    ) else (
        set "GPU_MODE=cpu"
        echo No NVIDIA GPU detected via nvidia-smi - selecting CPU runtime.
    )
    (echo GPU_MODE=!GPU_MODE!)>> "%CONFIG_FILE%"
)
echo Using branch: !BRANCH! ^| Compute mode: !GPU_MODE!

:: --- Step 3: Clone or Update Repository ---
if not exist "%APP_DIR%\.git" (
    if exist "%APP_DIR%" (
        echo WARNING: "%APP_DIR%" exists without .git - cleaning folder...
        rmdir /s /q "%APP_DIR%"
    )
    echo [2/6] Cloning VideoVoiceSwap ^(!BRANCH!^)...
    "%GIT_EXE%" clone --branch "!BRANCH!" "%REPO_URL%" "%APP_DIR%"
    if !ERRORLEVEL! neq 0 (
        echo ERROR: Failed to clone repository.
        pause
        exit /b 1
    )
    set "NEEDS_INSTALL=true"
) else (
    echo [2/6] Checking VideoVoiceSwap for updates...
    set "GIT_DIR="
    set "GIT_WORK_TREE="
    pushd "%APP_DIR%"
    "%GIT_EXE%" fetch origin "!BRANCH!" >nul 2>&1
    if !ERRORLEVEL! equ 0 (
        for /f "tokens=*" %%i in ('"%GIT_EXE%" rev-parse HEAD') do set "LOCAL_REV=%%i"
        for /f "tokens=*" %%i in ('"%GIT_EXE%" rev-parse origin/!BRANCH!') do set "REMOTE_REV=%%i"
        if "!LOCAL_REV!" neq "!REMOTE_REV!" (
            echo Updates are available on branch !BRANCH!.
            choice /c YN /m "Do you want to update now? (Local changes will be reset) (Y/N)"
            if !ERRORLEVEL! equ 1 (
                "%GIT_EXE%" checkout "!BRANCH!" >nul 2>&1
                "%GIT_EXE%" reset --hard "origin/!BRANCH!"
                if !ERRORLEVEL! neq 0 (
                    echo ERROR: Failed to reset repository.
                    popd
                    pause
                    exit /b 1
                )
                echo Repository updated!
                set "NEEDS_INSTALL=true"
            )
        ) else (
            echo       Repository is up to date.
        )
    ) else (
        echo       Offline or unable to reach GitHub - continuing with local copy.
    )
    popd
)

:: --- Step 4: Self-update check for Start_Portable.bat ---
set "SELF_UPDATING=0"
call :self_update_check
if "!SELF_UPDATING!"=="1" (
    endlocal
    exit /b 0
)

:: --- Step 5: Set up Portable uv, Python 3.12, and FFmpeg ---
if not exist "%UV_EXE%" (
    echo [3/6] Downloading portable uv...
    powershell -NoProfile -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; (New-Object Net.WebClient).DownloadFile('%UV_URL%', '%UV_ZIP%'); exit 0 } catch { exit 1 }"
    if !ERRORLEVEL! neq 0 ( echo ERROR: Failed to download uv. && pause && exit /b 1 )
    mkdir "%UV_DIR%" >nul 2>&1
    powershell -NoProfile -Command "Expand-Archive -Path '%UV_ZIP%' -DestinationPath '%UV_DIR%' -Force"
    if !ERRORLEVEL! neq 0 ( echo ERROR: Failed to extract uv. && del "%UV_ZIP%" >nul 2>&1 && pause && exit /b 1 )
    del "%UV_ZIP%" >nul 2>&1
)

if not exist "%FFMPEG_BIN_PATH%\ffmpeg.exe" (
    echo [4/6] Downloading portable FFmpeg 7.1.1...
    powershell -NoProfile -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; (New-Object Net.WebClient).DownloadFile('%FFMPEG_URL%', '%FFMPEG_ZIP%'); exit 0 } catch { exit 1 }"
    if !ERRORLEVEL! neq 0 ( echo ERROR: Failed to download FFmpeg. && pause && exit /b 1 )
    echo       Extracting FFmpeg...
    powershell -NoProfile -Command "Expand-Archive -Path '%FFMPEG_ZIP%' -DestinationPath '%PORTABLE_DIR%' -Force"
    if !ERRORLEVEL! neq 0 ( echo ERROR: Failed to extract FFmpeg. && del "%FFMPEG_ZIP%" >nul 2>&1 && pause && exit /b 1 )
    del "%FFMPEG_ZIP%" >nul 2>&1
)

if not exist "%VENV_PYTHON%" (
    echo [5/6] Installing portable Python 3.12 and virtual environment...
    "%UV_EXE%" python install 3.12
    if !ERRORLEVEL! neq 0 ( echo ERROR: Failed to install portable Python 3.12. && pause && exit /b 1 )
    "%UV_EXE%" venv --python 3.12 --python-preference only-managed "%VENV_DIR%"
    if !ERRORLEVEL! neq 0 ( echo ERROR: Failed to create virtual environment. && pause && exit /b 1 )
    set "NEEDS_INSTALL=true"
)

if /I "!NEEDS_INSTALL!"=="false" (
    if not exist "%VENV_DIR%\Lib\site-packages\PySide6" (
        echo Incomplete environment detected - reinstalling dependencies...
        set "NEEDS_INSTALL=true"
    )
)

:: --- Step 6: Install Dependencies ---
set "REQ_FILE=%APP_DIR%\requirements-cu132.txt"
if /I "!GPU_MODE!"=="cu128" set "REQ_FILE=%APP_DIR%\requirements-cu128.txt"
if /I "!GPU_MODE!"=="cpu" set "REQ_FILE=%APP_DIR%\requirements-cpu.txt"

if /I "!NEEDS_INSTALL!"=="true" (
    echo [6/6] Installing dependencies ^(!GPU_MODE!^)... This may take a few minutes on first run.
    pushd "%APP_DIR%"
    "%UV_EXE%" pip install --python "%VENV_PYTHON%" --index-strategy unsafe-best-match -r "!REQ_FILE!"
    if !ERRORLEVEL! neq 0 (
        echo.
        echo ERROR: Dependency installation failed for !GPU_MODE!.
        echo Tip: If you have an older NVIDIA driver, set GPU_MODE=cu128 in portable.cfg and retry.
        popd
        pause
        exit /b 1
    )
    "%UV_EXE%" pip install --python "%VENV_PYTHON%" --no-deps -e .
    if !ERRORLEVEL! neq 0 (
        echo ERROR: Failed to install VideoVoiceSwap package.
        popd
        pause
        exit /b 1
    )
    echo Cleaning up package cache...
    "%UV_EXE%" cache clean >nul 2>&1
    popd
)

:: --- Launch VideoVoiceSwap Studio ---
echo.
echo Starting VideoVoiceSwap Studio...
echo ===================================================================
pushd "%APP_DIR%"
set "PATH=%FFMPEG_BIN_PATH%;%GIT_ROOT%\bin;%VENV_DIR%\Scripts;%PATH%"
set "HF_HOME=%APP_DIR%\checkpoints"
"%VENV_PYTHON%" -m videovoiceswap.main %*
set "EXIT_CODE=!ERRORLEVEL!"
popd

if !EXIT_CODE! neq 0 (
    echo.
    echo [ERROR] VideoVoiceSwap exited with code !EXIT_CODE!.
    echo         Review the output above for details, then press any key to close.
    pause >nul
)
endlocal
exit /b !EXIT_CODE!

:: ===================================================================
:: SUBROUTINE: Self-Update Check
:: ===================================================================
:self_update_check
    set "ROOT_BAT=%~f0"
    set "REMOTE_URL=https://github.com/Glat0s/VideoVoiceSwap/releases/latest/download/Start_Portable.bat"
    set "REMOTE_BAT=%PORTABLE_DIR%\Start_Portable.bat.new"

    powershell -NoProfile -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; (New-Object Net.WebClient).DownloadFile('%REMOTE_URL%', '%REMOTE_BAT%'); exit 0 } catch { exit 1 }" >nul 2>&1
    if !ERRORLEVEL! neq 0 goto :eof

    fc /b "%ROOT_BAT%" "%REMOTE_BAT%" >nul 2>&1
    if !ERRORLEVEL! equ 0 (
        del "%REMOTE_BAT%" >nul 2>&1
        goto :eof
    )

    echo.
    echo A newer version of Start_Portable.bat is available.
    choice /c YN /m "Update Start_Portable.bat now and relaunch? (Y/N)"
    if !ERRORLEVEL! neq 1 (
        del "%REMOTE_BAT%" >nul 2>&1
        goto :eof
    )

    set "UPDATER_BAT=%PORTABLE_DIR%\update_launcher.bat"
    (
        echo @echo off
        echo timeout /t 2 /nobreak ^>nul
        echo copy /y "%REMOTE_BAT%" "%ROOT_BAT%" ^>nul
        echo del "%REMOTE_BAT%" ^>nul 2^>^&1
        echo start "" /d "%BASE_DIR%" "%ROOT_BAT%"
        echo del "%%~f0"
    ) > "!UPDATER_BAT!"
    set "SELF_UPDATING=1"
    start "" cmd /c "!UPDATER_BAT!"
    goto :eof
