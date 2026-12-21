@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    echo Using local .venv environment...
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    echo .venv not found, activating conda environment "VideoVoiceSwap"...
    call conda activate VideoVoiceSwap
    set "PYTHON_EXE=python"
)

echo Starting VideoVoiceSwap Studio...
"%PYTHON_EXE%" -m videovoiceswap.main %*
set "EXIT_CODE=%ERRORLEVEL%"

if %EXIT_CODE% neq 0 (
    echo.
    echo [ERROR] VideoVoiceSwap exited with code %EXIT_CODE%.
    echo         Review the output above for details, then press any key to close.
    pause >nul
)
endlocal
exit /b %EXIT_CODE%
