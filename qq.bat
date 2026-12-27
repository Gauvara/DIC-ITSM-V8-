
@echo off
setlocal EnableExtensions
title DIC_ITSM - Application Launcher
color 0B

:: ==================================================
:: 1. PROJECT DIRECTORY
:: ==================================================

cls
echo ==================================================
echo              DIC_ITSM APPLICATION
echo ==================================================
echo.

echo [INFO] Current directory:
cd
echo.

:: ==================================================
:: 2. CHECK PROJECT FILES
:: ==================================================

echo ==================================================
echo [1] PROJECT FILE VALIDATION
echo ==================================================

if not exist "Calibration.py" (
    echo [ERROR] Calibration.py tidak ditemukan.
    pause
    exit /b 1
)

if not exist "dic_itsm_app.py" (
    echo [ERROR] dic_itsm_app.py tidak ditemukan.
    pause
    exit /b 1
)

:: ==================================================
:: 3. CHECK GLOBAL PYTHON
:: ==================================================

echo.
echo ==================================================
echo [2] GLOBAL PYTHON CHECK
echo ==================================================

where py >nul 2>&1

if errorlevel 1 (
    echo [ERROR] Python Launcher tidak ditemukan.
    pause
    exit /b 1
)

py --version

:: ==================================================
:: 4. CREATE VIRTUAL ENVIRONMENT
:: ==================================================

echo.
echo ==================================================
echo [3] VIRTUAL ENVIRONMENT
echo ==================================================

if not exist "venv\Scripts\python.exe" (
    echo [INFO] Virtual environment belum tersedia.
    echo [INFO] Membuat venv...

    py -m venv venv

    if errorlevel 1 (
        echo [ERROR] Gagal membuat virtual environment.
        pause
        exit /b 1
    )

    echo [SUCCESS] Virtual environment berhasil dibuat.
) else (
    echo [INFO] Virtual environment sudah tersedia.
)

set "PYTHON_EXE=%CD%\venv\Scripts\python.exe"

echo.
echo Python version:
"%PYTHON_EXE%" --version

echo.
echo Python executable:
"%PYTHON_EXE%" -c "import sys; print(sys.executable)"

echo.
echo Pip version:
"%PYTHON_EXE%" -m pip --version

:: ==================================================
:: 5. INSTALL DEPENDENCIES
:: ==================================================

echo.
echo ==================================================
echo [4] DEPENDENCY CHECK
echo ==================================================

if exist "requirements.txt" (
    echo [INFO] Memeriksa dependencies...

    "%PYTHON_EXE%" -m pip install -r requirements.txt

    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
) else (
    echo [WARNING] requirements.txt tidak ditemukan.
    echo Pastikan dependencies sudah tersedia di venv.
)

:: ==================================================
:: 6. C++ COMPILER CHECK
:: ==================================================

echo.
echo ==================================================
echo [5] C++ COMPILER CHECK
echo ==================================================

echo.
echo Checking GCC...

where g++ >nul 2>&1

if not errorlevel 1 (
    g++ --version
) else (
    echo [INFO] GCC tidak ditemukan.
)

echo.
echo Checking Clang...

where clang++ >nul 2>&1

if not errorlevel 1 (
    clang++ --version
) else (
    echo [INFO] Clang tidak ditemukan.
)

echo.
echo Checking Microsoft Visual C++...

where cl >nul 2>&1

if not errorlevel 1 (
    cl
) else (
    echo [INFO] MSVC tidak ditemukan di PATH.
)

:: ==================================================
:: 7. DIRECTORY TREE
:: ==================================================

echo.
echo ==================================================
echo [6] PROJECT DIRECTORY STRUCTURE
echo ==================================================

tree /A

:: ==================================================
:: 8. CALIBRATION PROCESS
:: ==================================================

echo.
echo ==================================================
echo [7] STARTING CALIBRATION
echo ==================================================
echo.

"%PYTHON_EXE%" Calibration.py

if errorlevel 1 (
    echo.
    echo [ERROR] CALIBRATION FAILED!
    echo DIC GUI tidak akan dijalankan.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] Calibration completed.

:: ==================================================
:: 9. START DIC GUI
:: ==================================================

echo.
echo ==================================================
echo [8] STARTING DIC_ITSM GUI
echo ==================================================
echo.

"%PYTHON_EXE%" dic_itsm_app.py

if errorlevel 1 (
    echo.
    echo [ERROR] DIC GUI mengalami masalah.
    pause
    exit /b 1
)

:: ==================================================
:: 10. EXIT
:: ==================================================

echo.
echo ==================================================
echo DIC APPLICATION CLOSED
echo ==================================================

pause
exit /b 0
