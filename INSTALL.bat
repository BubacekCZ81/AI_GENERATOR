@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

rem ============================================================
rem  INSTALL.bat - AI Media Studio one-click installer
rem
rem  Installs ALL dependencies into THIS project folder:
rem    [1] Python virtual environment  .venv\
rem    [2] PyTorch (CUDA 12.8 if an NVIDIA GPU is found, else CPU)
rem    [3] AI stack (flask, diffusers, transformers, ...)
rem    [4] ComfyUI backend into ComfyUI\ + GGUF custom nodes
rem    [5] Melody stack (llama.cpp CUDA, symusic)
rem    [6] optional: starter models into Models\
rem
rem  Nothing is installed system-wide; deleting the folder
rem  removes everything again.
rem ============================================================

rem ---------- project root = the folder this file lives in ----------
set "ROOT=%~dp0"
if "!ROOT:~-1!"=="\" set "ROOT=!ROOT:~0,-1!"
set "VIDEO_ROOT=!ROOT!"

echo ======================================================
echo  AI Media Studio - installer
echo  project folder: !ROOT!
echo ======================================================
echo.

rem ---------- [1/8] find Python 3.10 - 3.13 ----------
set "PY="
py -3 -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo ERROR: Python 3.10 - 3.13 was not found on this computer.
  echo.
  echo   1. Download Python from https://www.python.org/downloads/
  echo   2. In the Python installer CHECK "Add python.exe to PATH"
  echo   3. Run INSTALL.bat again
  pause
  exit /b 1
)
set "PYVER="
for /f "usebackq tokens=1" %%i in (`!PY! -c "import sys;print(str(sys.version_info.major)+'.'+str(sys.version_info.minor))"`) do set "PYVER=%%i"
echo [1/8] Python found: !PYVER!

rem ---------- [2/8] virtual environment ----------
if exist ".venv\Scripts\python.exe" (
  echo [2/8] Virtual environment .venv already exists - reusing it
) else (
  echo [2/8] Creating virtual environment .venv ...
  !PY! -m venv .venv
  if errorlevel 1 (
    echo ERROR: could not create .venv
    pause
    exit /b 1
  )
)
set "VPY=.venv\Scripts\python.exe"

rem ---------- [3/8] pip ----------
echo [3/8] Upgrading pip ...
"%VPY%" -m pip install --upgrade pip --quiet
if errorlevel 1 echo        (warning: pip upgrade failed - continuing with bundled pip)

rem ---------- [4/8] GPU check ----------
set "CUDA=1"
nvidia-smi >nul 2>&1
if errorlevel 1 (
  set "CUDA=0"
  echo [4/8] No NVIDIA GPU detected - CPU-only PyTorch will be installed. Generation will be SLOW.
) else (
  echo [4/8] NVIDIA GPU detected - CUDA PyTorch will be installed
)

rem ---------- [5/8] PyTorch ----------
"%VPY%" -c "import torch" >nul 2>&1
if not errorlevel 1 (
  echo [5/8] PyTorch already installed - skipping
) else (
  if "!CUDA!"=="1" (
    echo [5/8] Installing PyTorch CUDA 12.8 - about 3 GB download, please be patient ...
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ) else (
    echo [5/8] Installing PyTorch CPU ...
    "%VPY%" -m pip install torch torchvision
  )
  if errorlevel 1 (
    echo ERROR: PyTorch installation failed - check your internet connection and run INSTALL.bat again
    pause
    exit /b 1
  )
)

rem ---------- [6/8] AI stack ----------
echo [6/8] Installing AI stack: flask, diffusers, transformers, accelerate, ...
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo ERROR: could not install requirements.txt
  pause
  exit /b 1
)

rem ---------- [7/8] ComfyUI backend + GGUF nodes ----------
call :getrepo https://github.com/comfyanonymous/ComfyUI master ComfyUI
if errorlevel 1 (
  echo ERROR: could not download ComfyUI
  pause
  exit /b 1
)
echo [7/8] Installing ComfyUI requirements ...
"%VPY%" -m pip install -r ComfyUI\requirements.txt
if errorlevel 1 echo        (warning: some ComfyUI requirements failed - continuing anyway)

call :getrepo https://github.com/city96/ComfyUI-GGUF main ComfyUI\custom_nodes\ComfyUI-GGUF
if errorlevel 1 echo        (warning: ComfyUI-GGUF could not be downloaded - GGUF models will not load)
if exist "ComfyUI\custom_nodes\ComfyUI-GGUF\requirements.txt" (
  "%VPY%" -m pip install -r ComfyUI\custom_nodes\ComfyUI-GGUF\requirements.txt
  if errorlevel 1 echo        (warning: ComfyUI-GGUF requirements failed)
)
call :getrepo https://github.com/pollockjj/ComfyUI-MultiGPU main ComfyUI\custom_nodes\ComfyUI-MultiGPU
if errorlevel 1 echo        (warning: ComfyUI-MultiGPU could not be downloaded - GPU offload slider limited)

rem ---------- [8/8] melody stack ----------
echo [8/8] Installing melody stack: llama.cpp (CUDA wheel), symusic ...
"%VPY%" -m pip install llama-cpp-python==0.3.37 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
if errorlevel 1 echo        (warning: llama-cpp-python has no CUDA wheel for this Python - the Melody tab stays disabled, everything else works)
"%VPY%" -m pip install symusic
if errorlevel 1 echo        (warning: symusic failed - the Melody tab stays disabled)

rem ---------- optional: starter models ----------
echo.
echo Optional: download starter models now? You can also download
echo every model later inside the app (Models section or the
echo "Hugging Face" button in the top bar).
echo.
echo   [1] SD 1.5 image model - about 2.2 GB  (recommended)
echo   [2] SD 1.5 + Wan 2.1 video  - about 6.2 GB
echo   [3] skip - no models now
set "ANSWER="
set /p ANSWER="Type 1, 2 or 3 and press Enter: "
if "!ANSWER!"=="1" "%VPY%" scripts\fetch_models.py sd15-gguf-q4
if "!ANSWER!"=="2" "%VPY%" scripts\fetch_models.py sd15-gguf-q4 wan2.1-t2v-1.3b-gguf-q4

rem ---------- verify ----------
echo.
echo Verifying the installation ...
"%VPY%" -c "import torch, flask, diffusers, transformers; print('  torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
if errorlevel 1 (
  echo ERROR: verification failed - run INSTALL.bat again
  pause
  exit /b 1
)
echo.
echo ======================================================
echo  INSTALL COMPLETE
echo.
echo  Start the app:  run.bat
echo  then open:      http://127.0.0.1:8765
echo.
echo  Models download with one click inside the app
echo  (left panel - Models, or the Hugging Face button).
echo ======================================================
pause
exit /b 0

rem ---------- helper: download a git repo (git or zip fallback) ----------
:getrepo
rem %1 = repo url, %2 = branch, %3 = destination folder
if exist "%~3\." exit /b 0
echo        downloading %~3 ...
where git >nul 2>&1
if not errorlevel 1 (
  git clone --depth 1 "%~1" "%~3"
  if not errorlevel 1 exit /b 0
)
powershell -NoProfile -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%~1/archive/refs/heads/%~2.zip' -OutFile \"$env:TEMP\getrepo.zip\""
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "Expand-Archive -Path \"$env:TEMP\getrepo.zip\" -DestinationPath \"$env:TEMP\getrepo\" -Force"
if errorlevel 1 exit /b 1
if exist "%~3\." rmdir /s /q "%~3"
set "MOVED="
for /d %%D in ("%TEMP%\getrepo\*") do (
  move "%%D" "%~3" >nul && set "MOVED=1"
)
rmdir /s /q "%TEMP%\getrepo" 2>nul
del "%TEMP%\getrepo.zip" 2>nul
if defined MOVED exit /b 0
exit /b 1
