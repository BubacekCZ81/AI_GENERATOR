@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

rem ============================================================
rem  INSTALL.bat - AI Media Studio one-click installer
rem
rem  Installs ALL dependencies into THIS project folder:
rem    Python venv, PyTorch (CUDA/CPU), AI stack, ComfyUI backend
rem    + GGUF custom nodes, melody stack, optional models.
rem
rem  Already-installed parts are DETECTED and SKIPPED, so this is
rem  safe to re-run at any time - nothing is downloaded twice.
rem  Nothing is installed system-wide; deleting the folder
rem  removes everything again.
rem ============================================================

rem ---------- project root = the folder this file lives in ----------
set "ROOT=%~dp0"
if "!ROOT:~-1!"=="\" set "ROOT=!ROOT:~0,-1!"
set "VIDEO_ROOT=!ROOT!"
set "VPY=.venv\Scripts\python.exe"

echo ======================================================
echo  AI Media Studio - installer
echo  project folder: !ROOT!
echo ======================================================
echo.
echo Checking what is already installed ...
set "HAVE_VENV=0"
if exist "!VPY!" set "HAVE_VENV=1"
set "HAVE_TORCH=0"
set "HAVE_CUDA=0"
set "HAVE_STACK=0"
set "HAVE_LLAMA=0"
set "HAVE_SYM=0"
if "!HAVE_VENV!"=="1" "%VPY%" -c "import torch" >nul 2>&1 && set "HAVE_TORCH=1"
if "!HAVE_TORCH!"=="1" "%VPY%" -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1 && set "HAVE_CUDA=1"
if "!HAVE_VENV!"=="1" "%VPY%" -c "import flask, diffusers, transformers, huggingface_hub" >nul 2>&1 && set "HAVE_STACK=1"
if "!HAVE_VENV!"=="1" "%VPY%" -c "import importlib.metadata as m; m.version('llama_cpp_python')" >nul 2>&1 && set "HAVE_LLAMA=1"
if "!HAVE_VENV!"=="1" "%VPY%" -c "import symusic" >nul 2>&1 && set "HAVE_SYM=1"
set "HAVE_COMFY=0"
if exist "ComfyUI\main.py" set "HAVE_COMFY=1"
set "HAVE_GGUFNODE=0"
if exist "ComfyUI\custom_nodes\ComfyUI-GGUF\__init__.py" set "HAVE_GGUFNODE=1"
set "HAVE_MULTIGPU=0"
if exist "ComfyUI\custom_nodes\ComfyUI-MultiGPU\__init__.py" set "HAVE_MULTIGPU=1"
set "HAVE_TORCH_CUDA=0"
if "!HAVE_TORCH!"=="1" if "!HAVE_CUDA!"=="1" set "HAVE_TORCH_CUDA=1"

call :status "!HAVE_VENV!"    "Python venv (.venv)"
call :status "!HAVE_TORCH!"   "PyTorch"
call :status2 "!HAVE_TORCH!" "!HAVE_CUDA!" "PyTorch with CUDA"
call :status "!HAVE_STACK!"   "AI stack (flask, diffusers, ...)"
call :status "!HAVE_COMFY!"   "ComfyUI backend (ComfyUI\)"
call :status "!HAVE_GGUFNODE!" "GGUF custom node"
call :status "!HAVE_MULTIGPU!" "MultiGPU custom node"
call :status "!HAVE_LLAMA!"   "Melody stack (llama.cpp)"
call :status "!HAVE_SYM!"     "Melody stack (symusic)"
echo.

set "TODO=0"
for %%v in (!HAVE_VENV! !HAVE_TORCH_CUDA! !HAVE_STACK! !HAVE_COMFY! !HAVE_GGUFNODE! !HAVE_LLAMA! !HAVE_SYM!) do if "%%v"=="0" set "TODO=1"

rem ---------- [1/2] Python ----------
if "!HAVE_VENV!"=="1" (
  echo [1/2] Python venv already present
  set "PY="
  py -3 -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>&1
  if not errorlevel 1 set "PY=py -3"
  if not defined PY (
    python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY=python"
  )
) else (
  echo [1/2] Looking for Python 3.10 - 3.13 ...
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
  echo       Creating virtual environment .venv ...
  !PY! -m venv .venv
  if errorlevel 1 (
    echo ERROR: could not create .venv
    pause
    exit /b 1
  )
)

rem ---------- pip upgrade (only once, quietly) ----------
if "!TODO!"=="1" (
  echo       Upgrading pip ...
  "%VPY%" -m pip install --upgrade pip --quiet
  if errorlevel 1 echo       ^(warning: pip upgrade failed - continuing^)
)

rem ---------- [2/2] all packages + backend ----------
echo [2/2] Installing missing components, if any ...

if "!HAVE_TORCH_CUDA!"=="0" (
  set "CUDA=1"
  nvidia-smi >nul 2>&1
  if errorlevel 1 set "CUDA=0"
  if "!CUDA!"=="1" (
    echo       Installing PyTorch CUDA 12.8 - about 3 GB download, please be patient ...
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ) else (
    echo       No NVIDIA GPU detected - installing CPU-only PyTorch. Generation will be SLOW.
    "%VPY%" -m pip install torch torchvision
  )
  if errorlevel 1 (
    echo ERROR: PyTorch installation failed - check your internet connection and run INSTALL.bat again
    pause
    exit /b 1
  )
) else (
  echo       PyTorch with CUDA already installed - skipping
)

if "!HAVE_STACK!"=="1" (
  echo       AI stack already installed - skipping
) else (
  echo       Installing AI stack: flask, diffusers, transformers, accelerate, ...
  "%VPY%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo ERROR: could not install requirements.txt
    pause
    exit /b 1
  )
)

if "!HAVE_COMFY!"=="1" (
  echo       ComfyUI backend already present - skipping
) else (
  call :getrepo https://github.com/comfyanonymous/ComfyUI master ComfyUI
  if errorlevel 1 (
    echo ERROR: could not download ComfyUI
    pause
    exit /b 1
  )
  echo       Installing ComfyUI requirements ...
  "%VPY%" -m pip install -r ComfyUI\requirements.txt
  if errorlevel 1 echo       ^(warning: some ComfyUI requirements failed - continuing anyway^)
)

if "!HAVE_GGUFNODE!"=="1" (
  echo       GGUF custom node already present - skipping
) else (
  call :getrepo https://github.com/city96/ComfyUI-GGUF main ComfyUI\custom_nodes\ComfyUI-GGUF
  if errorlevel 1 (
    echo       (warning: ComfyUI-GGUF could not be downloaded - GGUF models will not load^)
  ) else if exist "ComfyUI\custom_nodes\ComfyUI-GGUF\requirements.txt" (
    "%VPY%" -m pip install -r ComfyUI\custom_nodes\ComfyUI-GGUF\requirements.txt
    if errorlevel 1 echo       (warning: ComfyUI-GGUF requirements failed^)
  )
)

if "!HAVE_MULTIGPU!"=="1" (
  echo       MultiGPU custom node already present - skipping
) else (
  call :getrepo https://github.com/pollockjj/ComfyUI-MultiGPU main ComfyUI\custom_nodes\ComfyUI-MultiGPU
  if errorlevel 1 echo       (warning: ComfyUI-MultiGPU could not be downloaded - GPU offload slider limited^)
)

if "!HAVE_LLAMA!"=="1" (
  echo       Melody stack - llama.cpp - already installed, skipping
) else (
  echo       Installing llama.cpp CUDA wheel ...
  "%VPY%" -m pip install llama-cpp-python==0.3.37 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
  if errorlevel 1 echo       (warning: no CUDA wheel for this Python - the Melody tab stays disabled, everything else works^)
)

if "!HAVE_SYM!"=="1" (
  echo       Melody stack - symusic - already installed, skipping
) else (
  "%VPY%" -m pip install symusic
  if errorlevel 1 echo       (warning: symusic failed - the Melody tab stays disabled^)
)

rem ---------- optional: models ----------
echo.
"%VPY%" scripts\fetch_models.py --check
echo.
echo If a model says READY it will NOT be downloaded again.
echo Models can also be downloaded anytime inside the app
echo (Models section, or the "Hugging Face" button in the top bar).
echo.
echo   [1] SD 1.5 image model - about 2.2 GB  (recommended)
echo   [2] SD 1.5 + Wan 2.1 video  - about 6.2 GB
echo   [3] every missing model     - about 16 GB
echo   [4] skip - no models now
set "ANSWER="
set /p ANSWER="Type 1, 2, 3 or 4 and press Enter: "
if "!ANSWER!"=="1" "%VPY%" scripts\fetch_models.py sd15-gguf-q4
if "!ANSWER!"=="2" "%VPY%" scripts\fetch_models.py sd15-gguf-q4 wan2.1-t2v-1.3b-gguf-q4
if "!ANSWER!"=="3" "%VPY%" scripts\fetch_models.py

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
echo ======================================================
pause
exit /b 0

rem ---------- helpers ----------
:status
if not "%~1"=="1" goto :st_miss1
echo   [OK]       %~2
exit /b 0
:st_miss1
echo   [missing]  %~2
exit /b 0

:status2
if "%~1"=="1" if "%~2"=="1" goto :st2_ok
goto :st_miss2
:st2_ok
echo   [OK]       %~3
exit /b 0
:st_miss2
echo   [missing]  %~3
exit /b 0

:getrepo
rem %1 = repo url, %2 = branch, %3 = destination folder
if exist "%~3\." exit /b 0
echo       downloading %~3 ...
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
