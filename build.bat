@echo off
setlocal enabledelayedexpansion
cd /d D:\VIDEO

rem ============================================================
rem  build.bat — create a distributable build of GGUF Model Studio
rem
rem  Usage:
rem    build.bat                 fast build: app + ComfyUI backend + installers (no models)
rem    build.bat --with-models   also bundle Models\ (~5.8 GB, no zip is created)
rem
rem  Output:
rem    build\GGUF-Model-Studio-<timestamp>\        ready-to-copy folder
rem    build\GGUF-Model-Studio-<timestamp>.zip     zip (only without --with-models)
rem
rem  NOTE: the app is anchored to D:\VIDEO (paths in catalog.py /
rem  comfy_client.py). The package must be extracted to D:\VIDEO on the
rem  target machine. See INSTALL.txt inside the package.
rem ============================================================

set "SRC=%~dp0"
if "%SRC:~-1%"=="\" set "SRC=%SRC:~0,-1%"

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmm"') do set "STAMP=%%i"
set "NAME=GGUF-Model-Studio-%STAMP%"
set "DEST=%SRC%\build\%NAME%"
set "WITH_MODELS=0"
for %%a in (%*) do (
  if /i "%%a"=="--with-models" set "WITH_MODELS=1"
)

echo ==============================================
echo  GGUF Model Studio build
echo  output: %DEST%
if "%WITH_MODELS%"=="1" echo  mode:   WITH models (~5.8 GB)
echo ==============================================

rem ---------- preflight ----------
if not exist "%SRC%\.venv\Scripts\python.exe" (
  echo ERROR: %SRC%\.venv not found — run INSTALL.bat first.
  exit /b 1
)

rem ---------- quality gate: unit tests ----------
echo.
echo [1/5] Running unit tests (build gate)...
".venv\Scripts\python.exe" -m unittest test_units 2>&1 | findstr /R /C:"^OK" >nul
if errorlevel 1 (
  echo ERROR: unit tests FAILED — build aborted. Fix the tests first.
  exit /b 1
)
echo       tests OK.

rem ---------- copy application payload ----------
echo.
echo [2/5] Copying application files...
mkdir "%DEST%" 2>nul
for %%f in (app.py catalog.py comfy_client.py generator.py run.bat README.md requirements.txt test_units.py test_generation.py) do (
  copy /y "%SRC%\%%f" "%DEST%\%%f" >nul
  if errorlevel 1 ( echo ERROR: could not copy %%f & exit /b 1 )
)
robocopy "%SRC%\static" "%DEST%\static" /E /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 ( echo ERROR: copying static\ failed & exit /b 1 )

rem ---------- copy installers and download helpers ----------
echo [3/5] Copying installers and download helpers...
robocopy "%SRC%\scripts" "%DEST%\scripts" *.py *.bat *.exe /E /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 ( echo ERROR: copying scripts\ failed & exit /b 1 )
robocopy "%SRC%\scripts\hfdl" "%DEST%\scripts\hfdl" /E /NFL /NDL /NJH /NJS /NP /XD __pycache__ /XF *.pyc >nul
if errorlevel 8 ( echo ERROR: copying scripts\hfdl failed & exit /b 1 )
if exist "%SRC%\scripts\hfdl2" (
  robocopy "%SRC%\scripts\hfdl2" "%DEST%\scripts\hfdl2" /E /NFL /NDL /NJH /NJS /NP /XD __pycache__ /XF *.pyc >nul
  if errorlevel 8 ( echo ERROR: copying scripts\hfdl2 failed & exit /b 1 )
)

rem ---------- copy ComfyUI backend (small, ~150 MB without caches) ----------
echo [4/5] Copying ComfyUI backend (skipping caches/outputs)...
robocopy "%SRC%\ComfyUI" "%DEST%\ComfyUI" /E /NFL /NDL /NJH /NJS /NP ^
  /XD __pycache__ .git output user alembic_db /XF *.pyc >nul
if errorlevel 8 ( echo ERROR: copying ComfyUI\ failed & exit /b 1 )

rem ---------- prune empty __pycache__ shells robocopy leaves behind ----------
powershell -NoProfile -Command "Get-ChildItem -Path '%DEST%' -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force"

rem ---------- optional: models ----------
if "%WITH_MODELS%"=="1" (
  echo [4b] Copying Models\ ^(this can take a few minutes^)...
  robocopy "%SRC%\Models" "%DEST%\Models" /E /NFL /NDL /NJH /NJS /NP /XD .cache >nul
  if errorlevel 8 ( echo ERROR: copying Models\ failed & exit /b 1 )
) else (
  echo [4b] Skipping Models\ ^(use: build.bat --with-models to include^)
)

rem ---------- INSTALL.txt ----------
echo [5/5] Writing INSTALL.txt...
(
  echo GGUF Model Studio — installation
  echo ================================
  echo.
  echo IMPORTANT: this app is anchored to D:\VIDEO. Extract/copy this whole
  echo folder so that its contents end up in the same folder ^(so that app.py,
  echo ComfyUI, Models etc. are side by side^).
  echo.
  echo First run on a fresh machine:
  echo   1. Install Python 3.10-3.13 from https://www.python.org/downloads/
  echo      ^(tick "Add python.exe to PATH"^)
  echo   2. Double-click INSTALL.bat — it creates the venv and installs
  echo      torch + the AI stack + ComfyUI into this folder automatically.
  echo   3. Models — two options:
  echo      a^) this package was built WITH models: nothing to do.
  echo      b^) otherwise: start run.bat and download from the Models tab,
  echo         or copy a Models\ folder from an existing install
  echo         ^(about 2.2 GB for SD 1.5, 4.0 GB for Wan 2.1, ~6.2 GB total^).
  echo   4. Start:  run.bat    then open http://127.0.0.1:8765
  echo.
  echo Verify the install any time with:
  echo   .venv\Scripts\python.exe -m unittest test_units
) > "%DEST%\INSTALL.txt"

rem ---------- zip (only for the light package) ----------
if "%WITH_MODELS%"=="1" (
  echo.
  echo DONE ^(no zip: package contains models^).
) else (
  echo.
  echo Creating zip...
  powershell -NoProfile -Command "Compress-Archive -Path '%DEST%' -DestinationPath '%SRC%\build\%NAME%.zip' -Force"
  if errorlevel 1 ( echo ERROR: zip failed — the folder build\%NAME% is still usable. & exit /b 1 )
)

rem ---------- summary ----------
echo.
echo ==============================================
echo  BUILD OK
for /f "tokens=*" %%s in ('powershell -NoProfile -Command "(Get-ChildItem -Recurse '%DEST%' | Measure-Object Length -Sum).Sum / 1MB"') do set "SIZE_MB=%%s"
echo  folder : %DEST%  ^(!SIZE_MB! MB^)
if not "%WITH_MODELS%"=="1" echo  zip    : %SRC%\build\%NAME%.zip
echo  next   : copy to target machine, extract to D:\VIDEO, see INSTALL.txt
echo ==============================================
endlocal
