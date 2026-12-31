@echo off
setlocal
pushd "%~dp0" || exit /b 1
if /i "%CONDA_DEFAULT_ENV%"=="alice311" goto :ready
if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" (
  call "%USERPROFILE%\miniconda3\Scripts\activate.bat" alice311
) else (
  call conda.bat activate alice311
)
if errorlevel 1 (
  if not exist "%USERPROFILE%\miniconda3\envs\alice311\python.exe" (
    echo Could not activate alice311. Activate it in a Conda prompt and run start.bat again.
    goto :failed
  )
  echo Using the installed alice311 interpreter directly.
  set "PATH=%USERPROFILE%\miniconda3\envs\alice311;%USERPROFILE%\miniconda3\envs\alice311\Library\bin;%USERPROFILE%\miniconda3\envs\alice311\Scripts;%PATH%"
)

:ready
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q8_0"
set "OLLAMA_MAX_LOADED_MODELS=2"
set "OLLAMA_NUM_PARALLEL=1"
set "NO_PROXY=127.0.0.1,localhost,%NO_PROXY%"
set "PYTHONUTF8=1"
set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA_EXE%" set "OLLAMA_EXE=%USERPROFILE%\AppData\Local\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA_EXE%" set "OLLAMA_EXE="
if not defined OLLAMA_EXE for %%I in (ollama.exe) do set "OLLAMA_EXE=%%~$PATH:I"

if /i "%~1"=="--check" (
  python -c "import main; import voice.voice_controller; import sys; print('Alice imports OK:', sys.executable)"
  if errorlevel 1 goto :failed
)
curl.exe --silent --fail --max-time 2 http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
  if defined OLLAMA_EXE (
    if /i "%~1"=="--check" (echo Local Ollama is installed but offline.) else start "Ollama" /min "%OLLAMA_EXE%" serve
  ) else (
    echo Local Ollama is unavailable. Built-in commands such as timers still work.
  )
) else echo Local Ollama is online.

if not exist "models\voices-v1.0.bin" goto :models
if exist "models\kokoro-v1.0.onnx" goto :launch
:models
echo Full-precision Kokoro voice files are missing.
if /i "%~1"=="--check" goto :done
python setup_models.py --hq
if errorlevel 1 echo Voice setup failed. Starting Alice with the available voice backends.

:launch
if /i "%~1"=="--check" goto :done
python main.py
if errorlevel 1 goto :failed
:done
popd
exit /b 0

:failed
if /i not "%~1"=="--check" pause
popd
exit /b 1
