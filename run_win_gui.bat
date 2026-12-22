@echo off
setlocal
set "CONDA_ROOT=D:\anaconda"
set "ENV_DIR=%CONDA_ROOT%\envs\flatsafeflow"
if not exist "%ENV_DIR%\python.exe" (
    echo Conda environment flatsafeflow was not found. Run setup_win.ps1 first.
    pause
    exit /b 1
)
set "PATH=%ENV_DIR%;%ENV_DIR%\Library\mingw-w64\bin;%ENV_DIR%\Library\usr\bin;%ENV_DIR%\Library\bin;%ENV_DIR%\Scripts;%PATH%"
set "PYTHONPATH=%~dp0src"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"
"%ENV_DIR%\python.exe" "%~dp0scripts\demo_pybullet_gui.py" --tier T2_DynamicCrossing
pause
