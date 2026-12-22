param(
    [string]$CondaRoot = "D:\anaconda",
    [string]$EnvName = "flatsafeflow"
)
$ErrorActionPreference = "Stop"
$EnvDir = Join-Path $CondaRoot "envs\$EnvName"
if (-not (Test-Path $EnvDir)) {
    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
        throw "Conda is required to create $EnvName"
    }
    conda create -y -n $EnvName -c conda-forge python=3.11 pybullet=3.25 numpy scipy matplotlib pytest gymnasium imageio imageio-ffmpeg tqdm
    if ($LASTEXITCODE -ne 0) { throw "Conda environment creation failed" }
}
$env:PATH = "$EnvDir;$EnvDir\Library\mingw-w64\bin;$EnvDir\Library\usr\bin;$EnvDir\Library\bin;$EnvDir\Scripts;$env:PATH"
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$Python = Join-Path $EnvDir "python.exe"
& $Python -m pip install --upgrade pip
& $Python -m pip install casadi
if ($LASTEXITCODE -ne 0) { throw "CasADi installation failed" }
& $Python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "PyTorch cu128 installation failed" }
& $Python -c "import pybullet, gymnasium, casadi, numpy, scipy, matplotlib, imageio, torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
if ($LASTEXITCODE -ne 0) { throw "Dependency import verification failed" }
& $Python -m pytest -v tests/test_physics_and_math.py tests/test_pybullet_and_expert.py
if ($LASTEXITCODE -ne 0) { throw "Pytest verification failed" }
