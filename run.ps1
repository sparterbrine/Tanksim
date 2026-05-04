$nvcc    = "$PSScriptRoot\.venv\Lib\site-packages\nvidia\cuda_nvcc"
$cudart  = "$PSScriptRoot\.venv\Lib\site-packages\nvidia\cuda_runtime\bin\cudart64_12.dll"
if ((Test-Path $cudart) -and -not (Test-Path "$nvcc\bin\cudart64_12.dll")) {
    Copy-Item $cudart "$nvcc\bin\cudart64_12.dll"
}
$env:CUDA_HOME = $nvcc
$env:PATH      = "$nvcc\nvvm\bin;$nvcc\bin;" + $env:PATH

& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\Game.py"
