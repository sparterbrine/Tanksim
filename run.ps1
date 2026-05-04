$nvcc = "$PSScriptRoot\.venv\Lib\site-packages\nvidia\cuda_nvcc"
$env:CUDA_HOME = $nvcc
$env:PATH      = "$nvcc\nvvm\bin;$nvcc\bin;" + $env:PATH

& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\Game.py"
