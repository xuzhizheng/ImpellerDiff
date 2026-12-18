# In an Anaconda PowerShell prompt, pass Python arguments or dot-source to activate.
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
if ($env:CONDA_DEFAULT_ENV -ne 'impeller-dev') {
    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
        throw 'Open an Anaconda PowerShell Prompt or activate impeller-dev with Conda.'
    }
    if ((Get-Command conda).CommandType -eq 'Application') {
        $condaBase = conda info --base
        . (Join-Path $condaBase 'shell\condabin\conda-hook.ps1')
    }
    conda activate impeller-dev
}
if ($env:CONDA_DEFAULT_ENV -ne 'impeller-dev') {
    throw 'Create the environment with conda env create -f environment.yml.'
}
if ($args.Count -gt 0) {
    & (Join-Path $env:CONDA_PREFIX 'python.exe') @args
    exit $LASTEXITCODE
}
