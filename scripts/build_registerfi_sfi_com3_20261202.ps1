$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$env:PATH = 'C:\Users\ronal\.platformio\penv\Scripts;' + $env:PATH
& riftv configs/registerfi_sfi_seed_com3_20261202.yaml --step build
exit $LASTEXITCODE
