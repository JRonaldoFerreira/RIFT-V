# Continue the already prepared and built conventional SFI, then run the
# audited adaptive comparison. Each command uses the repository's riftv CLI.
param([switch]$WaitForBuild, [int]$BuildProcessId = 0)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$env:PATH = 'C:\Users\ronal\.platformio\penv\Scripts;' + $env:PATH

$sfiConfig = 'configs/registerfi_sfi_seed_com3_20261202.yaml'
$adaptiveConfig = 'configs/registerfi_adaptive_com3_20261202.yaml'
$sfiDir = Join-Path $repo 'runs/registerfi_sfi_seed_com3_20261202_211731'
$adaptiveDir = Join-Path $repo 'runs/adaptive_register_com3_validation90_20261203'
$statusPath = Join-Path $sfiDir 'workflow_status.json'

function Write-Status([string]$stage, [string]$state, [string]$detail = '') {
    $record = @{
        stage = $stage
        state = $state
        detail = $detail
        updated_utc = [DateTime]::UtcNow.ToString('o')
    }
    $record | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $statusPath -Encoding UTF8
}

function Invoke-Riftv([string]$config, [string[]]$steps) {
    $arguments = @($config)
    foreach ($step in $steps) { $arguments += @('--step', $step) }
    & riftv @arguments
    if ($LASTEXITCODE -ne 0) { throw "riftv failed: $config $($steps -join ',') (exit $LASTEXITCODE)" }
}

$stage = 'preflight'
try {
    if (-not (Test-Path -LiteralPath (Join-Path $sfiDir 'selected_register_faults.csv'))) {
        throw 'Prepared SFI fault list is absent.'
    }
    if ($WaitForBuild) {
        $stage = 'waiting_for_sfi_build'
        Write-Status $stage 'running'
        $deadline = [DateTime]::UtcNow.AddHours(3)
        while ($true) {
            $manifestPath = Join-Path $sfiDir 'run_manifest.json'
            $built = Test-Path -LiteralPath (Join-Path $sfiDir 'firmware.bin')
            if ($built -and (Test-Path -LiteralPath $manifestPath)) {
                $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
                if ($manifest.firmware_sha256) { break }
            }
            if ([DateTime]::UtcNow -gt $deadline) { throw 'Timed out waiting for the SFI build.' }
            if ($BuildProcessId -gt 0 -and -not (Get-Process -Id $BuildProcessId -ErrorAction SilentlyContinue)) {
                Start-Sleep -Seconds 20
                if (-not (Test-Path -LiteralPath (Join-Path $sfiDir 'firmware.bin'))) {
                    throw 'SFI build process exited without an archived firmware.bin.'
                }
            }
            Start-Sleep -Seconds 10
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $sfiDir 'firmware.bin'))) {
        throw 'SFI firmware build has not completed.'
    }
    foreach ($name in @('results.csv', 'results.jsonl')) {
        if (Test-Path -LiteralPath (Join-Path $sfiDir $name)) {
            throw "Existing SFI $name would be overwritten. Use a new run directory."
        }
    }
    if (Test-Path -LiteralPath (Join-Path $adaptiveDir 'best_group.json')) {
        throw 'An adaptive result already exists in the configured run directory.'
    }

    $stage = 'sfi_flash'
    Write-Status $stage 'running'
    Invoke-Riftv $sfiConfig @('flash')

    $stage = 'sfi_capture'
    Write-Status $stage 'running'
    Invoke-Riftv $sfiConfig @('run')

    $stage = 'sfi_classify'
    Write-Status $stage 'running'
    Invoke-Riftv $sfiConfig @('analyze')

    $stage = 'sfi_audit'
    Write-Status $stage 'running'
    Invoke-Riftv $adaptiveConfig @('adaptive-audit')
    $audit = Get-Content -LiteralPath (Join-Path $adaptiveDir 'sfi_source_manifest.json') -Raw | ConvertFrom-Json
    if (-not $audit.search_ready) { throw "SFI audit blocked search: $($audit.blockers -join '; ')" }

    $stage = 'adaptive_build_flash'
    Write-Status $stage 'running'
    Invoke-Riftv $adaptiveConfig @('prepare', 'build', 'flash')

    $stage = 'adaptive_search'
    Write-Status $stage 'running'
    Invoke-Riftv $adaptiveConfig @('adaptive-search')

    $stage = 'holdout'
    Write-Status $stage 'running'
    Invoke-Riftv $adaptiveConfig @('adaptive-evaluate')
    Write-Status 'complete' 'complete'
} catch {
    Write-Status $stage 'failed' $_.Exception.Message
    throw
}
