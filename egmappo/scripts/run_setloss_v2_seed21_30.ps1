$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$config = Join-Path $projectRoot "configs\setloss_v2_dev.yaml"
$resultRoot = Join-Path $projectRoot "results\setloss_v2"

New-Item -ItemType Directory -Force -Path $resultRoot | Out-Null
Set-Location $projectRoot

foreach ($seed in 21..30) {
    $runDir = Join-Path $resultRoot ("setloss_seed" + $seed)
    $finalJson = Join-Path $runDir ("setloss_seed" + $seed + ".json")
    if (Test-Path -LiteralPath $finalJson) {
        Write-Output ("=== SEED " + $seed + " SKIP_COMPLETE " + (Get-Date -Format o) + " ===")
        continue
    }

    Write-Output ("=== SEED " + $seed + " START " + (Get-Date -Format o) + " ===")
    & $python scripts\run.py --method SETLOSS --seed $seed --device cuda `
        --config $config --output-dir $runDir
    if ($LASTEXITCODE -ne 0) {
        throw "seed $seed failed with exit code $LASTEXITCODE"
    }
    Write-Output ("=== SEED " + $seed + " DONE " + (Get-Date -Format o) + " ===")
}
