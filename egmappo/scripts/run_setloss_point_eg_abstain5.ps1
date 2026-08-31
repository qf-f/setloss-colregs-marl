param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$config = Join-Path $ProjectRoot "configs\setloss_point_eg_abstain5.yaml"
$resultRoot = Join-Path $ProjectRoot "results\setloss_point_eg_abstain5"
$logRoot = Join-Path $resultRoot "logs"
$runScript = Join-Path $ProjectRoot "scripts\run.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python executable not found: $python"
}

New-Item -ItemType Directory -Force -Path $resultRoot, $logRoot | Out-Null

foreach ($seed in 21..25) {
    $outputDir = Join-Path $resultRoot "eg_seed${seed}"
    $logPath = Join-Path $logRoot "eg_abstain_seed${seed}.log"
    $jsonPath = Join-Path $outputDir "eg_seed${seed}.json"
    $csvPath = Join-Path $outputDir "eg_seed${seed}_curve.csv"
    $checkpointPath = Join-Path $outputDir "eg_seed${seed}.pt"

    if ((Test-Path -LiteralPath $jsonPath) -and
        (Test-Path -LiteralPath $csvPath) -and
        (Test-Path -LiteralPath $checkpointPath)) {
        Add-Content -LiteralPath $logPath -Value "SKIP complete $(Get-Date -Format o)"
        continue
    }

    & $python $runScript `
        --method EG `
        --seed $seed `
        --device cuda `
        --config $config `
        --output-dir $outputDir *> $logPath
    if ($LASTEXITCODE -ne 0) {
        throw "EG-abstain seed $seed failed with exit code $LASTEXITCODE; see $logPath"
    }
}

Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "EG-abstain launcher complete $(Get-Date -Format o)"
