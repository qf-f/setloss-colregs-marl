param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$config = Join-Path $ProjectRoot "configs\setloss_confirm10_extra.yaml"
$resultRoot = Join-Path $ProjectRoot "results\setloss_confirm10_extra"
$logRoot = Join-Path $resultRoot "logs"
$runScript = Join-Path $ProjectRoot "scripts\run.py"

New-Item -ItemType Directory -Force -Path $resultRoot, $logRoot | Out-Null

foreach ($seed in 26..30) {
    foreach ($method in @("MAPPO", "EG", "SETLOSS")) {
        $stem = "$($method.ToLowerInvariant())_seed${seed}"
        $outputDir = Join-Path $resultRoot $stem
        $logPath = Join-Path $logRoot "${stem}.log"
        $jsonPath = Join-Path $outputDir "${stem}.json"
        $csvPath = Join-Path $outputDir "${stem}_curve.csv"
        $checkpointPath = Join-Path $outputDir "${stem}.pt"

        if ((Test-Path -LiteralPath $jsonPath) -and
            (Test-Path -LiteralPath $csvPath) -and
            (Test-Path -LiteralPath $checkpointPath)) {
            Add-Content -LiteralPath $logPath -Value "SKIP complete $(Get-Date -Format o)"
            continue
        }

        & $python $runScript `
            --method $method `
            --seed $seed `
            --device cuda `
            --config $config `
            --output-dir $outputDir *> $logPath
        if ($LASTEXITCODE -ne 0) {
            throw "$method seed $seed failed with exit code $LASTEXITCODE; see $logPath"
        }
    }
}

Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "CONFIRM10 extra launcher complete $(Get-Date -Format o)"
