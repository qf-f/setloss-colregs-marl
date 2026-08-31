param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$config = Join-Path $ProjectRoot "configs\setloss_riskpen.yaml"
$resultRoot = Join-Path $ProjectRoot "results\setloss_riskpen"
$logRoot = Join-Path $resultRoot "logs"
$runScript = Join-Path $ProjectRoot "scripts\run.py"

New-Item -ItemType Directory -Force -Path $resultRoot, $logRoot | Out-Null

foreach ($lambda in @(0.5, 1.0)) {
    $label = $lambda.ToString("0.00", [Globalization.CultureInfo]::InvariantCulture).Replace(".", "p")
    $lambdaRoot = Join-Path $resultRoot "lambda_${label}"
    foreach ($seed in 21..25) {
        $outputDir = Join-Path $lambdaRoot "setloss_seed${seed}"
        $stem = "setloss_seed${seed}"
        $logPath = Join-Path $logRoot "lambda_${label}_seed${seed}.log"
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
            --method SETLOSS `
            --seed $seed `
            --device cuda `
            --config $config `
            --risk-penalty-lambda $lambda `
            --output-dir $outputDir *> $logPath
        if ($LASTEXITCODE -ne 0) {
            throw "SETLOSS lambda=$lambda seed=$seed failed; see $logPath"
        }
    }
}

Add-Content -LiteralPath (Join-Path $logRoot "main_launcher.log") -Value "Risk-penalty main matrix complete $(Get-Date -Format o)"
