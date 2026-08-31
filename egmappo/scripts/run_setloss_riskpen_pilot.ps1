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

foreach ($lambda in @(0.25, 0.5, 1.0)) {
    $label = $lambda.ToString("0.00", [Globalization.CultureInfo]::InvariantCulture).Replace(".", "p")
    $lambdaRoot = Join-Path $resultRoot "lambda_${label}"
    $outputDir = Join-Path $lambdaRoot "setloss_seed22"
    $logPath = Join-Path $logRoot "lambda_${label}_seed22.log"

    & $python $runScript `
        --method SETLOSS `
        --seed 22 `
        --device cuda `
        --config $config `
        --risk-penalty-lambda $lambda `
        --output-dir $outputDir *> $logPath
    if ($LASTEXITCODE -ne 0) {
        throw "SETLOSS lambda=$lambda seed 22 failed; see $logPath"
    }
}

Add-Content -LiteralPath (Join-Path $logRoot "pilot_launcher.log") -Value "Risk-penalty pilot complete $(Get-Date -Format o)"
