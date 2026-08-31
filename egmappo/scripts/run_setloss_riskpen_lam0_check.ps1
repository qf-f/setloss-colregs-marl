param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$config = Join-Path $ProjectRoot "configs\setloss_riskpen.yaml"
$outputDir = Join-Path $ProjectRoot "results\setloss_riskpen_lam0_check\setloss_seed21"
$logRoot = Join-Path $ProjectRoot "results\setloss_riskpen_lam0_check\logs"
New-Item -ItemType Directory -Force -Path $outputDir, $logRoot | Out-Null

& $python (Join-Path $ProjectRoot "scripts\run.py") `
    --method SETLOSS `
    --seed 21 `
    --device cuda `
    --config $config `
    --risk-penalty-lambda 0.0 `
    --output-dir $outputDir *> (Join-Path $logRoot "setloss_seed21.log")
if ($LASTEXITCODE -ne 0) {
    throw "SETLOSS lambda=0 regression run failed"
}
