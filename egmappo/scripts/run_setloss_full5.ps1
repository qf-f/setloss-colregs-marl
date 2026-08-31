param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$config = Join-Path $ProjectRoot "configs\setloss_full5.yaml"
$resultRoot = Join-Path $ProjectRoot "results\setloss_full5"
$hardOutput = Join-Path $resultRoot "hard_eval"
$logRoot = Join-Path $resultRoot "logs"
$runScript = Join-Path $ProjectRoot "scripts\run.py"
$hardEvalScript = Join-Path $ProjectRoot "scripts\hard_eval_confirm5.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python executable not found: $python"
}

New-Item -ItemType Directory -Force -Path $resultRoot, $hardOutput, $logRoot | Out-Null

foreach ($seed in 21..25) {
    $outputDir = Join-Path $resultRoot "setloss_seed${seed}"
    $jsonPath = Join-Path $outputDir "setloss_seed${seed}.json"
    $csvPath = Join-Path $outputDir "setloss_seed${seed}_curve.csv"
    $checkpointPath = Join-Path $outputDir "setloss_seed${seed}.pt"
    $logPath = Join-Path $logRoot "setloss_full_seed${seed}.log"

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
        --output-dir $outputDir *> $logPath
    if ($LASTEXITCODE -ne 0) {
        throw "SetLoss-full seed $seed failed with exit code $LASTEXITCODE; see $logPath"
    }
}

& $python $hardEvalScript `
    --result-root $resultRoot `
    --config $config `
    --output $hardOutput `
    --methods SETLOSS `
    --seeds 21 22 23 24 25 *> (Join-Path $logRoot "hard_eval.log")
if ($LASTEXITCODE -ne 0) {
    throw "SetLoss-full hard evaluation failed; see $(Join-Path $logRoot 'hard_eval.log')"
}

Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "SETLOSS-full launcher complete $(Get-Date -Format o)"
